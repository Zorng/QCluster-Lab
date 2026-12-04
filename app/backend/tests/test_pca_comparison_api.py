"""Classical versus quantum-assisted PCA in one live submission (#78)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app/backend"))
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from qcluster_api import jobs  # noqa: E402
from qcluster_api.app import Settings, create_app  # noqa: E402
from qcluster_api.jobs import DatasetSource  # noqa: E402
from quantum_clustering.data import load_wdbc, select_subset  # noqa: E402
from quantum_clustering.full_pca_experiment import prepare_full_pca  # noqa: E402
from quantum_clustering.graphs import median_pairwise_distance, pairwise_squared_distances  # noqa: E402
from test_quantum_pca_api import quantum_body, write_low_rank_wdbc  # noqa: E402

SPECTRAL = {"method": "spectral", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"}}
KMEANS = {"method": "kmeans", "config": {"n_init": 4, "random_state": 0}}


def compare_body(k=2, methods=None, **preprocessing):
    body = quantum_body(k, methods or [KMEANS, SPECTRAL], **preprocessing)
    body["preprocessing"]["pca_method"] = "compare"
    return body


class PcaComparisonApi(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_low_rank_wdbc(self.dir / "wdbc.data")
        self.results = self.dir / "results"
        self.app = create_app(Settings(project_root=ROOT, results_dir=self.results, studies_dir=self.dir, start_janitor=False,
                                       datasets=[DatasetSource("wdbc", self.dir / "wdbc.data", "Test WDBC", "CC BY 4.0", None)]))
        self.addCleanup(self.app.state.worker.stop)
        self.client = TestClient(self.app)
        self.keys = 0

    def run_to_end(self, body):
        self.keys += 1
        response = self.client.post("/api/v1/runs", json=body, headers={"Idempotency-Key": f"c-{self.keys}"})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.app.state.worker.wait_idle(180))
        return response.json()

    def runs(self, submitted):
        return {(r["method"], self.client.get(f"/api/v1/runs/{r['run_id']}/status").json()["representation"]):
                self.client.get(f"/api/v1/runs/{r['run_id']}").json() for r in submitted["runs"]}

    def test_both_branches_share_population_features_scaler_dimension_and_samples(self):
        submitted = self.run_to_end(compare_body(k=2))
        self.assertEqual(len(submitted["runs"]), 4)                       # 2 methods x 2 representations
        runs = self.runs(submitted)
        self.assertEqual(set(runs), {(m, b) for m in ("kmeans", "spectral") for b in ("classical", "quantum")})
        fits = {b: runs[("kmeans", b)]["representation_fit"] for b in ("classical", "quantum")}
        for fit in fits.values():
            self.assertEqual(fit["fit_population"], {"n_samples": 24, "n_features": 30, "scaling": "zscore", "labels_used": False})
            self.assertEqual(fit["components"], 2)
        self.assertEqual(fits["classical"]["fit_input_sha256"], fits["quantum"]["fit_input_sha256"])   # same scaled input
        self.assertEqual(fits["classical"]["feature_order"], fits["quantum"]["feature_order"])
        self.assertNotEqual(fits["classical"]["representation_id"], fits["quantum"]["representation_id"])
        # Downstream: identical ordered sample IDs and the same seeds in both branches.
        for method in ("kmeans", "spectral"):
            left, right = runs[(method, "classical")]["record"], runs[(method, "quantum")]["record"]
            self.assertEqual(left["dataset"]["selection"], right["dataset"]["selection"])
            self.assertEqual(left["outputs"]["evaluation"]["sample_ids"], right["outputs"]["evaluation"]["sample_ids"])
            self.assertEqual(left["outputs"]["representation"]["sample_ids"], right["outputs"]["representation"]["sample_ids"])
        # One bandwidth for both spectral graphs: the subset's median distance in the shared z-scored features.
        data, _ = load_wdbc(self.dir / "wdbc.data")
        scaled, _, _ = prepare_full_pca(data, "zscore")
        subset = select_subset(data, 6, 3)
        rows = [scaled.sample_ids.index(i) for i in subset.sample_ids]
        expected = median_pairwise_distance(pairwise_squared_distances(scaled.X[rows]))
        for branch in ("classical", "quantum"):
            metadata = runs[("spectral", branch)]["record"]["configuration"]["representation"]["input_metadata"]
            self.assertAlmostEqual(metadata["graph_sigma"], expected)
            self.assertEqual(metadata["bandwidth_policy"], "shared_scaled_original_subset_median")
            self.assertEqual(metadata["pca_branch"], branch)

    def test_comparison_reports_captured_variance_agreement_and_each_fit_charged_once(self):
        submitted = self.run_to_end(compare_body(k=2))
        comparison = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()["representation_comparison"]
        self.assertTrue(comparison["available"], comparison)
        agreement = comparison["agreement"]
        self.assertGreaterEqual(agreement["subspace_agreement"], 0)
        self.assertLessEqual(agreement["subspace_agreement"], 1 + 1e-9)
        self.assertEqual(len(agreement["principal_angles_radians"]), 2)
        classical, quantum = comparison["branches"]["classical"], comparison["branches"]["quantum"]
        self.assertGreater(classical["captured_variance"], 0.5)
        self.assertGreater(quantum["captured_variance"], 0)
        self.assertEqual(classical["resources"]["discovery_shots"], 0)                 # no measurement
        self.assertGreater(quantum["resources"]["discovery_shots"], 0)
        self.assertIsNotNone(quantum["resources"]["tomography_accepted_shots"])          # rejected = shots - accepted
        # Two fit files, one per branch; every run points at its branch's file for the cost.
        self.assertEqual(len(list((self.results / "fits").glob("pca-*.json"))), 2)
        for run in submitted["runs"]:
            envelope = self.client.get(f"/api/v1/runs/{run['run_id']}").json()
            metadata = envelope["record"]["configuration"]["representation"]["input_metadata"]
            self.assertEqual(metadata["fit_cost_accounted_in"], f"fits/{metadata['pca_source_id']}.json")
            self.assertEqual(envelope["representation_comparison"], comparison)
        # The browser bundle keeps both fits and the comparison.
        bundle = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}/bundle",
                                 headers={"X-Job-Token": submitted["job_token"]}).json()
        self.assertEqual(len(bundle["fits"]), 2)
        self.assertEqual(bundle["representation_comparison"], comparison)

    def test_agreement_is_invariant_to_rotating_the_measured_basis(self):
        submitted = self.run_to_end(compare_body(k=2, methods=[KMEANS]))
        comparison = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()["representation_comparison"]
        fit_id = comparison["branches"]["quantum"]["representation_id"]
        path = self.results / "fits" / f"{fit_id}.json"
        import json
        record = json.loads(path.read_text())
        axis = np.asarray(record["fit"]["axis"])
        rotation = np.array([[0, -1], [1, 0]])                                     # swap and flip the axes
        record["fit"]["axis"] = (axis @ rotation).tolist()
        path.write_text(json.dumps(record))
        rotated = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()["representation_comparison"]
        self.assertAlmostEqual(rotated["agreement"]["subspace_agreement"], comparison["agreement"]["subspace_agreement"])
        self.assertAlmostEqual(rotated["agreement"]["projector_distance"], comparison["agreement"]["projector_distance"])

    def test_a_failed_reconstruction_fails_its_branch_only_and_is_never_replaced(self):
        real = jobs.fit_full_representation

        def failing(scaled, k, settings=None, seed=None):
            fit, projection = real(scaled, k, settings, seed)
            if seed is not None:
                fit = {**fit, "status": "unresolved", "reason": "unresolved reconstructed subspace boundary"}
                projection = None
            return fit, projection

        jobs.fit_full_representation = failing
        self.addCleanup(setattr, jobs, "fit_full_representation", real)
        submitted = self.run_to_end(compare_body(k=2))
        statuses = {(s["method"], s["representation"]): s for s in
                    self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()["runs"]}
        for method in ("kmeans", "spectral"):
            self.assertEqual(statuses[(method, "classical")]["state"], "completed")
            self.assertEqual(statuses[(method, "quantum")]["state"], "failed")
            self.assertIn("no classical fallback", statuses[(method, "quantum")]["error"])
        comparison = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()["representation_comparison"]
        self.assertFalse(comparison["available"])
        self.assertIn("quantum fit did not complete", comparison["reason"])
        self.assertEqual(comparison["branches"]["quantum"]["status"], "unresolved")

    def test_unsupported_combinations_are_refused_before_anything_runs(self):
        def post(body):
            self.keys += 1
            return self.client.post("/api/v1/runs", json=body, headers={"Idempotency-Key": f"bad-{self.keys}"})
        no_preset = compare_body()
        del no_preset["preprocessing"]["quantum_pca"]
        self.assertEqual(post(no_preset).json()["error"]["field"], "preprocessing.quantum_pca")
        self.assertEqual(post(compare_body(k=3)).json()["error"]["code"], "limit_exceeded")
        self.assertEqual(post(compare_body(scaling="range")).json()["error"]["field"], "preprocessing.scaling")
        too_many = compare_body(methods=[KMEANS] * 7)
        self.assertEqual(post(too_many).json()["error"]["field"], "methods")

    def test_single_representation_runs_are_unchanged(self):
        submitted = self.run_to_end(quantum_body(k=2))                 # quantum only (#71)
        status = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()
        self.assertNotIn("representation_comparison", status)
        self.assertEqual([r["representation"] for r in status["runs"]], [None])


if __name__ == "__main__":
    unittest.main()
