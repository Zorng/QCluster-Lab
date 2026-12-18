"""Quantum-assisted PCA through the live API (Issue #71). Offline and bounded: a 24-row file in the WDBC
format with a clear four-direction spectrum. At k = 2 the measured fit resolves; at k = 4 the same data is
genuinely unresolved, which exercises the no-fallback failure path without mocking."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app/backend"))
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from quantum_clustering.data import FeatureData, load_wdbc  # noqa: E402
from quantum_clustering.full_pca_experiment import prepare_full_pca  # noqa: E402
from quantum_clustering.run_records import feature_identity  # noqa: E402
from qcluster_api.contract import QUANTUM_PCA_SELECTED_PRESET  # noqa: E402
from qcluster_api.app import Settings, create_app  # noqa: E402
from qcluster_api.jobs import DatasetSource  # noqa: E402

N = 24


def write_low_rank_wdbc(path: Path) -> None:
    rng = np.random.default_rng(7)
    scores = rng.normal(size=(N, 4)) * np.array([9, 5, 2.5, 1.2])
    basis = np.linalg.qr(rng.normal(size=(30, 4)))[0].T
    x = 10 + scores @ basis + 0.05 * rng.normal(size=(N, 30))
    lines = [",".join([str(900000 + i), "M" if scores[i, 0] > 0 else "B", *(f"{v:.6f}" for v in row)])
             for i, row in enumerate(x)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def quantum_body(k=2, methods=None, **preprocessing):
    return {"dataset_id": "wdbc", "subset": {"n_samples": 6, "seed": 3},
            "preprocessing": {"scaling": "zscore", "pca_components": k, "pca_method": "quantum",
                              "quantum_pca": {"preset": "wdbc_full_feature_v1", "seed": 7}, **preprocessing},
            "methods": methods or [{"method": "kmeans", "config": {"n_init": 4, "random_state": 0}}],
            "evaluation": {"metrics": ["silhouette", "ari"], "space": "zscore_original_features"}}


class QuantumPcaApi(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_low_rank_wdbc(self.dir / "wdbc.data")
        self.results = self.dir / "results"
        self.app = create_app(Settings(project_root=ROOT, results_dir=self.results, studies_dir=self.dir,
                                       datasets=[DatasetSource("wdbc", self.dir / "wdbc.data", "Test WDBC", "CC BY 4.0", None)]))
        self.addCleanup(self.app.state.worker.stop)
        self.client = TestClient(self.app)
        self.keys = 0
        self.stages: list[tuple[str, str]] = []
        update = self.app.state.store.update
        def record_stage(run_id, **changes):                     # observe the real job stages
            if changes.get("stage"):
                self.stages.append((run_id, changes["stage"]))
            update(run_id, **changes)
        self.app.state.store.update = record_stage

    def submit(self, body, key=None):
        self.keys += 1
        return self.client.post("/api/v1/runs", json=body, headers={"Idempotency-Key": key or f"q-{self.keys}"})

    def run_to_end(self, body, key=None):
        response = self.submit(body, key)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.app.state.worker.wait_idle(180))
        return response.json()

    def error(self, response, status, code, field=None):
        self.assertEqual(response.status_code, status, response.text)
        error = response.json()["error"]
        self.assertEqual(error["code"], code, error)
        if field:
            self.assertEqual(error.get("field"), field)

    def fits(self):
        return sorted((self.results / "fits").glob("pca-*.json"))

    def test_capability_is_supported_for_the_bounded_preset_only(self):
        option = next(o for o in self.client.get("/api/v1/capabilities").json()["options"] if o["id"] == "quantum_pca")
        self.assertEqual(option["status"], "supported")
        self.assertEqual(option["preset"]["discovery_shots"], 1048576)
        zne = next(o for o in self.client.get("/api/v1/capabilities").json()["options"] if o["id"] == "zne")
        self.assertEqual(zne["status"], "supported")                              # a separate diagnostic since #83

    def test_unsupported_settings_are_refused_before_any_work(self):
        self.error(self.submit(quantum_body(k=3)), 422, "limit_exceeded", "preprocessing.pca_components")
        self.error(self.submit(quantum_body(scaling="range")), 422, "invalid_field", "preprocessing.scaling")
        self.error(self.submit({**quantum_body(), "features": ["mean_radius", "mean_texture"]}), 422, "invalid_field", "features")
        no_preset = quantum_body()
        no_preset["preprocessing"].pop("quantum_pca")
        self.error(self.submit(no_preset), 422, "invalid_field", "preprocessing.quantum_pca")
        wrong = quantum_body()
        wrong["preprocessing"]["quantum_pca"] = {"preset": "something_bigger", "seed": 7}
        self.error(self.submit(wrong), 422, "invalid_field")
        budget = quantum_body()
        budget["preprocessing"]["quantum_pca"]["discovery_shots"] = 10 ** 9      # the budget is not a request field
        self.error(self.submit(budget), 422, "invalid_field")
        classical = quantum_body(pca_method="classical")
        self.error(self.submit(classical), 422, "invalid_field", "preprocessing.quantum_pca")
        self.assertEqual(self.fits(), [])                                        # nothing was fitted

    def test_named_two_feature_fit_keeps_original_scoring_space(self):
        body = quantum_body(k=1, quantum_pca={"preset": QUANTUM_PCA_SELECTED_PRESET, "seed": 7})
        body["features"] = ["mean_texture", "mean_radius"]
        queued = self.run_to_end(body)
        run_id = queued["runs"][0]["run_id"]
        envelope = self.client.get(f"/api/v1/runs/{run_id}").json()
        record = envelope["record"]
        self.assertEqual(record["status"], "completed", record["failure_reason"])
        fit = envelope["representation_fit"]
        self.assertEqual(fit["feature_order"], ["mean_radius", "mean_texture"])
        self.assertEqual(fit["fit_population"]["n_samples"], N)
        self.assertEqual(fit["components"], 1)
        self.assertEqual(fit["feature_panel"]["planned_tomography_settings"], 3)
        self.assertEqual(fit["resources"]["tomography_settings"], 3)
        self.assertEqual(len(record["outputs"]["evaluation"]["feature_names"]), 30)
        self.assertEqual(record["configuration"]["representation"]["input_metadata"]["evaluation_policy"], "full_original_zscore")

    def test_named_preset_rejects_dimensions_after_constant_column_removal(self):
        path = self.dir / "wdbc.data"
        rows = [line.split(",") for line in path.read_text().splitlines()]
        for row in rows:
            row[4] = "0.1"  # A rounded standard deviation can be nonzero even when the column is constant.
        path.write_text("\n".join(",".join(row) for row in rows))
        validation = self.client.post("/api/v1/datasets/validate", json={"dataset_id": "wdbc"}).json()
        self.assertIn("mean_perimeter", validation["checks"]["zero_variance_features"])
        body = quantum_body(k=2, quantum_pca={"preset": QUANTUM_PCA_SELECTED_PRESET, "seed": 7})
        body["features"] = ["mean_radius", "mean_texture", "mean_perimeter"]
        self.error(self.submit(body), 422, "limit_exceeded", "preprocessing.pca_components")
        body["features"] = ["mean_radius", "mean_perimeter"]
        self.error(self.submit(body), 422, "limit_exceeded", "features")
        self.assertEqual(self.fits(), [])

    def test_named_paired_fit_matches_subset_and_original_space_bandwidth(self):
        methods = [{"method": "spectral", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"}}]
        body = quantum_body(k=1, methods=methods, pca_method="compare",
                            quantum_pca={"preset": QUANTUM_PCA_SELECTED_PRESET, "seed": 7})
        body["features"] = ["mean_texture", "mean_radius"]
        queued = self.run_to_end(body)
        left, right = [self.client.get(f"/api/v1/runs/{run['run_id']}").json() for run in queued["runs"]]
        self.assertEqual([left["representation_fit"]["branch"], right["representation_fit"]["branch"]],
                         ["classical", "quantum"])
        self.assertEqual(left["representation_fit"]["fit_input_sha256"], right["representation_fit"]["fit_input_sha256"])
        a, b = left["record"], right["record"]
        self.assertEqual(a["sample_ids"], b["sample_ids"])
        scoring = a["configuration"]["evaluation"]["identity"]
        self.assertEqual(scoring, b["configuration"]["evaluation"]["identity"])
        self.assertEqual(len(scoring["feature_names"]), 30)
        self.assertEqual(a["configuration"]["graph"]["sigma"], b["configuration"]["graph"]["sigma"])

    def test_one_fit_per_submission_reused_by_every_run_with_costs_kept_separate(self):
        methods = [{"method": "kmeans", "config": {"n_init": 4, "random_state": 0}},
                   {"method": "spectral", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"}},
                   {"method": "qaoa", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"},
                    "config": {"p": 1, "final_shots": 256}, "optimizer": {"method": "cobyla"},
                    "budget": {"max_objective_evaluations": 6, "max_shots": 0}, "initial_parameters": [0.2, 0.2]}]
        submitted = self.run_to_end(quantum_body(methods=methods))
        run_ids = [r["run_id"] for r in submitted["runs"]]
        self.assertEqual(len(self.fits()), 1)                                    # fitted once
        fit = json.loads(self.fits()[0].read_text())
        self.assertEqual((fit["status"], fit["branch"], fit["components"], fit["quantum_seed"]), ("completed", "quantum", 2, 7))
        raw, _ = load_wdbc(self.dir / "wdbc.data")
        legacy_input = FeatureData(raw.sample_ids, raw.feature_names, raw.X[:, list(range(30))])
        legacy_scaled, _, _ = prepare_full_pca(legacy_input, "zscore")
        self.assertEqual(fit["fit_input"], feature_identity(legacy_scaled))
        self.assertEqual(fit["fit_population"]["n_samples"], N)                  # all rows, not the subset
        self.assertEqual(len(fit["fit_population"]["feature_names"]), 30)
        self.assertEqual(fit["resources"]["discovery_shots"], 1048576)
        self.assertGreater(fit["resources"]["tomography_shots"], fit["resources"]["tomography_accepted_shots"])  # rejected kept
        stages = [stage for run_id, stage in self.stages if run_id == run_ids[0]]
        self.assertEqual(stages[:3], ["subset", "representation_fit", "subset"])
        self.assertNotIn("representation_fit", [stage for run_id, stage in self.stages if run_id != run_ids[0]])
        for index, run_id in enumerate(run_ids):
            envelope = self.client.get(f"/api/v1/runs/{run_id}").json()
            record = envelope["record"]
            self.assertEqual(record["status"], "completed", record["failure_reason"])
            meta = record["configuration"]["representation"]["input_metadata"]
            self.assertEqual(meta["pca_source_id"], fit["representation_id"])
            self.assertEqual(meta["representation_reused"], index > 0)
            self.assertEqual(meta["fit_cost_accounted_in"], f"fits/{fit['representation_id']}.json")
            self.assertEqual(record["configuration"]["representation"]["fit_population"], "no_new_fit")
            # Sample alignment: the clustered rows are the selected subset; Silhouette uses all 30 scaled features.
            selection = record["dataset"]["selection"]
            self.assertEqual((selection["n_samples"], selection["labels_used"]), (6, False))
            self.assertEqual(len(record["sample_ids"]), 6)
            self.assertEqual(record["outputs"]["evaluation"]["sample_ids"], record["sample_ids"])
            self.assertEqual(len(record["outputs"]["evaluation"]["feature_names"]), 30)
            summary = envelope["representation_fit"]
            self.assertEqual((summary["available"], summary["fit_population"]["n_features"]), (True, 30))
            exported = json.loads(self.client.get(envelope["links"]["representation_fit.json"]).text)
            self.assertEqual(len(exported["scores"]), N)
        qaoa = self.client.get(f"/api/v1/runs/{run_ids[2]}").json()["record"]
        self.assertEqual(qaoa["resources"]["total"]["shots"], 256)              # solver shots only, no PCA shots

    def test_failed_reconstruction_fails_every_run_with_no_classical_fallback(self):
        submitted = self.run_to_end(quantum_body(k=4, methods=[{"method": "kmeans"}, {"method": "spectral"}]))
        for run in submitted["runs"]:
            status = self.client.get(f"/api/v1/runs/{run['run_id']}/status").json()
            self.assertEqual(status["state"], "failed")
            self.assertIn("quantum-assisted PCA unresolved", status["error"])
            self.assertIn("no classical fallback", status["error"])
            self.error(self.client.get(f"/api/v1/runs/{run['run_id']}"), 404, "run_incomplete")
        (fit_file,) = self.fits()                                                # the failed fit is kept, once
        fit = json.loads(fit_file.read_text())
        self.assertEqual(fit["status"], "unresolved")
        self.assertEqual(fit["resources"]["discovery_shots"], 1048576)           # spent measurements recorded

    def test_a_duplicate_submission_starts_no_second_fit(self):
        first = self.run_to_end(quantum_body(), key="same")
        again = self.submit(quantum_body(), key="same")
        self.assertEqual(again.json(), first)
        self.app.state.worker.wait_idle(60)
        self.assertEqual(len(self.fits()), 1)

    def test_classical_runs_are_unchanged(self):
        body = quantum_body(pca_method="classical")
        body["preprocessing"].pop("quantum_pca")
        submitted = self.run_to_end(body)
        record = self.client.get(f"/api/v1/runs/{submitted['runs'][0]['run_id']}").json()
        self.assertEqual(record["record"]["status"], "completed")
        self.assertNotIn("representation_fit", record)
        self.assertEqual(self.fits(), [])


if __name__ == "__main__":
    unittest.main()
