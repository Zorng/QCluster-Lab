"""Backend tests (Issue #39). Offline: a small file in the WDBC format stands in for the real data.

Run from the repository root:

    .venv/bin/python -m unittest discover -s app/backend/tests -v
"""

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

from qcluster_api import contract, jobs  # noqa: E402
from qcluster_api.app import Settings, create_app  # noqa: E402
from qcluster_api.jobs import DatasetSource, JobStore  # noqa: E402
from quantum_clustering.data import FEATURE_NAMES  # noqa: E402

N_ROWS = 24


def write_wdbc(path: Path, *, broken_row: int | None = None) -> None:
    """24 rows in two well-separated groups, in the real file's 32-field layout."""
    rng = np.random.default_rng(7)
    lines = []
    for i in range(N_ROWS):
        group = i % 2
        values = rng.normal(loc=10.0 + 6.0 * group, scale=1.0, size=30)
        fields = [str(900000 + i), "M" if group else "B", *(f"{v:.6f}" for v in values)]
        if broken_row == i + 1:
            fields[3] = ""
        lines.append(",".join(fields))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def qaoa_entry(**changes):
    entry = {"method": "qaoa", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"},
             "config": {"p": 1, "penalty": 1.0, "optimization_shots": 0, "final_shots": 256, "seed": 1234},
             "optimizer": {"method": "cobyla"}, "budget": {"max_objective_evaluations": 6, "max_shots": 0},
             "initial_parameters": [0.2, 0.2]}
    entry.update(changes)
    return {k: v for k, v in entry.items() if v is not None}


def frozen(noise):
    return qaoa_entry(optimizer=None, budget=None, initial_parameters=None, parameters=[0.3, 0.4], noise=noise)


def body(n=6, methods=None, **changes):
    request = {"dataset_id": "wdbc", "subset": {"n_samples": n, "seed": 3},
               "preprocessing": {"scaling": "zscore", "pca_components": 2},
               "methods": methods or [{"method": "kmeans", "config": {"n_init": 4, "random_state": 0}}],
               "evaluation": {"metrics": ["silhouette", "ari"], "space": "zscore_original_features"}}
    request.update(changes)
    return request


class ApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.data = self.dir / "wdbc.data"
        write_wdbc(self.data)
        self.results = self.dir / "results"
        self.client = self.start()
        self.keys = 0

    def start(self) -> TestClient:
        source = DatasetSource("wdbc", self.data, "Test WDBC", "CC BY 4.0", None)
        self.app = create_app(Settings(project_root=ROOT, results_dir=self.results, datasets=[source]))
        return TestClient(self.app)

    def tearDown(self) -> None:
        self.app.state.worker.wait_idle(60)
        self.app.state.worker.stop()
        self.tmp.cleanup()

    def submit(self, request, key=None):
        self.keys += 1
        return self.client.post("/api/v1/runs", json=request, headers={"Idempotency-Key": key or f"key-{self.keys}"})

    def run_to_end(self, request):
        response = self.submit(request)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.app.state.worker.wait_idle(120))
        return response.json()

    def assert_error(self, response, status, code, field=None):
        self.assertEqual(response.status_code, status, response.text)
        error = response.json()["error"]
        self.assertEqual(error["code"], code, error)
        if field is not None:
            self.assertEqual(error.get("field"), field, error)
        return error


class Capabilities(ApiTestCase):
    def test_lists_supported_planned_and_limits(self):
        caps = self.client.get("/api/v1/capabilities").json()
        options = {o["id"]: o for o in caps["options"]}
        self.assertEqual(caps["execution"]["hardware"], False)
        self.assertEqual(options["qaoa"]["limits"]["n_samples"]["max"], 20)
        self.assertEqual(options["gate_noise"]["limits"]["n_samples"]["max"], 8)
        self.assertEqual(options["csv_upload"]["status"], "planned")
        self.assertTrue(options["csv_upload"]["reason"])


class Datasets(ApiTestCase):
    def test_validation_passes_and_marks_the_reference_column(self):
        result = self.client.post("/api/v1/datasets/validate", json={"dataset_id": "wdbc"}).json()
        self.assertTrue(result["valid"])
        self.assertEqual(result["n_rows"], N_ROWS)
        self.assertEqual([f["name"] for f in result["features"]], list(FEATURE_NAMES))
        self.assertEqual(result["reference"], {"name": "diagnosis", "role": "evaluation_only", "counts": {"B": 12, "M": 12}})
        self.assertNotIn("diagnosis", [f["name"] for f in result["features"]])

    def test_failed_validation_lists_the_problem_row(self):
        write_wdbc(self.data, broken_row=5)
        result = self.client.post("/api/v1/datasets/validate", json={"dataset_id": "wdbc"}).json()
        self.assertFalse(result["valid"])
        self.assertEqual(result["problems"][0]["row"], 5)
        self.assertEqual(result["problems"][0]["code"], "missing_value")
        self.assertIn("no imputation", result["problems"][0]["message"])

    def test_absent_file_and_unknown_dataset(self):
        self.data.unlink()
        result = self.client.post("/api/v1/datasets/validate", json={"dataset_id": "wdbc"}).json()
        self.assertEqual(result["problems"][0]["code"], "file_not_found")
        self.assert_error(self.client.post("/api/v1/datasets/validate", json={"dataset_id": "nope"}), 404, "dataset_not_found")
        self.assert_error(self.submit(body()), 422, "dataset_invalid")


class RequestValidation(ApiTestCase):
    def test_reference_column_unknown_features_and_typos(self):
        self.assert_error(self.submit(body(features=["mean_radius", "diagnosis"])), 422, "reference_column_as_feature", "features")
        self.assert_error(self.submit(body(features=["mean_radius", "mean_colour"])), 422, "unknown_feature", "features")
        self.assert_error(self.submit({**body(), "subsett": {}}), 422, "invalid_field")
        bad_kmeans = body(methods=[{"method": "kmeans", "config": {"n_init": 0}}])
        self.assertIn("n_init", self.assert_error(self.submit(bad_kmeans), 422, "invalid_field")["field"])

    def test_limits_are_rechecked_server_side(self):
        error = self.assert_error(self.submit(body(n=21, methods=[qaoa_entry()])), 422, "limit_exceeded", "subset.n_samples")
        self.assertEqual((error["limit"], error["value"]), (20, 21))
        self.assert_error(self.submit(body(n=1)), 422, "limit_exceeded", "subset.n_samples")
        self.assert_error(self.submit(body(n=25)), 422, "limit_exceeded", "subset.n_samples")
        self.assert_error(self.submit(body(n=6, preprocessing={"scaling": "zscore", "pca_components": 6})),
                          422, "limit_exceeded", "preprocessing.pca_components")
        knn = {"method": "spectral", "graph": {"kind": "knn_rbf", "sigma": "median_pairwise_distance",
                                               "n_neighbors": 6, "symmetrization": "union"}}
        self.assert_error(self.submit(body(n=6, methods=[knn])), 422, "limit_exceeded", "methods[0].graph.n_neighbors")

    def test_noise_rules(self):
        for noise in ({"gate": True, "readout": False}, {"gate": True, "readout": True}):
            self.assert_error(self.submit(body(methods=[qaoa_entry(noise=noise)])), 422, "noise_requires_frozen_angles")
        self.assert_error(self.submit(body(n=10, methods=[frozen({"gate": True, "readout": False})])),
                          422, "limit_exceeded", "subset.n_samples")
        self.assert_error(self.submit(body(methods=[frozen(None) | {"parameters": [0.3]}])), 422, "invalid_field")

    def test_ari_needs_the_silhouette_space_and_idempotency_key_is_required(self):
        self.assert_error(self.submit(body(evaluation={"metrics": ["ari"], "space": "zscore_original_features"})),
                          422, "invalid_field", "evaluation.metrics")
        response = self.client.post("/api/v1/runs", json=body())
        self.assert_error(response, 422, "idempotency_key_required")


class Runs(ApiTestCase):
    def test_three_methods_complete_and_ids_carry_through_to_records_and_exports(self):
        methods = [{"method": "kmeans", "config": {"n_init": 4, "random_state": 0}},
                   {"method": "spectral", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"}},
                   qaoa_entry()]
        submitted = self.run_to_end(body(n=6, methods=methods))
        self.assertEqual([r["method"] for r in submitted["runs"]], ["kmeans", "spectral", "qaoa"])
        comparison = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}").json()
        self.assertEqual([r["state"] for r in comparison["runs"]], ["completed"] * 3)
        for run in submitted["runs"]:
            run_id = run["run_id"]
            envelope = self.client.get(f"/api/v1/runs/{run_id}").json()
            self.assertEqual(envelope["record"]["run_id"], run_id)
            self.assertEqual(envelope["comparison_id"], submitted["comparison_id"])
            self.assertTrue(envelope["display_projection"]["available"])
            saved = json.loads((self.results / run_id / "record.json").read_text())
            saved["outputs"]["artifacts"].pop("directory")
            self.assertEqual(envelope["record"], saved)           # the response is the saved record
            self.assertFalse(envelope["record"]["dataset"]["selection"]["labels_used"])
            for name, link in envelope["links"].items():
                exported = self.client.get(link)
                self.assertEqual(exported.status_code, 200, name)
                self.assertNotIn(str(self.results), exported.text, name)     # server paths never leave
                self.assertIn(run_id, exported.headers["content-disposition"])
                if name != "record.json":                                  # served unchanged, CRLF included
                    with (self.results / run_id / name).open(encoding="utf-8", newline="") as source:
                        on_disk = source.read()
                    self.assertEqual(exported.text, contract.scrub_text(on_disk, str(self.results / run_id)))
        qaoa = self.client.get(f"/api/v1/runs/{submitted['runs'][2]['run_id']}").json()["record"]
        self.assertIsNotNone(qaoa["outputs"]["graph"]["weights"])                # the circuit view needs it
        self.assertEqual(self.client.get(f"/api/v1/runs/{submitted['runs'][2]['run_id']}/status").json()["noise"], "ideal")

    def test_paired_noise_conditions_run_at_the_same_frozen_angles(self):
        conditions = [None, {"gate": True, "readout": False}, {"gate": False, "readout": True}, {"gate": True, "readout": True}]
        submitted = self.run_to_end(body(n=4, methods=[frozen(c) for c in conditions]))
        statuses = [self.client.get(f"/api/v1/runs/{r['run_id']}/status").json() for r in submitted["runs"]]
        self.assertEqual([s["noise"] for s in statuses], ["ideal", "gate", "readout", "gate_and_readout"])
        records = [self.client.get(f"/api/v1/runs/{r['run_id']}").json()["record"] for r in submitted["runs"]]
        self.assertTrue(all(r["status"] == "completed" for r in records))
        noise = [r["configuration"]["execution"].get("noise") for r in records]
        self.assertIsNone(noise[0])
        self.assertEqual([bool(n and n["gate"]) for n in noise], [False, True, False, True])
        self.assertEqual(len(noise[3]["readout"]["wires"]), 4)                  # one calibration row per wire
        self.assertTrue(all(r["configuration"]["parameters"]["fixed"] == [0.3, 0.4] for r in records))

    def test_several_optimizers_in_one_submission_are_labelled(self):
        entries = [qaoa_entry(optimizer={"method": m}) for m in ("cobyla", "spsa", "adam")]
        submitted = self.run_to_end(body(n=4, methods=entries))
        statuses = [self.client.get(f"/api/v1/runs/{r['run_id']}/status").json() for r in submitted["runs"]]
        self.assertEqual([s["optimizer"] for s in statuses], ["cobyla", "spsa", "adam"])
        self.assertEqual([s["state"] for s in statuses], ["completed"] * 3)
        records = [self.client.get(f"/api/v1/runs/{r['run_id']}").json()["record"] for r in submitted["runs"]]
        self.assertEqual([r["configuration"]["optimizer"]["method"] for r in records], ["cobyla", "spsa", "adam"])
        frozen_status = self.client.get(f"/api/v1/runs/{self.run_to_end(body(n=4, methods=[frozen(None)]))['runs'][0]['run_id']}/status").json()
        self.assertIsNone(frozen_status["optimizer"])

    def test_readout_noise_can_be_trained(self):
        # Since #55 the package applies readout noise during training too; only gate noise needs frozen angles.
        submitted = self.run_to_end(body(n=4, methods=[qaoa_entry(noise={"gate": False, "readout": True})]))
        record = self.client.get(f"/api/v1/runs/{submitted['runs'][0]['run_id']}").json()["record"]
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["configuration"]["parameters"]["mode"], "optimized")
        self.assertIsNotNone(record["configuration"]["execution"]["noise"]["readout"])
        self.assertEqual(record["outputs"]["qaoa"]["exact_probability_expectation"]["distribution"], "noise_configured")

    def test_idempotency(self):
        first = self.submit(body(), key="same")
        again = self.submit(body(), key="same")
        self.assertEqual(again.json(), first.json())
        self.assertEqual(len(self.app.state.store.data["jobs"]), 1)              # no second run started
        self.assert_error(self.submit(body(n=7), key="same"), 409, "idempotency_conflict")

    def test_invalid_runs_are_stored_and_returned_as_such(self):
        isolated = {"method": "spectral", "graph": {"kind": "knn_rbf", "sigma": "median_pairwise_distance",
                                                    "n_neighbors": 1, "symmetrization": "mutual"}}
        submitted = self.run_to_end(body(n=8, methods=[isolated]))
        envelope = self.client.get(f"/api/v1/runs/{submitted['runs'][0]['run_id']}").json()
        record = envelope["record"]
        self.assertEqual((envelope["state"], record["status"]), ("completed", "completed"))
        self.assertEqual(record["validity"], {"valid": False, "reason": "isolated_vertices_degree_zero"})
        for metric in record["metrics"].values():
            self.assertTrue(metric["value"] is not None or metric["reason"])   # unavailable is null + reason, never 0
        status = self.client.get(f"/api/v1/runs/{submitted['runs'][0]['run_id']}/status").json()
        self.assertEqual(status["state"], "completed")                           # validity is read from the record

    def test_failed_runs_are_stored_by_the_package_runner_and_returned_as_failed(self):
        import quantum_clustering.kmeans as kmeans
        original = kmeans.fit_kmeans
        kmeans.fit_kmeans = lambda *a, **k: (_ for _ in ()).throw(ValueError("solver exploded"))
        try:
            submitted = self.run_to_end(body())
        finally:
            kmeans.fit_kmeans = original
        run_id = submitted["runs"][0]["run_id"]
        envelope = self.client.get(f"/api/v1/runs/{run_id}").json()
        self.assertEqual((envelope["state"], envelope["record"]["status"]), ("failed", "failed"))
        self.assertIn("solver exploded", envelope["record"]["failure_reason"])
        self.assertTrue((self.results / run_id / "record.json").is_file())    # stored, like every attempt
        self.assertIn(run_id, [row["run_id"] for row in self.client.get("/api/v1/runs").json()])
        self.assertEqual(self.client.get(f"/api/v1/runs/{run_id}/status").json()["state"], "failed")

    def test_listing_is_newest_first_and_paged(self):
        self.run_to_end(body())
        self.run_to_end(body(subset={"n_samples": 6, "seed": 4}))
        page = self.client.get("/api/v1/runs", params={"limit": 1})
        self.assertEqual(len(page.json()), 1)
        self.assertEqual(page.headers["x-next-cursor"], "1")
        rest = self.client.get("/api/v1/runs", params={"limit": 1, "cursor": "1"})
        self.assertNotIn("x-next-cursor", rest.headers)
        self.assertEqual(page.json()[0]["method"], "kmeans")
        self.assertIn("metric_silhouette_reason", page.json()[0])


class JobState(ApiTestCase):
    def test_a_job_whose_process_died_is_reported_lost(self):
        run_id = "run-" + "a" * 32
        store = self.app.state.store
        with store.lock:
            store.data["jobs"][run_id] = {"run_id": run_id, "comparison_id": None, "method": "kmeans", "noise": None,
                                          "state": "running", "stage": "kmeans", "submitted_at": None,
                                          "started_at": None, "finished_at": None, "error": None}
            store._save()
        restarted = JobStore(store.path)                 # what a new server process sees
        self.assertEqual(restarted.job(run_id)["state"], "lost")
        self.app.state.worker.stop()
        self.client = self.start()
        self.assertEqual(self.client.get(f"/api/v1/runs/{run_id}/status").json()["state"], "lost")
        error = self.assert_error(self.client.get(f"/api/v1/runs/{run_id}"), 404, "run_incomplete")
        self.assertIn("lost", error["message"])

    def test_an_error_without_a_record_fails_visibly(self):
        original = jobs.WRAPPERS["kmeans"]
        jobs.WRAPPERS["kmeans"] = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated crash"))
        try:
            submitted = self.run_to_end(body())
        finally:
            jobs.WRAPPERS["kmeans"] = original
        status = self.client.get(f"/api/v1/runs/{submitted['runs'][0]['run_id']}/status").json()
        self.assertEqual((status["state"], status["error"]), ("failed", "RuntimeError: simulated crash"))
        self.assert_error(self.client.get(f"/api/v1/runs/{submitted['runs'][0]['run_id']}"), 404, "run_incomplete")

    def test_ids_cannot_reach_other_files(self):
        for path in ("/api/v1/runs/..%2F..%2Fetc", "/api/v1/runs/..%2Fwdbc.data", "/api/v1/runs/run-1/exports/record.json"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 404, path)             # rejected by the router or the ID pattern
            self.assertIn(response.json()["error"]["code"], ("not_found", "run_not_found"), path)
        traversal = self.client.get("/api/v1/runs/run-" + "b" * 32 + "/exports/..%2Fjobs.json")
        self.assertEqual(traversal.status_code, 404)
        self.assert_error(self.client.get("/api/v1/runs/run-" + "b" * 32 + "/exports/jobs.json"), 404, "export_not_found")
        self.assert_error(self.client.get("/api/v1/comparisons/cmp-x"), 404, "comparison_not_found")


if __name__ == "__main__":
    unittest.main()
