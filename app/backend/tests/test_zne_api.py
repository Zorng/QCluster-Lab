"""Live frozen-parameter ZNE diagnostics (#83): source checks, limits, the queued job, records and retention."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app/backend"))
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

import quantum_clustering.zne as zne_module  # noqa: E402
from qcluster_api.app import Settings, create_app  # noqa: E402
from qcluster_api.jobs import DatasetSource  # noqa: E402
from test_api import body, qaoa_entry, write_wdbc  # noqa: E402

KMEANS = {"method": "kmeans", "config": {"n_init": 4, "random_state": 0}}


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.now


class ZneApi(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_wdbc(self.dir / "wdbc.data")
        self.results = self.dir / "results"
        self.app = create_app(Settings(project_root=ROOT, results_dir=self.results, studies_dir=self.dir, cleanup_enabled=True,
                                       clock=Clock(), start_janitor=False,
                                       datasets=[DatasetSource("wdbc", self.dir / "wdbc.data", "Test WDBC", "CC BY 4.0", None)]))
        self.addCleanup(self.app.state.worker.stop)
        self.client = TestClient(self.app)
        self.keys = 0

    # ---- helpers ---------------------------------------------------------------------------------
    def post(self, path, payload, key=None):
        self.keys += 1
        return self.client.post(path, json=payload, headers={"Idempotency-Key": key or f"z-{self.keys}"})

    def source(self, n=6, methods=None):
        response = self.post("/api/v1/runs", body(n=n, methods=methods or [qaoa_entry()]))
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.app.state.worker.wait_idle(120))
        return response.json()

    def diagnose(self, run_id, key=None, **extra):
        return self.post("/api/v1/diagnostics/zne", {"source_run_id": run_id, "repeats": 3, **extra}, key)

    def finished(self, response):
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.app.state.worker.wait_idle(180))
        return self.client.get(f"/api/v1/diagnostics/{response.json()['diagnostic_id']}").json()

    def error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["error"]["code"], code, response.text)
        return response.json()["error"]

    def bundle_text(self, submitted):
        response = self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}/bundle",
                                   headers={"X-Job-Token": submitted["job_token"]})
        return response.text, response.headers["X-Bundle-SHA256"]

    # ---- tests -------------------------------------------------------------------------------------
    def test_a_bounded_source_run_to_diagnostic_flow(self):
        submitted = self.source()
        run_id = submitted["runs"][0]["run_id"]
        record_file = self.results / run_id / "record.json"
        before = hashlib.sha256(record_file.read_bytes()).hexdigest()
        stages = []
        update = self.app.state.store.update
        self.app.state.store.update = lambda rid, **c: (stages.append(c["stage"]) if c.get("stage") else None, update(rid, **c))[1]
        response = self.diagnose(run_id)
        diagnostic = self.finished(response)
        self.assertTrue(response.json()["diagnostic_id"].startswith("zne-"))
        self.assertEqual(diagnostic["source_run_id"], run_id)
        self.assertEqual(diagnostic["state"], "completed")
        self.assertEqual(stages, ["reconstruction", "simulation", "record"])
        record = diagnostic["record"]
        self.assertEqual((record["kind"], record["schema_version"], record["diagnostic_id"]), ("qaoa_zne_diagnostic", 1, diagnostic["diagnostic_id"]))
        # The rebuilt circuit reproduces the source's own exact ideal cost: graph, objective and angles agree.
        self.assertTrue(record["reconstruction_check"]["passed"], record["reconstruction_check"])
        source = json.loads(record_file.read_text())
        self.assertEqual(record["configuration"]["frozen_parameters"], source["outputs"]["qaoa"]["parameters"])
        self.assertEqual(record["configuration"]["graph_weights"], source["outputs"]["graph"]["weights"])
        self.assertEqual(record["configuration"]["scales"], [1, 3, 5])
        self.assertIsNone(record["noise_model"]["readout"])                                     # gate noise only
        # Equal total budgets per repeat; executions counted apart from sampled shots.
        summary = {row["method"]: row for row in record["outputs"]["summary"]}
        self.assertEqual(summary["Unmitigated"]["shots"], summary["ZNE"]["shots"])
        self.assertEqual(summary["ZNE"]["shots"], 3 * 3072)
        self.assertEqual(record["resources"]["diagnostic"]["circuit_executions"], 4)          # ideal + 3 scales
        self.assertEqual(record["resources"]["diagnostic"]["shots"], 2 * 3 * 3072)
        for repeat in record["outputs"]["repeats"]:
            self.assertEqual([s["scale"] for s in repeat["samples"]], [1, 1, 3, 5])
        # The source run is untouched: same file, same metrics.
        self.assertEqual(hashlib.sha256(record_file.read_bytes()).hexdigest(), before)
        # The submission behaves like any other: status, bundle (with the diagnostic) and receipt.
        status = self.client.get(f"/api/v1/comparisons/{response.json()['comparison_id']}").json()
        self.assertEqual([(r["method"], r["source_run_id"]) for r in status["runs"]], [("zne_diagnostic", run_id)])
        text, sha = self.bundle_text(response.json())
        bundle = json.loads(text)
        self.assertEqual(bundle["runs"], [])
        self.assertEqual(bundle["diagnostics"][0]["record"]["diagnostic_id"], diagnostic["diagnostic_id"])
        self.assertTrue(bundle["complete"])
        receipt = self.client.post(f"/api/v1/comparisons/{response.json()['comparison_id']}/receipt",
                                   json={"bundle_sha256": sha}, headers={"X-Job-Token": response.json()["job_token"]})
        self.assertEqual(receipt.status_code, 200, receipt.text)
        self.assertEqual(self.app.state.retention.run_once(), [response.json()["comparison_id"]])
        self.assertFalse((self.results / diagnostic["diagnostic_id"]).exists())                 # removed with its submission
        self.assertTrue(record_file.is_file())                                                  # the source is another submission
        self.error(self.client.get(f"/api/v1/diagnostics/{diagnostic['diagnostic_id']}"), 410, "results_removed")

    def test_submission_is_idempotent(self):
        run_id = self.source()["runs"][0]["run_id"]
        first = self.diagnose(run_id, key="same").json()
        again = self.diagnose(run_id, key="same").json()
        self.assertEqual((again["diagnostic_id"], again["job_token"]), (first["diagnostic_id"], first["job_token"]))
        self.error(self.diagnose(run_id, key="same", repeats=2), 409, "idempotency_conflict")
        self.assertTrue(self.app.state.worker.wait_idle(180))

    def test_ineligible_sources_are_refused_with_their_reason_before_scheduling(self):
        kmeans = self.source(methods=[KMEANS])["runs"][0]["run_id"]
        self.error(self.diagnose(kmeans), 422, "source_not_qaoa")
        self.error(self.diagnose("run-" + "0" * 32), 404, "run_not_found")
        too_big = self.source(n=10)["runs"][0]["run_id"]
        error = self.error(self.diagnose(too_big), 422, "too_many_qubits")
        self.assertIn("at most 8", error["message"])
        self.assertEqual(self.diagnose("../etc/passwd").status_code, 422)                       # never a path
        self.assertEqual(self.diagnose(kmeans, repeats=31).status_code, 422)
        caps = {o["id"]: o for o in self.client.get("/api/v1/capabilities").json()["options"] if o["area"] == "execution"}
        self.assertEqual(caps["zne"]["limits"]["n_samples"]["max"], 8)
        self.assertEqual(caps["zne"]["limits"]["max_gates_per_circuit"], 600)
        self.assertEqual(len(self.app.state.store.data["comparisons"]), 2)                     # nothing was queued

    def test_an_expired_source_needs_the_browser_bundle_which_is_validated(self):
        submitted = self.source()
        run_id = submitted["runs"][0]["run_id"]
        text, sha = self.bundle_text(submitted)
        self.client.post(f"/api/v1/comparisons/{submitted['comparison_id']}/receipt", json={"bundle_sha256": sha},
                         headers={"X-Job-Token": submitted["job_token"]})
        self.app.state.retention.run_once()                                                     # the server copy is gone
        error = self.error(self.diagnose(run_id), 410, "source_removed")
        self.assertIn("source_bundle", error["message"])
        self.error(self.diagnose(run_id, source_bundle={"text": text, "sha256": "0" * 64}), 422, "source_bundle_invalid")
        diagnostic = self.finished(self.diagnose(run_id, source_bundle={"text": text, "sha256": sha}))
        self.assertEqual(diagnostic["state"], "completed")
        self.assertEqual(diagnostic["record"]["configuration"]["parameter_source"]["kind"], "browser_bundle")
        self.assertTrue(diagnostic["record"]["reconstruction_check"]["passed"])

    def test_altered_sources_are_refused_or_fail_reconstruction(self):
        submitted = self.source()
        run_id = submitted["runs"][0]["run_id"]
        text, _ = self.bundle_text(submitted)

        def edited(change):
            bundle = json.loads(text)
            change(bundle["runs"][0]["envelope"]["record"])
            edited_text = json.dumps(bundle)
            return {"text": edited_text, "sha256": hashlib.sha256(edited_text.encode()).hexdigest()}

        def angles(record):
            record["outputs"]["qaoa"]["parameters"] = [0.1]
        self.error(self.diagnose(run_id, source_bundle=edited(angles)), 422, "frozen_angles_missing")

        def objective(record):
            record["configuration"]["objective"]["penalty"] = 99.0
        self.error(self.diagnose(run_id, source_bundle=edited(objective)), 422, "objective_mismatch")

        def identity(record):
            record["outputs"]["graph"]["sample_ids"] = list(reversed(record["outputs"]["graph"]["sample_ids"]))
        self.error(self.diagnose(run_id, source_bundle=edited(identity)), 422, "graph_identity_mismatch")

        def exact(record):                                                                      # consistent-looking, wrong
            record["outputs"]["qaoa"]["exact_probability_expectation"]["value"] += 0.5
        diagnostic = self.finished(self.diagnose(run_id, source_bundle=edited(exact)))
        self.assertEqual(diagnostic["state"], "failed")
        self.assertIn("reconstruction mismatch", diagnostic["error"])
        self.assertFalse(diagnostic["record"]["reconstruction_check"]["passed"])

    def test_a_failed_scale_is_kept_and_its_work_counted_never_extrapolated(self):
        real = zne_module._simulate

        def flaky(circuit, angles, scale, gate_noise, row):
            if gate_noise is not None and scale == 5:
                row["circuit_execution_attempts"] += 1
                raise RuntimeError("simulated failure at scale 5")
            return real(circuit, angles, scale, gate_noise, row)

        zne_module._simulate = flaky
        self.addCleanup(setattr, zne_module, "_simulate", real)
        run_id = self.source()["runs"][0]["run_id"]
        diagnostic = self.finished(self.diagnose(run_id))
        record = diagnostic["record"]
        stages = {row["scale"]: row for row in record["outputs"]["circuit_stages"] if row["condition"] == "noisy"}
        self.assertEqual(stages[5]["status"], "failed")
        self.assertEqual(stages[3]["status"], "completed")
        for repeat in record["outputs"]["repeats"]:
            self.assertIsNone(repeat["zne"])                                                     # no two-scale estimate
            discarded = [s for s in repeat["samples"] if s["status"] == "discarded"]
            self.assertEqual({s["scale"] for s in discarded}, {1, 3})                            # kept, marked discarded
        self.assertEqual(record["resources"]["circuit_execution_attempts"], 4)
        self.assertEqual(record["resources"]["diagnostic"]["circuit_executions"], 3)
        self.assertEqual(diagnostic["state"], "failed")
        self.assertIn("scale 5", diagnostic["error"])


if __name__ == "__main__":
    unittest.main()
