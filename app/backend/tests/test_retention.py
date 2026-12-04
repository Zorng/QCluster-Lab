"""Temporary application storage, result bundles, receipts and cleanup (#77).

Every test uses an isolated temporary results directory and a controllable clock.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app/backend"))
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from qcluster_api.app import Settings, create_app  # noqa: E402
from qcluster_api.jobs import DatasetSource  # noqa: E402
from test_api import body, write_wdbc  # noqa: E402
from test_quantum_pca_api import quantum_body, write_low_rank_wdbc  # noqa: E402


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


class RetentionCase(unittest.TestCase):
    low_rank = False

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (write_low_rank_wdbc if self.low_rank else write_wdbc)(self.dir / "wdbc.data")
        self.results = self.dir / "results"
        self.clock = Clock()
        self.keys = 0
        self.client = self.start()

    def start(self, *, enabled: bool = True) -> TestClient:
        source = DatasetSource("wdbc", self.dir / "wdbc.data", "Test WDBC", "CC BY 4.0", None)
        self.app = create_app(Settings(project_root=ROOT, results_dir=self.results, studies_dir=self.dir, datasets=[source],
                                       retention_hours=24, tombstone_days=7, cleanup_enabled=enabled,
                                       clock=self.clock, start_janitor=False))
        self.addCleanup(self.app.state.worker.stop)
        return TestClient(self.app)

    def submit(self, request, key=None):
        self.keys += 1
        return self.client.post("/api/v1/runs", json=request, headers={"Idempotency-Key": key or f"r-{self.keys}"})

    def finished(self, request=None, key=None):
        response = self.submit(request or body(), key)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertTrue(self.app.state.worker.wait_idle(180))
        return response.json()

    def bundle(self, submitted):
        return self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}/bundle",
                               headers={"X-Job-Token": submitted["job_token"]})

    def receipt(self, submitted, sha, token=None):
        return self.client.post(f"/api/v1/comparisons/{submitted['comparison_id']}/receipt", json={"bundle_sha256": sha},
                                headers={"X-Job-Token": token or submitted["job_token"]})

    def sweep(self):
        return self.app.state.retention.run_once()

    def error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["error"]["code"], code, response.text)
        return response.json()["error"]


class Bundles(RetentionCase):
    def test_bundle_holds_every_record_and_export_and_its_digest_is_stable(self):
        submitted = self.finished(body(methods=[{"method": "kmeans", "config": {"n_init": 4, "random_state": 0}},
                                                {"method": "spectral"}]))
        first, second = self.bundle(submitted), self.bundle(submitted)
        self.assertEqual(first.status_code, 200, first.text)
        sha = first.headers["X-Bundle-SHA256"]
        self.assertEqual(sha, hashlib.sha256(first.content).hexdigest())
        self.assertEqual(first.content, second.content)                     # deterministic bytes
        data = first.json()
        self.assertEqual((data["kind"], data["bundle_version"], data["complete"]), ("qcluster_result_bundle", 1, True))
        self.assertEqual([run["method"] for run in data["runs"]], ["kmeans", "spectral"])
        for run in data["runs"]:
            self.assertEqual(run["envelope"]["record"]["run_id"], run["run_id"])
            self.assertEqual(set(run["exports"]), {"record.csv", "summary.csv", "input_features.csv"})
            self.assertNotIn(str(self.results), json.dumps(run))              # no server paths

    def test_only_the_submitting_client_can_download_or_acknowledge(self):
        submitted = self.finished()
        self.error(self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}/bundle"), 403, "job_token_invalid")
        guessed = {**submitted, "job_token": "0" * 64}
        self.error(self.bundle(guessed), 403, "job_token_invalid")
        sha = self.bundle(submitted).headers["X-Bundle-SHA256"]
        self.error(self.receipt(submitted, sha, token="f" * 64), 403, "job_token_invalid")
        # A token is per comparison: another submission's token does not open this one.
        other = self.finished(body(n=7))
        self.error(self.receipt(submitted, sha, token=other["job_token"]), 403, "job_token_invalid")
        self.assertEqual(self.sweep(), [])                                   # nothing was received: nothing removed

    def test_a_retried_submission_gets_the_same_token(self):
        first = self.finished(key="same")
        again = self.submit(body(), key="same").json()
        self.assertEqual(again["job_token"], first["job_token"])
        self.assertEqual(self.bundle(again).status_code, 200)

    def test_unfinished_comparisons_have_no_bundle(self):
        submitted = self.submit(body()).json()
        response = self.bundle(submitted)
        if response.status_code == 409:                                     # still queued or running
            self.error(response, 409, "comparison_not_finished")
        self.assertTrue(self.app.state.worker.wait_idle(120))

    def test_failed_runs_are_bundled_as_failed_never_fabricated(self):
        submitted = self.finished()
        store = self.app.state.store
        run_id = submitted["runs"][0]["run_id"]
        store.update(run_id, state="failed", error="RuntimeError: simulated failure")
        (self.results / run_id / "record.json").unlink()
        data = self.bundle(submitted).json()
        self.assertFalse(data["complete"])
        self.assertIsNone(data["runs"][0]["envelope"])
        self.assertEqual(data["runs"][0]["error"], "RuntimeError: simulated failure")


class Receipts(RetentionCase):
    def test_only_a_matching_digest_is_a_receipt_and_repeating_it_is_harmless(self):
        submitted = self.finished()
        self.error(self.receipt(submitted, "a" * 64), 409, "bundle_mismatch")   # e.g. an interrupted download
        self.assertEqual(self.sweep(), [])                                   # no premature deletion
        sha = self.bundle(submitted).headers["X-Bundle-SHA256"]
        first = self.receipt(submitted, sha).json()
        again = self.receipt(submitted, sha).json()
        self.assertEqual((first["duplicate"], again["duplicate"]), (False, True))
        self.assertEqual(first["received_at"], again["received_at"])

    def test_receipt_makes_results_eligible_and_removal_is_explained(self):
        submitted = self.finished()
        cid, run_id = submitted["comparison_id"], submitted["runs"][0]["run_id"]
        sha = self.bundle(submitted).headers["X-Bundle-SHA256"]
        self.receipt(submitted, sha)
        self.assertEqual(self.sweep(), [cid])
        self.assertFalse((self.results / run_id).exists())
        error = self.error(self.client.get(f"/api/v1/comparisons/{cid}"), 410, "results_removed")
        self.assertEqual(error["details"]["reason"], "received")
        self.error(self.client.get(f"/api/v1/runs/{run_id}"), 410, "results_removed")
        self.error(self.client.get(f"/api/v1/runs/{run_id}/exports/record.csv"), 410, "results_removed")
        # A retried acknowledgement after cleanup is still answered as received.
        self.assertTrue(self.receipt(submitted, sha).json()["duplicate"])
        # The same Idempotency-Key does not rerun the computation while the tombstone lasts.
        self.assertEqual(self.submit(body(), key="r-1").json()["comparison_id"], cid)


class Expiry(RetentionCase):
    def test_unreceived_results_expire_after_the_declared_period(self):
        submitted = self.finished()
        cid = submitted["comparison_id"]
        retention = self.client.get(f"/api/v1/comparisons/{cid}").json()["retention"]
        self.assertEqual((retention["retention_hours"], retention["received_at"], retention["cleanup_enabled"]), (24, None, True))
        self.clock.advance(hours=23)
        self.assertEqual(self.sweep(), [])
        self.clock.advance(hours=2)
        self.assertEqual(self.sweep(), [cid])
        error = self.error(self.client.get(f"/api/v1/comparisons/{cid}"), 410, "results_removed")
        self.assertEqual(error["details"]["reason"], "expired")
        self.error(self.bundle(submitted), 410, "results_removed")

    def test_tombstones_and_idempotency_keys_are_forgotten_after_their_own_expiry(self):
        submitted = self.finished(key="k")
        self.clock.advance(hours=25)
        self.sweep()
        self.clock.advance(days=8)
        self.sweep()
        self.error(self.client.get(f"/api/v1/comparisons/{submitted['comparison_id']}"), 404, "comparison_not_found")
        self.assertNotIn("k", self.app.state.store.data["idempotency"])

    def test_queued_and_running_jobs_are_never_removed(self):
        submitted = self.finished()
        self.app.state.store.update(submitted["runs"][0]["run_id"], state="running")
        self.clock.advance(days=30)
        self.assertEqual(self.sweep(), [])
        self.assertTrue((self.results / submitted["runs"][0]["run_id"]).is_dir())

    def test_nothing_is_deleted_while_cleanup_is_disabled(self):
        self.client = self.start(enabled=False)
        submitted = self.finished()
        sha = self.bundle(submitted).headers["X-Bundle-SHA256"]
        self.assertTrue(self.receipt(submitted, sha).json()["cleanup"]["eligible"])
        self.clock.advance(days=30)
        self.assertEqual(self.sweep(), [])
        self.assertTrue((self.results / submitted["runs"][0]["run_id"]).is_dir())

    def test_older_unmanaged_comparisons_and_records_are_left_alone(self):
        submitted = self.finished()
        store = self.app.state.store
        store.data["comparisons"][submitted["comparison_id"]].pop("managed")   # as written before #77
        loose = self.results / ("run-" + "1" * 32)
        loose.mkdir()
        (loose / "record.json").write_text("{}", encoding="utf-8")
        self.clock.advance(days=30)
        self.assertEqual(self.sweep(), [])
        self.assertTrue(loose.is_dir())
        self.assertTrue((self.results / submitted["runs"][0]["run_id"]).is_dir())

    def test_a_restart_marks_unfinished_jobs_lost_and_starts_their_retention(self):
        submitted = self.finished()
        run_id = submitted["runs"][0]["run_id"]
        self.app.state.store.update(run_id, state="running", finished_at=None)
        self.app.state.worker.stop()
        self.client = self.start()                                           # a new process reads the table
        status = self.client.get(f"/api/v1/runs/{run_id}/status").json()
        self.assertEqual(status["state"], "lost")
        self.assertIsNotNone(status["finished_at"])                          # the retention period has a start
        self.clock.advance(hours=25)
        self.assertEqual(self.sweep(), [submitted["comparison_id"]])


class SharedFits(RetentionCase):
    low_rank = True

    def test_a_fit_still_used_by_a_kept_submission_survives_cleanup(self):
        first = self.finished(quantum_body())
        second = self.finished(quantum_body(), key="other")
        store = self.app.state.store
        fit_id = store.job(first["runs"][0]["run_id"])["fit_ids"][0]
        self.assertTrue((self.results / "fits" / f"{fit_id}.json").is_file())
        store.update(second["runs"][0]["run_id"], fit_ids=[*store.job(second["runs"][0]["run_id"])["fit_ids"], fit_id])
        sha = self.bundle(first).headers["X-Bundle-SHA256"]
        bundle = self.bundle(first).json()
        self.assertIn(fit_id, bundle["fits"])                                # the browser gets the fit itself
        self.receipt(first, sha)
        self.assertEqual(self.sweep(), [first["comparison_id"]])
        self.assertTrue((self.results / "fits" / f"{fit_id}.json").is_file())  # still referenced by `second`
        sha2 = self.bundle(second).headers["X-Bundle-SHA256"]
        self.receipt(second, sha2)
        self.sweep()
        self.assertFalse((self.results / "fits" / f"{fit_id}.json").exists())


if __name__ == "__main__":
    unittest.main()
