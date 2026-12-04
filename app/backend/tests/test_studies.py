"""Saved notebook studies through the API (Issue #65). Offline: trimmed REAL exports in
tests/fixtures/studies (built by app/backend/scripts/make_study_fixtures.py)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app/backend"))
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from qcluster_api.app import Settings, create_app  # noqa: E402
from qcluster_api.jobs import DatasetSource  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures/studies"
SOURCES = json.loads((FIXTURES / "SOURCES.json").read_text())
NB22 = SOURCES["pca_clustering"]
ZNE_FULL, ZNE_SKIPPED = SOURCES["zne"]            # sorted names; the run without a WDBC source is the second
NB20 = SOURCES["full_feature_pca"]["study_id"]
EDGE = SOURCES["edge"]


class StudiesApi(unittest.TestCase):
    def client(self, studies: Path) -> TestClient:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = create_app(Settings(project_root=ROOT, results_dir=Path(tmp.name), studies_dir=studies,
                                  datasets=[DatasetSource("wdbc", Path(tmp.name) / "absent.data", "x", "y", None)]))
        self.addCleanup(app.state.worker.stop)
        return TestClient(app)

    def setUp(self) -> None:
        self.api = self.client(FIXTURES / "real")

    def get(self, path: str):
        response = self.api.get(f"/api/v1/studies{path}")
        return response, (response.json() if response.headers.get("content-type", "").startswith("application/json") else None)

    # ---- catalog ---------------------------------------------------------------------------------
    def test_catalog_lists_every_kind_with_its_folder_and_status(self):
        kinds = {k["kind"]: k for k in self.get("")[1]["kinds"]}
        self.assertEqual(set(kinds), {"full_feature_pca", "zne", "pca_clustering", "two_feature_pca", "optimizer_comparison"})
        self.assertEqual(kinds["optimizer_comparison"]["folder"], "results/optimizer_comparison/evaluation-*/")
        self.assertEqual(kinds["pca_clustering"]["folder"], "results/full_feature_pca_clustering/study-*/")
        self.assertIn("earlier", kinds["two_feature_pca"]["title"].lower())
        zne = {s["study_id"]: s for s in kinds["zne"]["studies"]}
        self.assertEqual(zne[ZNE_FULL]["status"], "completed")
        self.assertEqual(zne[ZNE_SKIPPED]["status"], "partial")
        self.assertIn("wdbc: skipped", zne[ZNE_SKIPPED]["reason"])
        for kind in kinds.values():
            for study in kind["studies"]:
                self.assertFalse(Path(study["location"]).is_absolute())        # never a server path

    def test_an_empty_results_folder_lists_kinds_with_no_studies(self):
        api = self.client(Path(tempfile.mkdtemp()))
        kinds = api.get("/api/v1/studies").json()["kinds"]
        self.assertEqual([k["studies"] for k in kinds], [[]] * 5)
        self.assertTrue(all(k["notebook"].endswith(".ipynb") and k["folder"].startswith("results/") for k in kinds))

    # ---- each kind, from real exports ---------------------------------------------------------------
    def test_full_feature_pca_keeps_both_dimensions_measurement_work_and_the_axes_caveat(self):
        study = self.get(f"/full_feature_pca/{NB20}")[1]
        self.assertEqual(study["status"], "completed")
        components = {c["k"]: c for c in study["result"]["components"]}
        self.assertEqual(set(components), {2, 4})
        self.assertAlmostEqual(components[2]["classical"]["captured_variance"], 0.632432, places=5)
        fit = components[4]["fits"][0]
        self.assertEqual(fit["resources"]["tomography_settings"], 243)
        self.assertEqual(len(fit["principal_angles_radians"]), 4)
        self.assertIn("not a set of ordered classical axes", " ".join(study["result"]["notes"]))
        self.assertEqual(study["configuration"]["seeds"], [7, 42, 101])

    def test_zne_compares_estimates_with_the_exact_value_and_keeps_the_source_run(self):
        study = self.get(f"/zne/{ZNE_FULL}")[1]
        instances = {i["instance"]: i for i in study["result"]["instances"]}
        wdbc = instances["wdbc"]
        self.assertEqual(wdbc["parameter_source"]["run_id"], "run-af9ca030b64d4b6780cb5c62d630afa9")
        rmse = {row["method"]: row["rmse"] for row in wdbc["summary"]}
        self.assertAlmostEqual(rmse["ZNE"], 0.0532, places=4)                 # the documented verification run
        self.assertAlmostEqual(rmse["Unmitigated"], 0.02669, places=4)
        self.assertEqual({s["scale"] for s in instances["fixture"]["stages"] if s["condition"] == "noisy"}, {1, 3, 5})
        self.assertIn("not cluster assignments", " ".join(study["result"]["notes"]))
        skipped = {i["instance"]: i for i in self.get(f"/zne/{ZNE_SKIPPED}")[1]["result"]["instances"]}["wdbc"]
        self.assertEqual((skipped["status"], skipped["summary"]), ("skipped", []))
        self.assertIsNone(skipped["exact_ideal_expectation"])                  # never an invented value

    def test_pca_clustering_reads_the_manifest_tables_and_costs(self):
        study = self.get(f"/pca_clustering/{NB22}")[1]
        result = study["result"]
        self.assertEqual(result["attempt_counts"], {"valid": 144, "invalid": 0, "failed": 0, "skipped": 0})
        self.assertEqual({(r["components"], r["method"]) for r in result["paired_summary"]},
                         {(k, m) for k in (2, 4) for m in ("kmeans", "spectral", "qaoa")})
        self.assertGreater(result["accounting"]["pca_shots_recorded"], 0)       # PCA cost, separate from solvers
        self.assertEqual(len(result["fits"]), 8)
        self.assertEqual(study["code"]["commit"], "fa1aacaf3b43ac4f04caab5b5e24d3a0d1f079aa")

    def test_earlier_two_feature_study_is_labelled_and_readable(self):
        catalog = {k["kind"]: k for k in self.get("")[1]["kinds"]}
        study_id = catalog["two_feature_pca"]["studies"][0]["study_id"]
        study = self.get(f"/two_feature_pca/{study_id}")[1]
        self.assertEqual(study["configuration"]["feature_names"], ["mean_radius", "mean_texture"])
        self.assertTrue(study["result"]["summaries"])

    def test_optimizer_comparison_shows_cobyla_spsa_and_adam_side_by_side(self):
        study = self.get(f"/optimizer_comparison/{SOURCES['optimizer_comparison']}")[1]
        self.assertEqual(study["status"], "completed")
        rows = {(r["condition"], r["optimizer"]): r for r in study["result"]["summary"]}
        self.assertEqual(set(rows), {(c, o) for c in ("exact_reference", "ideal_finite_shot") for o in ("cobyla", "spsa", "adam")})
        for row in rows.values():                        # the columns the view shows, all saved
            for key in ("silhouette", "ari", "median_optimizer_seconds", "median_circuits", "median_shots"):
                self.assertIsNotNone(row[key], key)
        self.assertEqual(rows[("ideal_finite_shot", "spsa")]["median_shots"], 102400)
        self.assertEqual(len(study["result"]["attempts"]), 24)
        self.assertTrue(all(a["run_id"].startswith("run-") for a in study["result"]["attempts"]))
        png = self.api.get(f"/api/v1/studies/optimizer_comparison/{SOURCES['optimizer_comparison']}/artifacts/convergence_exact_reference.png")
        self.assertEqual(png.status_code, 200)

    # ---- failed, missing and malformed -----------------------------------------------------------------
    def test_failed_missing_and_malformed_are_explicit(self):
        failed = self.client(FIXTURES / "edge/failed_fit").get(f"/api/v1/studies/full_feature_pca/{EDGE['failed_fit']}").json()
        self.assertEqual(failed["status"], "partial")
        four = next(c for c in failed["result"]["components"] if c["k"] == 4)
        bad = next(f for f in four["fits"] if f["status"] == "failed")
        self.assertIsNone(bad["quantum_captured_variance"])
        self.assertIn("derived fixture", bad["reason"])
        for edge, status in (("missing", "incomplete"), ("malformed", "malformed")):
            study = self.client(FIXTURES / f"edge/{edge}").get(f"/api/v1/studies/pca_clustering/{EDGE[edge]}").json()
            self.assertEqual(study["status"], status, study["reason"])
            self.assertIsNone(study["result"])
            self.assertEqual(study["artifacts"], [])
        unknown = self.api.get("/api/v1/studies/pca_clustering/study-" + "0" * 32)
        self.assertEqual(unknown.json()["error"]["code"], "study_not_found")
        self.assertEqual(self.api.get("/api/v1/studies/nope/x").json()["error"]["code"], "study_not_found")

    # ---- artifacts --------------------------------------------------------------------------------
    def test_artifacts_are_allow_listed_and_scrubbed(self):
        study = self.get(f"/pca_clustering/{NB22}")[1]
        paths = [a["path"] for a in study["artifacts"]]
        run_files = [p for p in paths if p.startswith("runs/")]
        self.assertTrue(run_files)
        for path in run_files:
            body = self.api.get(f"/api/v1/studies/pca_clustering/{NB22}/artifacts/{path}")
            self.assertEqual(body.status_code, 200, path)
            self.assertNotIn("ML-QC-Clustering", body.text, path)               # the teammate's D:\\ folder
        png = self.api.get(f"/api/v1/studies/pca_clustering/{NB22}/artifacts/paired_quality.png")
        self.assertEqual((png.headers["content-type"], png.content[:4]), ("image/png", b"\x89PNG"))
        self.assertTrue(png.headers["content-disposition"].startswith("inline"))
        table = self.api.get(f"/api/v1/studies/pca_clustering/{NB22}/artifacts/paired_summary.csv")
        self.assertTrue(table.headers["content-disposition"].startswith("attachment"))
        for path in ("..%2F..%2Fzne_experiments", "SOURCES.json", "runs/run-x/record.json"):
            response = self.api.get(f"/api/v1/studies/pca_clustering/{NB22}/artifacts/{path}")
            self.assertEqual(response.status_code, 404, path)

    # ---- capabilities and execution requests --------------------------------------------------------
    def test_capabilities_separate_supported_study_only_and_saved_results(self):
        caps = {(o["area"], o["id"]): o for o in self.api.get("/api/v1/capabilities").json()["options"]}
        self.assertEqual(caps[("method", "qaoa")]["status"], "supported")
        self.assertEqual(caps[("preprocessing", "quantum_pca")]["status"], "study_only")
        self.assertEqual(caps[("execution", "zne")]["status"], "study_only")
        self.assertEqual({k for (area, k), o in caps.items() if area == "study" and o["status"] == "saved_results"},
                         {"full_feature_pca", "zne", "pca_clustering", "two_feature_pca", "optimizer_comparison"})
        self.assertNotIn("planned", {caps[("execution", "zne")]["status"], caps[("preprocessing", "quantum_pca")]["status"]})

    def test_running_a_study_only_operation_is_refused_with_its_reason(self):
        body = {"dataset_id": "wdbc", "subset": {"n_samples": 8, "seed": 1},
                "preprocessing": {"scaling": "zscore", "pca_components": 2, "pca_method": "quantum"},
                "methods": [{"method": "kmeans"}]}
        response = self.api.post("/api/v1/runs", json=body, headers={"Idempotency-Key": "q"})
        self.assertEqual(response.status_code, 501)
        self.assertEqual(response.json()["error"]["code"], "capability_study_only")
        self.assertIn("Notebooks 20 and 22", response.json()["error"]["message"])
        body["preprocessing"]["pca_method"] = "classical"
        body["methods"] = [{"method": "qaoa", "parameters": [0.3, 0.4], "mitigation": "zne"}]
        response = self.api.post("/api/v1/runs", json=body, headers={"Idempotency-Key": "z"})
        self.assertEqual((response.status_code, response.json()["error"]["field"]), (501, "methods[0].mitigation"))


if __name__ == "__main__":
    unittest.main()
