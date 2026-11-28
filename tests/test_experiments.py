from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from quantum_clustering.data import EvaluationLabels, FeatureData
from quantum_clustering.experiments import MetricUnavailable, load_configuration, run_experiment, run_fixture_experiment
from quantum_clustering.fixtures import feature_fixture
from quantum_clustering.interfaces import ObjectiveFailure, ResourceUsage, SolverResult
from quantum_clustering.run_records import (
    code_provenance, export_records_csv, export_summary_csv, feature_identity,
    load_run, plot_run_summary, summary_rows, validate_run_record,
)

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.config = load_configuration(ROOT / "configs/fixture_experiment.json")

    def fixture(self, outcome="valid", **kwargs):
        config = deepcopy(self.config)
        config["solver"]["outcome"] = outcome
        return run_fixture_experiment(config, project_root=ROOT, output_dir=self.output, **kwargs)

    @staticmethod
    def simple_pipeline(features, tracker):
        tracker.record_usage("training", ResourceUsage())
        tracker.record_usage("final", ResourceUsage())
        return SolverResult(features.sample_ids, (0, 0, 1, 1), "completed")

    def run_custom(self, pipeline=None, **kwargs):
        return run_experiment(pipeline or self.simple_pipeline, feature_fixture(), dataset={"id": "test-fixture"},
                              configuration={"solver": {"n_clusters": 2}}, project_root=ROOT,
                              output_dir=self.output, **kwargs)

    def test_success_records_real_provenance_inputs_and_artifacts(self):
        record = self.fixture()
        directory = self.output / record["run_id"]
        self.assertEqual(set(p.name for p in directory.iterdir()),
                         {"record.json", "record.csv", "summary.csv", "input_features.csv"})
        self.assertEqual(load_run(directory / "record.json"), record)
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["kind"], "fixture")
        self.assertEqual(len(record["code"]["commit"]), 40)
        self.assertIsInstance(record["code"]["dirty"], bool)
        self.assertEqual(len(record["code"]["source_sha256"]), 64)
        self.assertIsNotNone(record["versions"]["python"])
        self.assertEqual(record["dataset"]["input_sha256"], feature_identity(feature_fixture())["input_sha256"])
        self.assertEqual(record["resources"]["total"]["objective_evaluations"], 1)
        self.assertEqual(record["resources"]["total"]["shots"], 0)
        self.assertEqual(record["metrics"]["ari"], {"value": None, "reason": "not_configured"})
        with (directory / "input_features.csv").open(newline="", encoding="utf-8") as source:
            rows = list(csv.reader(source))
        self.assertEqual(rows[0], ["sample_id", "coordinate_x", "coordinate_y"])
        self.assertEqual([r[0] for r in rows[1:]], list(feature_fixture().sample_ids))

    def test_all_outcomes_persist_and_export_without_filtering(self):
        records = [self.fixture(outcome) for outcome in ("valid", "invalid", "failed")]
        self.assertEqual(len({r["run_id"] for r in records}), 3)
        self.assertEqual([r["status"] for r in records], ["completed", "completed", "failed"])
        self.assertEqual([r["validity"]["valid"] for r in records], [True, False, False])
        self.assertEqual(len(summary_rows(records)), 3)
        for exporter, name in ((export_summary_csv, "all-summary.csv"), (export_records_csv, "all-records.csv")):
            path = exporter(records, self.output / name)
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]["status"], "failed")
        self.assertEqual(json.loads(rows[0]["configuration"]), records[0]["configuration"])

    def test_exception_retains_failed_stage_timing_and_consumed_shots(self):
        def failing(features, tracker):
            tracker.record_usage("training", ResourceUsage(2, 2, 32))
            with tracker.stage("final_sampling", phase="final"):
                raise ObjectiveFailure("measurement failed", ResourceUsage(1, 1, 16))

        record = self.run_custom(failing)
        self.assertEqual(record["status"], "failed")
        self.assertIn("ObjectiveFailure", record["failure_reason"])
        self.assertEqual(record["resources"]["total"]["shots"], 48)
        self.assertIn("final_sampling", record["timing"]["components_seconds"])
        self.assertTrue((self.output / record["run_id"] / "record.json").is_file())

    def test_unreported_usage_is_null_with_a_reason(self):
        def uninstrumented(features, tracker):
            return SolverResult(features.sample_ids, (0, 0, 1, 1), "completed")

        record = self.run_custom(uninstrumented)
        self.assertIsNone(record["resources"]["total"]["shots"])
        self.assertEqual(record["resources"]["unavailable"]["training"], "adapter_did_not_report_usage")

    def test_misaligned_solver_output_becomes_a_saved_failed_attempt(self):
        def wrong_order(features, tracker):
            return SolverResult(tuple(reversed(features.sample_ids)), (0, 0, 1, 1), "completed")

        record = self.run_custom(wrong_order)
        self.assertEqual(record["status"], "failed")
        self.assertIsNone(record["outputs"]["solver"])
        self.assertIn("rejected_solver", record["outputs"])
        self.assertIn("row order", record["failure_reason"])

    def test_metrics_are_hooks_with_separate_geometry_and_aligned_labels(self):
        features = feature_fixture()
        references = EvaluationLabels(tuple(reversed(features.sample_ids)), ("M", "M", "B", "B"))

        def metric(scoring, solver, labels):
            self.assertEqual(scoring.sample_ids, solver.sample_ids)
            self.assertEqual(labels.diagnosis, ("B", "B", "M", "M"))
            return .25  # Synthetic callback value, not an implemented clustering metric.

        record = self.run_custom(metrics={"toy_score": metric}, evaluation_features=features,
                                 evaluation_labels=references)
        self.assertEqual(record["metrics"]["toy_score"], {"value": .25, "reason": None})
        self.assertEqual(record["outputs"]["evaluation"]["reference_labels"]["diagnosis"], ["B", "B", "M", "M"])
        self.assertEqual(record["outputs"]["evaluation"]["X"], features.X.tolist())

    def test_metric_errors_are_explained_and_invalid_runs_are_not_scored(self):
        def unavailable(*args):
            raise MetricUnavailable("not enough observations")

        callbacks = {"undefined": unavailable, "nonfinite": lambda *args: np.nan,
                     "complex": lambda *args: np.complex128(1 + 2j)}
        record = self.run_custom(metrics=callbacks, evaluation_features=feature_fixture())
        self.assertEqual(record["status"], "completed")
        for name in callbacks:
            self.assertIsNone(record["metrics"][name]["value"])
            self.assertIsNotNone(record["metrics"][name]["reason"])

        def invalid(features, tracker):
            return SolverResult(features.sample_ids, (0, 0, 0, 0), "completed", reason="one_group")

        def forbidden(*args):
            self.fail("invalid partitions must not enter a metric callback")

        result = self.run_custom(invalid, metrics={"toy_score": forbidden}, evaluation_features=feature_fixture())
        self.assertEqual(result["metrics"]["toy_score"]["reason"], "invalid_or_failed_partition")

    def test_timing_boundary_excludes_metrics_and_includes_shared_setup(self):
        clock = [0.]

        def pipeline(features, tracker):
            with tracker.stage("solver"):
                clock[0] += 2.
                return self.simple_pipeline(features, tracker)

        def slow_metric(*args):
            clock[0] += 10.
            return .5

        with patch("quantum_clustering.experiments.perf_counter", side_effect=lambda: clock[0]):
            record = self.run_custom(pipeline, shared_setup_seconds=.25,
                                     metrics={"toy_score": slow_metric}, evaluation_features=feature_fixture())
        self.assertEqual(record["timing"]["measured_pipeline_seconds"], 2.)
        self.assertEqual(record["timing"]["end_to_end_seconds"], 2.25)
        self.assertEqual(record["timing"]["metrics_seconds"], 10.)

    def test_input_identity_tracks_order_columns_values_and_original_is_preserved(self):
        original = feature_fixture()
        base = feature_identity(original)["input_sha256"]
        reordered = FeatureData(tuple(reversed(original.sample_ids)), original.feature_names, original.X[::-1])
        columns = FeatureData(original.sample_ids, tuple(reversed(original.feature_names)), original.X[:, ::-1])
        self.assertNotEqual(base, feature_identity(reordered)["input_sha256"])
        self.assertNotEqual(base, feature_identity(columns)["input_sha256"])

        def mutating(features, tracker):
            features.X[0, 0] = 999.
            return self.simple_pipeline(features, tracker)

        record = self.run_custom(mutating)
        self.assertEqual(record["dataset"]["input_sha256"], base)
        self.assertEqual(original.X[0, 0], 0.)
        with (self.output / record["run_id"] / "input_features.csv").open(newline="") as source:
            self.assertEqual(list(csv.reader(source))[1][1], "0.0")

    def test_no_reuse_or_overwrite_and_safe_run_identifiers(self):
        first = self.fixture(run_id="same-run")
        with self.assertRaises(FileExistsError):
            self.fixture(run_id="same-run")
        for identifier in ("../outside", "", "a/b", "a\\b"):
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                self.fixture(run_id=identifier)
        self.assertFalse(first["reuse"]["reused"])
        edited = deepcopy(first); edited["reuse"]["reused"] = True
        with self.assertRaises(ValueError):
            validate_run_record(edited)

    def test_invalid_records_and_unsupported_fixture_settings_are_rejected(self):
        valid = self.fixture()
        for change in (lambda r: r.update(schema_version=2),
                       lambda r: r["resources"]["total"].update(shots=99),
                       lambda r: r["timing"].update(end_to_end_seconds=-1),
                       lambda r: r["metrics"]["ari"].update(value=np.nan)):
            record = deepcopy(valid); change(record)
            with self.assertRaises(ValueError):
                validate_run_record(record)
        config = deepcopy(self.config); config["execution"]["noise"] = {"gate_probability": .01}
        with self.assertRaises(ValueError):
            run_fixture_experiment(config, project_root=ROOT, output_dir=self.output)

    def test_missing_git_provenance_is_explicit(self):
        info = code_provenance(self.output)
        self.assertIsNone(info["commit"])
        self.assertIsNone(info["dirty"])
        self.assertIn("provenance_error", info)

    def test_resource_budget_overrun_is_a_failed_record_with_actual_usage(self):
        config = deepcopy(self.config)
        config["budget"]["max_objective_evaluations"] = 0
        # The fixture respects the cap, returns its initial vector, and invents no loss.
        record = run_fixture_experiment(config, project_root=ROOT, output_dir=self.output)
        self.assertEqual(record["resources"]["training"]["objective_evaluations"], 0)
        self.assertIsNone(record["outputs"]["optimizer"]["loss"])

        def overrunning(features, tracker):
            tracker.record_usage("training", ResourceUsage(2))
            return self.simple_pipeline(features, tracker)

        result = run_experiment(overrunning, feature_fixture(), dataset={"id": "test"},
                                configuration={"budget": {"max_objective_evaluations": 1, "max_shots": 0}},
                                project_root=ROOT, output_dir=self.output)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["resources"]["training"]["objective_evaluations"], 2)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional plotting dependency")
    def test_plot_accepts_all_outcomes_and_exports_png(self):
        records = [self.fixture(outcome) for outcome in ("valid", "invalid", "failed")]
        target = plot_run_summary(records, self.output / "summary.png")
        self.assertTrue(target.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(target.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
