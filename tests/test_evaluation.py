from pathlib import Path
import tempfile
import unittest

import numpy as np

from quantum_clustering.data import EvaluationLabels, FeatureData
from quantum_clustering.evaluation import (
    MetricResult, align_features, align_reference_labels, evaluate_ari, evaluate_clustering,
    evaluate_silhouette, partition_diagnostics, prepare_evaluation_space,
    primary_metric_callbacks, run_evaluated_experiment, summarize_evaluation_runs,
)
from quantum_clustering.experiments import run_experiment
from quantum_clustering.fixtures import feature_fixture, label_fixture
from quantum_clustering.interfaces import ResourceUsage, SolverResult
from quantum_clustering.kmeans import KMeansConfig, run_kmeans_experiment
from quantum_clustering.run_records import load_run, summary_rows

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.features = feature_fixture()
        self.references = label_fixture()
        self.space = prepare_evaluation_space(self.features)
        self.result = SolverResult(self.features.sample_ids, (0, 0, 1, 1), "completed")

    def test_hand_computed_one_dimensional_silhouette(self):
        # Endpoint a=1, b=9.5 => 17/19; inner point a=1, b=8.5 => 15/17.
        data = FeatureData(self.features.sample_ids, ("x",), np.array([[0.], [1.], [9.], [10.]]))
        space = prepare_evaluation_space(data)
        score = evaluate_silhouette(space.features, self.result)
        self.assertEqual(score.status, "available")
        self.assertAlmostEqual(score.value, (17/19 + 15/17) / 2)

    def test_metric_results_keep_real_zero_and_negative_scores_distinct_from_unavailable(self):
        self.assertEqual(MetricResult(0.).status, "available")
        self.assertEqual(MetricResult(-.5).value, -.5)
        self.assertEqual(MetricResult(None, "missing_reference").status, "unavailable")
        for value in (float("nan"), float("inf"), True, 1j):
            with self.assertRaises(ValueError):
                MetricResult(value)

    def test_hand_verifiable_ari_and_arbitrary_group_names(self):
        self.assertEqual(evaluate_ari(self.result, self.references).value, 1.)
        renamed = SolverResult(self.features.sample_ids, (7, 7, 2, 2), "completed")
        crossed = SolverResult(self.features.sample_ids, (0, 1, 0, 1), "completed")
        self.assertEqual(evaluate_ari(renamed, self.references).value, 1.)
        self.assertEqual(evaluate_ari(crossed, self.references).value, -.5)
        self.assertAlmostEqual(evaluate_silhouette(self.space.features, self.result).value,
                               evaluate_silhouette(self.space.features, renamed).value)

    def test_reordered_feature_solver_and_reference_ids_preserve_scores(self):
        indices = [2, 0, 3, 1]
        ids = tuple(self.features.sample_ids[i] for i in indices)
        reordered_features = FeatureData(ids, self.space.features.feature_names, self.space.features.X[indices])
        reordered_references = EvaluationLabels(ids, tuple(self.references.diagnosis[i] for i in indices))
        reordered_solver = SolverResult(ids, tuple(self.result.labels[i] for i in indices), "completed")
        expected = evaluate_clustering(self.space, self.result, self.references)["metrics"]
        self.assertEqual(evaluate_ari(self.result, reordered_references).value, 1.)
        self.assertAlmostEqual(evaluate_silhouette(reordered_features, self.result).value, expected["silhouette"]["value"])
        self.assertAlmostEqual(evaluate_silhouette(self.space.features, reordered_solver).value, expected["silhouette"]["value"])
        np.testing.assert_array_equal(align_features(reordered_features, self.features.sample_ids).X, self.space.features.X)

    def test_alignment_rejects_missing_extra_duplicate_ids_and_bad_reference_coding(self):
        for references in (
            EvaluationLabels(("a", "a", "b", "c"), ("B", "B", "M", "M")),
            EvaluationLabels(self.features.sample_ids, ("B",)),
            EvaluationLabels(self.features.sample_ids, ("B", "", "M", "M")),
            EvaluationLabels(("a", "b", "c", "d"), ("B", "B", "M", "M")),
        ):
            with self.subTest(references=references):
                self.assertIsNone(evaluate_ari(self.result, references).value)
                with self.assertRaises(ValueError):
                    align_reference_labels(references, self.features.sample_ids)
        other = FeatureData(("a", "b", "c", "d"), self.features.feature_names, self.features.X)
        self.assertIn("ids_mismatch", evaluate_silhouette(other, self.result).reason)
        missing = FeatureData(self.features.sample_ids[:3], self.features.feature_names, self.features.X[:3])
        self.assertIsNone(evaluate_silhouette(missing, self.result).value)

    def test_reference_pool_can_include_other_samples(self):
        pool = EvaluationLabels((*self.references.sample_ids, "extra"), (*self.references.diagnosis, "B"))
        self.assertEqual(evaluate_ari(self.result, pool).value, 1.)

    def test_shared_space_is_label_free_and_preserves_fit_provenance(self):
        fit = FeatureData(("f1", "f2", "f3"), ("x", "constant"), np.array([[0., 7.], [2., 7.], [4., 7.]]))
        target = FeatureData(("t1", "t2"), fit.feature_names, np.array([[10., 7.], [12., 7.]]))
        space = prepare_evaluation_space(fit, evaluation_features=target)
        np.testing.assert_allclose(space.features.X[:, 0], (target.X[:, 0] - 2.) / np.std([0., 2., 4.]))
        self.assertEqual(space.to_dict()["scaler"]["fit_sample_ids"], list(fit.sample_ids))
        self.assertEqual(space.to_dict()["scaler"]["dropped_features"], ["constant"])
        self.assertEqual(space.features.feature_names, ("x",))
        self.assertFalse(space.features.X.flags.writeable)
        with self.assertRaises(TypeError):
            prepare_evaluation_space(fit, evaluation_labels=self.references)
        with self.assertRaises(ValueError):
            prepare_evaluation_space(FeatureData(fit.sample_ids, ("x",), np.ones((3, 1))))

    def test_invalid_partitions_have_reasons_instead_of_scores(self):
        cases = (
            SolverResult(self.features.sample_ids, (0, 0, 0, 0), "completed", reason="one_group"),
            SolverResult(self.features.sample_ids, (0, 1, 2, 3), "completed", n_clusters=4),
            SolverResult(self.features.sample_ids, None, "failed", reason="backend_failure"),
            SolverResult(self.features.sample_ids, None, "completed", reason="no_partition"),
        )
        for result in cases:
            with self.subTest(result=result):
                evaluation = evaluate_clustering(self.space, result, self.references)
                self.assertFalse(evaluation["partition"]["valid"])
                for score in evaluation["metrics"].values():
                    self.assertIsNone(score["value"])
                    self.assertTrue(score["reason"])
        self.assertTrue(cases[1].valid)  # Contract permits k=n; headline-quality policy excludes it.
        self.assertEqual(partition_diagnostics(cases[1])["singleton_count"], 4)

    def test_an_individual_singleton_is_flagged_but_not_automatically_invalid(self):
        result = SolverResult(self.features.sample_ids, (0, 1, 1, 1), "completed")
        self.assertTrue(partition_diagnostics(result)["valid"])
        self.assertEqual(partition_diagnostics(result)["cluster_sizes"], {"0": 1, "1": 3})
        self.assertEqual(partition_diagnostics(result)["singleton_count"], 1)
        self.assertIsNotNone(evaluate_silhouette(self.space.features, result).value)

    def test_two_samples_cannot_have_a_headline_silhouette(self):
        result = SolverResult(self.features.sample_ids[:2], (0, 1), "completed")
        features = FeatureData(result.sample_ids, ("x",), np.array([[0.], [1.]]))
        self.assertEqual(evaluate_silhouette(features, result).reason, "all_singleton_partition")

    def test_degenerate_reference_policy_is_explicit(self):
        for labels, reason in ((("B",) * 4, "single_class_reference_not_scored"),
                              (("a", "b", "c", "d"), "all_singleton_reference_not_scored")):
            references = EvaluationLabels(self.features.sample_ids, labels)
            score = evaluate_ari(self.result, references)
            self.assertIsNone(score.value)
            self.assertEqual(score.reason, reason)
        self.assertEqual(evaluate_ari(self.result, None).reason, "reference_labels_not_supplied")

    def run_fixture(self, temporary, result=None, references=None, **options):
        result = self.result if result is None else result

        def pipeline(features, tracker):
            self.assertIsInstance(features, FeatureData)
            self.assertFalse(hasattr(features, "diagnosis"))
            tracker.record_usage("training", ResourceUsage())
            tracker.record_usage("final", ResourceUsage())
            return result

        return run_evaluated_experiment(pipeline, self.features, evaluation_space=self.space,
                                        evaluation_labels=self.references if references is None else references,
                                        dataset={"id": "synthetic"}, configuration={"solver": {"n_clusters": result.n_clusters}},
                                        project_root=ROOT, output_dir=temporary, kind="fixture", **options)

    def test_runner_persists_scores_geometry_sizes_and_separate_metric_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            record = self.run_fixture(temporary)
            self.assertEqual(load_run(Path(temporary) / record["run_id"] / "record.json"), record)
        self.assertEqual(record["metrics"]["ari"], {"value": 1., "reason": None})
        self.assertEqual(record["outputs"]["partition"]["cluster_sizes"], {"0": 2, "1": 2})
        self.assertEqual(record["outputs"]["evaluation"]["X"], self.space.features.X.tolist())
        self.assertEqual(record["configuration"]["evaluation"], self.space.to_dict())
        self.assertEqual(record["timing"]["boundary"], "preprocessing_to_partition_v1")
        self.assertIsNotNone(record["timing"]["metrics_seconds"])
        row = summary_rows([record])[0]
        self.assertTrue(row["quality_valid"])
        self.assertIsNotNone(row["metrics_seconds"])
        self.assertIn('"0": 2', row["cluster_sizes"])

    def test_malformed_references_only_disable_ari_in_runner(self):
        references = EvaluationLabels(("a", "b", "c", "d"), ("B", "B", "M", "M"))
        with tempfile.TemporaryDirectory() as temporary:
            record = self.run_fixture(temporary, references=references)
        self.assertTrue(record["validity"]["valid"])
        self.assertIsNotNone(record["metrics"]["silhouette"]["value"])
        self.assertIsNone(record["metrics"]["ari"]["value"])
        self.assertIn("missing_sample_ids", record["metrics"]["ari"]["reason"])

    def test_missing_or_bad_geometry_does_not_disable_external_ari(self):
        def pipeline(features, tracker):
            return self.result

        with tempfile.TemporaryDirectory() as temporary:
            for geometry in (None, FeatureData(("a", "b", "c", "d"), self.features.feature_names, self.features.X)):
                record = run_experiment(pipeline, self.features, metrics=primary_metric_callbacks(),
                                        evaluation_features=geometry, evaluation_labels=self.references,
                                        dataset={"id": "fixture"}, configuration={}, project_root=ROOT, output_dir=temporary)
                self.assertEqual(record["metrics"]["ari"]["value"], 1.)
                self.assertIsNone(record["metrics"]["silhouette"]["value"])

    def test_counts_include_invalid_failed_and_missing_metrics(self):
        invalid = SolverResult(self.features.sample_ids, (0, 0, 0, 0), "completed", reason="one_group")
        failed = SolverResult(self.features.sample_ids, None, "failed", reason="fixture_error")
        singleton = SolverResult(self.features.sample_ids, (0, 1, 2, 3), "completed", n_clusters=4)
        with tempfile.TemporaryDirectory() as temporary:
            records = [self.run_fixture(temporary, result=result) for result in (self.result, invalid, failed, singleton)]
        summary = summarize_evaluation_runs(records)
        self.assertEqual(summary["total_attempts"], 4)
        self.assertEqual(summary["valid_completed"], 1)
        self.assertEqual(summary["invalid_completed"], 2)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["invalid_frequency"], .5)
        self.assertEqual(summary["failure_frequency"], .25)
        self.assertEqual(summary["unusable_frequency"], .75)
        self.assertEqual(summary["metrics"]["ari"], {"available_runs": 1, "unavailable_runs": 3})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_evaluation_runs([records[0], records[0]])
        self.assertIsNone(summarize_evaluation_runs([])["invalid_frequency"])

    def test_kmeans_pca_and_unreduced_runs_share_scoring_geometry_and_do_not_use_references_for_fit(self):
        reversed_reference = EvaluationLabels(self.references.sample_ids, ("B", "M", "B", "M"))
        with tempfile.TemporaryDirectory() as temporary:
            records = [run_kmeans_experiment(self.features, dataset={"id": "fixture"}, config=KMeansConfig(),
                                             scaling="zscore", pca_components=dimension,
                                             evaluation_space=self.space, evaluation_labels=references,
                                             project_root=ROOT, output_dir=temporary, kind="fixture")
                       for dimension, references in ((None, self.references), (1, self.references), (None, reversed_reference))]
        self.assertEqual(records[0]["outputs"]["solver"], records[2]["outputs"]["solver"])
        self.assertEqual(records[0]["metrics"]["ari"]["value"], 1.)
        self.assertEqual(records[2]["metrics"]["ari"]["value"], -.5)
        for record in records:
            self.assertEqual(record["configuration"]["evaluation"], self.space.to_dict())
            self.assertEqual(record["outputs"]["evaluation"]["shape"], [4, 2])
        self.assertEqual(records[1]["outputs"]["representation"]["shape"], [4, 1])
        self.assertEqual(records[0]["metrics"]["silhouette"], records[1]["metrics"]["silhouette"])


if __name__ == "__main__":
    unittest.main()
