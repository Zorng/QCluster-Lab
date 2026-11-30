from functools import partial
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from quantum_clustering.data import FeatureData
from quantum_clustering.experiments import RunTracker
from quantum_clustering.fixtures import feature_fixture, label_fixture
from quantum_clustering.interfaces import ResourceUsage
from quantum_clustering.kmeans import KMeansConfig, fit_kmeans, run_kmeans_experiment, solve_kmeans
from quantum_clustering.run_records import load_run, validate_run_record

ROOT = Path(__file__).resolve().parents[1]


def same_partition(left, right):
    """Compare membership relationships, never arbitrary cluster numbers."""
    a, b = np.asarray(left), np.asarray(right)
    return np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


class KMeansTests(unittest.TestCase):
    def test_controlled_partition_and_independent_squared_distance_cost(self):
        data = feature_fixture()
        original = data.X.copy()
        result = fit_kmeans(data)
        solver = result.solver_result
        self.assertTrue(solver.valid, solver.reason)
        self.assertEqual(solver.sample_ids, data.sample_ids)
        self.assertTrue(same_partition(solver.labels, (7, 7, 3, 3)))
        self.assertFalse(same_partition(solver.labels, (7, 3, 7, 3)))
        centers = result.cluster_centers[np.argsort(result.cluster_centers[:, 0])]
        np.testing.assert_allclose(centers, [[0., .5], [4., 4.5]])
        self.assertAlmostEqual(solver.objective_value, 1.)
        independent = sum(float(np.dot(row - result.cluster_centers[label], row - result.cluster_centers[label]))
                          for row, label in zip(data.X, solver.labels))
        self.assertAlmostEqual(solver.objective_value, independent)
        self.assertEqual(result.cluster_sizes, (2, 2))
        self.assertGreaterEqual(result.total_seconds, result.fit_seconds)
        np.testing.assert_array_equal(data.X, original)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_explicit_seed_reproduces_fit_and_feature_solver_adapter(self):
        config = KMeansConfig(random_state=19, n_init=4)
        first = fit_kmeans(feature_fixture(), config=config)
        second = fit_kmeans(feature_fixture(), config=config)
        self.assertEqual(first.solver_result, second.solver_result)
        np.testing.assert_array_equal(first.cluster_centers, second.cluster_centers)
        self.assertEqual(first.to_dict()["configuration"]["n_init"], 4)
        solver = partial(solve_kmeans, config=config)
        self.assertEqual(solver(feature_fixture()), first.solver_result)

    def test_repeated_points_keep_sample_ids_and_actual_sizes(self):
        data = feature_fixture()
        repeated = FeatureData(data.sample_ids, data.feature_names, np.array([[0., 0.], [0., 0.], [5., 5.], [5., 5.]]))
        result = fit_kmeans(repeated)
        self.assertTrue(result.solver_result.valid)
        self.assertEqual(result.n_distinct_samples, 2)
        self.assertEqual(result.cluster_sizes, (2, 2))
        self.assertEqual(result.solver_result.sample_ids, data.sample_ids)
        self.assertEqual(result.solver_result.objective_value, 0.)

    def test_insufficient_distinct_samples_is_explained_without_fitting(self):
        data = feature_fixture()
        constant = FeatureData(data.sample_ids, data.feature_names, np.ones((4, 2)))
        with patch("quantum_clustering.kmeans.KMeans") as backend:
            result = fit_kmeans(constant)
        backend.assert_not_called()
        self.assertEqual(result.solver_result.status, "completed")
        self.assertFalse(result.solver_result.valid)
        self.assertEqual(result.solver_result.reason, "insufficient_distinct_samples")
        self.assertIsNone(result.solver_result.labels)
        self.assertIsNone(result.solver_result.objective_value)
        self.assertIsNone(result.cluster_sizes)
        self.assertIsNone(result.n_iter_best_init)
        self.assertEqual(result.fit_seconds, 0.)

    def test_invalid_configuration_and_group_counts_are_rejected(self):
        for options in ({"n_clusters": 1}, {"n_clusters": True}, {"n_clusters": 2.5},
                        {"n_init": 0}, {"max_iter": 0}, {"n_threads": 0},
                        {"tol": -1}, {"tol": float("nan")}, {"tol": True},
                        {"random_state": None}, {"random_state": -1}, {"random_state": 2**32},
                        {"init": "random"}, {"algorithm": "elkan"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                KMeansConfig(**options)
        with self.assertRaisesRegex(ValueError, "sample count"):
            fit_kmeans(feature_fixture(), config=KMeansConfig(n_clusters=5))

    def test_malformed_features_and_evaluation_labels_cannot_be_fitted(self):
        data = feature_fixture()
        for malformed in (FeatureData(data.sample_ids, data.feature_names, np.full((4, 2), np.nan)),
                          FeatureData(data.sample_ids, data.feature_names, np.ones((3, 2))),
                          FeatureData(("a", "a", "c", "d"), data.feature_names, data.X), label_fixture()):
            with self.subTest(data=type(malformed).__name__), self.assertRaises((ValueError, TypeError)):
                fit_kmeans(malformed)
        with self.assertRaises(TypeError):
            fit_kmeans(data, evaluation_labels=label_fixture())

    def test_early_stopping_cost_uses_returned_centers_and_labels(self):
        rng = np.random.default_rng(17)
        data = FeatureData(tuple(f"s{i}" for i in range(35)), ("x", "y"), rng.normal(size=(35, 2)))
        result = fit_kmeans(data, config=KMeansConfig(n_clusters=3, n_init=1, max_iter=1, tol=0.))
        self.assertTrue(result.solver_result.valid)
        labels = np.array(result.solver_result.labels)
        self.assertAlmostEqual(result.solver_result.objective_value,
                               float(np.sum((data.X - result.cluster_centers[labels]) ** 2)))
        self.assertEqual(result.n_iter_best_init, 1)
        self.assertEqual(result.termination_reason, "iteration_limit_reached_or_stopped_on_final_iteration")
        self.assertEqual(result.to_dict()["iteration_scope"], "selected_initialization_only")
        self.assertIsNone(result.to_dict()["internal_sse_evaluations"])

    def test_backend_exception_becomes_failed_solver_output(self):
        with patch("quantum_clustering.kmeans.KMeans") as backend:
            backend.return_value.fit.side_effect = RuntimeError("backend unavailable")
            result = fit_kmeans(feature_fixture())
        self.assertEqual(result.solver_result.status, "failed")
        self.assertFalse(result.solver_result.valid)
        self.assertIn("backend unavailable", result.solver_result.reason)
        self.assertIsNone(result.solver_result.objective_value)

    def test_missing_group_records_actual_sizes_and_warning(self):
        data = feature_fixture()
        centers = np.array([[2., 2.5], [2., 2.5]])
        cost = float(np.sum((data.X - centers[0]) ** 2))
        backend = SimpleNamespace(labels_=np.zeros(4, dtype=int), cluster_centers_=centers, inertia_=cost, n_iter_=1)

        def fit(_):
            warnings.warn("one cluster returned", ConvergenceWarning)
            return backend

        backend.fit = fit
        with patch("quantum_clustering.kmeans.KMeans", return_value=backend):
            result = fit_kmeans(data)
        self.assertFalse(result.solver_result.valid)
        self.assertEqual(result.cluster_sizes, (4, 0))
        self.assertEqual(result.solver_result.reason, "fewer_clusters_than_requested")
        self.assertIn("ConvergenceWarning", result.warning_messages[0])
        self.assertEqual(result.to_dict()["n_observed_clusters"], 1)

    def test_inconsistent_or_nonfinite_backend_outputs_fail(self):
        for centers, inertia in ((np.zeros((2, 2)), 0.), (np.full((2, 2), np.nan), 1.)):
            backend = SimpleNamespace(labels_=np.array([0, 0, 1, 1]), cluster_centers_=centers,
                                      inertia_=inertia, n_iter_=1, fit=lambda _: None)
            with patch("quantum_clustering.kmeans.KMeans", return_value=backend):
                result = fit_kmeans(feature_fixture())
            self.assertEqual(result.solver_result.status, "failed")
            self.assertIsNone(result.cluster_centers)

    def test_scaled_pca_run_saves_solver_metadata_and_honest_resource_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            record = run_kmeans_experiment(feature_fixture(), dataset={"id": "controlled-four-point"},
                                           scaling="zscore", pca_components=1, kind="fixture",
                                           project_root=ROOT, output_dir=temporary)
            self.assertEqual(load_run(Path(temporary) / record["run_id"] / "record.json"), record)
            self.assertTrue(record["validity"]["valid"], record["failure_reason"])
            self.assertTrue(same_partition(record["outputs"]["solver"]["labels"], (0, 0, 1, 1)))
            self.assertEqual(record["outputs"]["representation"]["feature_names"], ["PC1"])
            self.assertIsNotNone(record["outputs"]["representation"]["fit"]["scaler"])
            self.assertIsNotNone(record["outputs"]["representation"]["fit"]["pca"])
            self.assertEqual(record["configuration"]["representation"]["fit_population"], "selected_unlabeled_rows")
            self.assertEqual(record["outputs"]["kmeans"]["configuration"], KMeansConfig().to_dict())
            self.assertEqual(record["seeds"]["kmeans_initialization"], 42)
            self.assertIsNotNone(record["versions"]["scikit-learn"])
            self.assertIsNone(record["resources"]["total"]["objective_evaluations"])
            self.assertEqual(record["resources"]["total"]["shots"], 0)
            self.assertEqual(record["resources"]["total"]["circuit_executions"], 0)
            self.assertIn("SSE", record["resources"]["unavailable"]["training"])
            self.assertGreaterEqual(record["timing"]["components_seconds"]["clustering"],
                                    record["outputs"]["kmeans"]["fit_seconds"])

    def test_invalid_and_failed_runs_are_saved_without_becoming_zero_cost_successes(self):
        data = feature_fixture()
        constant = FeatureData(data.sample_ids, data.feature_names, np.ones((4, 2)))
        with tempfile.TemporaryDirectory() as temporary:
            invalid = run_kmeans_experiment(constant, dataset={"id": "constant"}, project_root=ROOT, output_dir=temporary)
            with patch("quantum_clustering.kmeans.KMeans") as backend:
                backend.return_value.fit.side_effect = RuntimeError("failure")
                failed = run_kmeans_experiment(data, dataset={"id": "fixture"}, project_root=ROOT, output_dir=temporary)
            for record in (invalid, failed):
                validate_run_record(record)
                self.assertFalse(record["validity"]["valid"])
                self.assertIsNone(record["outputs"]["solver"]["objective_value"])
                self.assertTrue((Path(temporary) / record["run_id"] / "record.json").exists())
                self.assertEqual(record["configuration"]["representation"]["fit_population"], "no_new_fit")
            self.assertEqual(invalid["status"], "completed")
            self.assertEqual(invalid["resources"]["total"]["objective_evaluations"], 0)
            self.assertEqual(failed["status"], "failed")
            self.assertIsNone(failed["resources"]["total"]["objective_evaluations"])

    def test_partial_usage_preserves_known_zeros_and_unknown_totals(self):
        tracker = RunTracker(feature_fixture().sample_ids)
        counters = {"objective_evaluations": None, "circuit_executions": 0, "shots": 0, "gradient_evaluations": 0}
        with self.assertRaisesRegex(ValueError, "reason"):
            tracker.record_partial_usage("training", counters)
        tracker.record_partial_usage("training", counters, reason="backend hides evaluations")
        tracker.record_usage("training", ResourceUsage(objective_evaluations=3))
        tracker.record_usage("final", ResourceUsage())
        resources = tracker.resource_record()
        self.assertIsNone(resources["total"]["objective_evaluations"])
        self.assertEqual(resources["total"]["shots"], 0)
        self.assertEqual(resources["unavailable"]["training"], "backend hides evaluations")


if __name__ == "__main__":
    unittest.main()
