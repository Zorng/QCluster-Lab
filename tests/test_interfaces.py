import json
import unittest

import numpy as np

from quantum_clustering.data import EvaluationLabels, FeatureData
from quantum_clustering.fixtures import (
    FIXTURE_IDS, feature_fixture, graph_fixture, label_fixture, objective_fixture,
    optimizer_fixture, run_record_fixture, solver_fixture,
)
from quantum_clustering.interfaces import (
    ObjectiveEvaluation, ObjectiveFailure, ObjectiveSpec, OptimizationBudget,
    OptimizerResult, ResourceUsage, RunRecord, SolverResult, WeightedGraph,
    validate_graph_output, validate_representation, validate_solver_output,
)
from quantum_clustering.pca import fit_pca
from quantum_clustering.preprocessing import fit_scaler


class InterfaceTests(unittest.TestCase):
    def test_label_free_handoff_and_independent_fixture_arrays(self):
        features = feature_fixture()
        original = features.X.copy()
        representation = validate_representation(features, expected_ids=FIXTURE_IDS)
        graph = validate_graph_output(graph_fixture(representation), representation.sample_ids)
        spec, callback = objective_fixture()
        result = optimizer_fixture(callback, np.array([1., -1.]), spec=spec,
                                   budget=OptimizationBudget(1, 0))
        partition = validate_solver_output(solver_fixture(graph), graph.sample_ids)
        self.assertTrue(partition.valid)
        self.assertEqual(label_fixture().for_ids(partition.sample_ids).sample_ids, partition.sample_ids)
        self.assertEqual(result.loss, 2.)
        self.assertEqual(result.resources, ResourceUsage(objective_evaluations=1))
        self.assertEqual(result.termination_reason, "fixture_no_search")
        self.assertFalse(hasattr(representation, "diagnosis"))
        representation.X[0, 0] = 99
        np.testing.assert_array_equal(features.X, original)
        np.testing.assert_array_equal(feature_fixture().X, original)
        self.assertFalse(graph.weights.flags.writeable)

    def test_existing_scaler_and_pca_preserve_the_representation_contract(self):
        features = feature_fixture()
        scaled = fit_scaler(features).transform(features)
        scores = fit_pca(scaled, 1).transform(scaled)
        for data in (scaled, scores):
            checked = validate_representation(data, expected_ids=features.sample_ids)
            self.assertEqual(checked.X.shape[0], 4)
            self.assertEqual(graph_fixture(checked).sample_ids, features.sample_ids)
        self.assertEqual(scores.feature_names, ("PC1",))

    def test_reject_representation_or_graph_row_misalignment_and_labels(self):
        features = feature_fixture()
        swapped = FeatureData(tuple(reversed(features.sample_ids)), features.feature_names, features.X[::-1])
        with self.assertRaises(ValueError):
            validate_representation(swapped, expected_ids=features.sample_ids)
        with self.assertRaises(ValueError):
            validate_representation(EvaluationLabels(FIXTURE_IDS, ("B", "B", "M", "M")))
        graph = graph_fixture(features)
        reordered = WeightedGraph(tuple(reversed(FIXTURE_IDS)), graph.weights[::-1, ::-1])
        with self.assertRaises(ValueError):
            validate_graph_output(reordered, features.sample_ids)

    def test_graph_conventions_and_invalid_weights(self):
        good = graph_fixture(feature_fixture())
        self.assertEqual(float(np.triu(good.weights, k=1).sum()), 2.)
        self.assertEqual(float(good.weights.sum()), 4.)  # Each undirected edge is stored twice.
        zero = WeightedGraph(FIXTURE_IDS, np.zeros((4, 4)))
        self.assertEqual(zero.weights.sum(), 0.)  # Isolates are allowed, not silently repaired.
        bad = [np.ones((4, 4)), np.zeros((3, 3)), good.weights.astype(str)]
        for value in (-1., np.nan, np.inf):
            w = good.weights.copy(); w[0, 1] = w[1, 0] = value; bad.append(w)
        w = good.weights.copy(); w[0, 1] = .5; bad.append(w)
        for weights in bad:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                WeightedGraph(FIXTURE_IDS, weights)
        with self.assertRaises(ValueError):
            WeightedGraph(("same",) * 4, good.weights)
        with self.assertRaises(ValueError):
            WeightedGraph(FIXTURE_IDS, good.weights, {"bandwidth": np.nan})

    def test_cost_direction_and_parameter_order(self):
        maximum = ObjectiveSpec("reward", ("gamma", "beta"), "maximize")
        self.assertEqual(maximum.to_loss(8.), -8.)
        self.assertLess(maximum.to_loss(8.), maximum.to_loss(5.))
        minimum = ObjectiveSpec("cost", ("gamma", "beta"))
        self.assertEqual(minimum.to_loss(8.), 8.)
        for parameters in ([1.], [[1., 2.]], [np.nan, 2.], ["1", "2"]):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                maximum.validate_parameters(parameters)
        with self.assertRaises(ValueError):
            ObjectiveSpec("bad_order", ("gamma", "gamma"))
        with self.assertRaises(ValueError):
            ObjectiveEvaluation(np.nan, 1., ResourceUsage())

    def test_accounting_includes_gradient_work_and_complete_units(self):
        used = ResourceUsage(1, 1, 16)
        gradient = ResourceUsage(4, 4, 64, 1)
        total = used + gradient
        self.assertEqual(total, ResourceUsage(5, 5, 80, 1))
        self.assertFalse(OptimizationBudget(4, 80).allows(total))
        self.assertFalse(OptimizationBudget(5, 79).allows(total))
        self.assertTrue(OptimizationBudget(5, 80).allows(total))
        error = ObjectiveFailure("sampled evaluation failed", ResourceUsage(1, 1, 16))
        self.assertEqual((used + error.resources).shots, 32)
        for value in (True, -1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ResourceUsage(shots=value)

    def test_budget_exhaustion_does_not_call_objective_or_invent_final_loss(self):
        spec, _ = objective_fixture()

        def forbidden(parameters):
            self.fail("budget-exhausted optimizer must not request an evaluation")

        result = optimizer_fixture(forbidden, np.array([1., -1.]), spec=spec,
                                   budget=OptimizationBudget(0, 0))
        self.assertIsNone(result.loss)
        self.assertEqual(result.resources, ResourceUsage())
        self.assertEqual(result.termination_reason, "budget_exhausted_before_fixture_evaluation")

    def test_optimizer_failure_and_result_validation(self):
        failed = OptimizerResult(("theta",), None, None, "failed", "device_error", ResourceUsage(2, 2, 32))
        self.assertIsNone(failed.to_dict()["parameters"])
        self.assertEqual(failed.to_dict()["resources"]["shots"], 32)
        with self.assertRaises(ValueError):
            OptimizerResult(("theta",), None, None, "completed", "done", ResourceUsage())
        with self.assertRaises(ValueError):
            OptimizerResult(("theta",), np.array([np.nan]), None, "failed", "error", ResourceUsage())

    def test_task_validity_is_separate_from_metric_validity_and_label_names(self):
        graph = graph_fixture(feature_fixture())
        renamed = SolverResult(FIXTURE_IDS, (8, 8, 3, 3), "completed")
        self.assertTrue(validate_solver_output(renamed, graph.sample_ids).valid)
        invalid = solver_fixture(graph, outcome="invalid")
        self.assertFalse(invalid.valid)
        self.assertEqual(invalid.labels, (0, 0, 0, 0))
        failed = solver_fixture(graph, outcome="failed")
        self.assertFalse(failed.valid)
        self.assertIsNone(failed.labels)
        # Two nonempty groups are task-valid, even when Silhouette cannot be calculated.
        self.assertTrue(SolverResult(("a", "b"), (0, 1), "completed").valid)
        with self.assertRaises(ValueError):
            SolverResult(FIXTURE_IDS, (0, 0, 0, 0), "completed")
        with self.assertRaises(ValueError):
            SolverResult(FIXTURE_IDS, (0, 1), "completed")
        with self.assertRaises(ValueError):
            SolverResult(FIXTURE_IDS, None, "failed", reason=123)
        with self.assertRaises(ValueError):
            validate_solver_output(renamed, tuple(reversed(FIXTURE_IDS)))

    def test_versioned_records_round_trip_and_retain_every_outcome(self):
        records = [run_record_fixture(outcome) for outcome in ("valid", "invalid", "failed")]
        restored = json.loads(json.dumps(records, allow_nan=False))
        self.assertEqual(restored, records)
        for record in records:
            self.assertEqual(set(record), RunRecord.__required_keys__)
            self.assertEqual(record["schema_version"], 1)
            self.assertEqual(record["kind"], "fixture")
            self.assertIsNone(record["code"]["commit"])
            self.assertIsNone(record["timing"]["end_to_end_seconds"])
            self.assertFalse(record["reuse"]["reused"])
            self.assertEqual(record["resources"]["total"]["objective_evaluations"], 1)
        self.assertEqual([r["status"] for r in records], ["completed", "completed", "failed"])
        self.assertEqual([r["validity"]["valid"] for r in records], [True, False, False])
        self.assertEqual(records[2]["failure_reason"], "fixture_solver_failure")


if __name__ == "__main__":
    unittest.main()
