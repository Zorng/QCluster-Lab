from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.linalg import expm

from quantum_clustering.experiments import run_experiment
from quantum_clustering.fixtures import feature_fixture
from quantum_clustering.interfaces import (
    ObjectiveEvaluation, ObjectiveFailure, ObjectiveSpec, OptimizationBudget, ResourceUsage, SolverResult,
)
from quantum_clustering.optimizer_fixtures import SharedAngleQAOAFixture, quadratic_problem
from quantum_clustering.optimizers import (
    GradientPlan, OptimizationProblem, OptimizerAdapter, OptimizerConfig,
    pauli_rotation_gradient, run_optimizer, run_optimizer_restarts,
)
from quantum_clustering.run_records import load_run

ROOT = Path(__file__).resolve().parents[1]


class OptimizerTests(unittest.TestCase):
    def test_all_methods_reduce_known_quadratic_and_return_matching_cost(self):
        initial = np.array([1.5, -1.])
        for method in ("cobyla", "spsa", "adam"):
            with self.subTest(method=method):
                run = run_optimizer(quadratic_problem(), initial, config=OptimizerConfig(method),
                                    budget=OptimizationBudget(200, 0))
                self.assertEqual(run.result.status, "completed", run.result.termination_reason)
                self.assertLess(run.result.loss, float(initial @ initial))
                self.assertAlmostEqual(run.result.loss, float(run.result.parameters @ run.result.parameters))
                self.assertTrue(run.accounting_complete)
                self.assertLessEqual(run.result.resources.objective_evaluations, 200)
                self.assertEqual(run.result.resources.shots, 0)
                self.assertIsNotNone(run.metadata["versions"]["scipy"])
                json.dumps(run.to_dict(), allow_nan=False)
        np.testing.assert_array_equal(initial, [1.5, -1.])

    def test_one_step_pennylane_adam_and_complete_accounting(self):
        initial = np.array([1., -2.])
        # A visible epsilon distinguishes PennyLane's update from the previous NumPy formula.
        epsilon = .01
        run = run_optimizer(quadratic_problem(), initial,
                            config=OptimizerConfig("adam", {"max_updates": 1, "epsilon": epsilon}),
                            budget=OptimizationBudget(6, 0))
        gradient = 2 * initial
        expected = initial - .05 * gradient / (np.abs(gradient) + epsilon / np.sqrt(1 - .999))
        np.testing.assert_allclose(run.result.parameters, expected, rtol=0, atol=1e-10)
        self.assertIsNotNone(run.metadata["versions"]["pennylane"])
        self.assertEqual(run.result.resources, ResourceUsage(6, 0, 0, 1))
        self.assertEqual(run.metadata["usage_by_purpose"]["monitoring"]["objective_evaluations"], 2)
        self.assertEqual(run.metadata["usage_by_purpose"]["gradient"]["objective_evaluations"], 4)
        self.assertEqual(run.metadata["usage_by_purpose"]["calibration"], asdict(ResourceUsage()))

    def test_spsa_pairs_and_monitoring_are_counted_and_seed_controls_updates(self):
        config = OptimizerConfig("spsa", {"max_updates": 3, "pairs": 2}, seed=17)
        runs = [run_optimizer(quadratic_problem(), np.array([1., 2.]), config=config,
                              budget=OptimizationBudget(50, 0)) for _ in range(2)]
        self.assertEqual(runs[0].result.resources, ResourceUsage(16, 0, 0, 3))
        np.testing.assert_array_equal(runs[0].result.parameters, runs[1].result.parameters)
        self.assertEqual(runs[0].trace, runs[1].trace)

    def test_adapter_uses_shared_contract_and_resets_adam_state(self):
        problem = quadratic_problem()
        adapter = OptimizerAdapter(OptimizerConfig("adam", {"max_updates": 2}), problem.evaluation_bound,
                                   problem.gradient_factory)
        initial = np.array([1., -2.])
        first = adapter(problem.objective, initial, spec=problem.spec, budget=OptimizationBudget(20, 0))
        second = adapter(problem.objective, initial, spec=problem.spec, budget=OptimizationBudget(20, 0))
        np.testing.assert_array_equal(first.parameters, second.parameters)
        self.assertEqual(first.resources, second.resources)

    def test_maximization_sign_is_respected(self):
        spec = ObjectiveSpec("negative_square", ("x",), "maximize")
        usage = ResourceUsage(1)

        def objective(theta):
            raw = -float(theta @ theta)
            return ObjectiveEvaluation(raw, spec.to_loss(raw), usage)

        problem = OptimizationProblem(objective, spec, usage)
        run = run_optimizer(problem, np.array([2.]), config=OptimizerConfig("cobyla"), budget=OptimizationBudget(80, 0))
        self.assertLess(run.result.loss, 1e-8)

    def test_cobyla_local_function_cap_cannot_be_increased_by_backend(self):
        run = run_optimizer(quadratic_problem(), np.array([1., 2.]),
                            config=OptimizerConfig("cobyla", {"max_evaluations": 1}),
                            budget=OptimizationBudget(100, 0))
        self.assertEqual(run.result.resources.objective_evaluations, 1)
        self.assertEqual(run.result.loss, 5.)

    def test_zero_budget_makes_no_callback_and_no_fabricated_cost(self):
        def forbidden(theta):
            self.fail("zero-budget run must not evaluate")

        spec = ObjectiveSpec("forbidden", ("x",))
        problem = OptimizationProblem(forbidden, spec, ResourceUsage(1))
        for method in ("cobyla", "spsa"):
            run = run_optimizer(problem, np.array([1.]), config=OptimizerConfig(method), budget=OptimizationBudget(0, 0))
            self.assertEqual(run.result.resources, ResourceUsage())
            self.assertIsNone(run.result.loss)
            self.assertIn("budget_exhausted", run.result.termination_reason)

    def test_budget_reserves_full_gradient_or_pair_plus_monitor_before_execution(self):
        for method, budget in (("adam", 5), ("spsa", 3)):
            run = run_optimizer(quadratic_problem(), np.array([1., 2.]), config=OptimizerConfig(method),
                                budget=OptimizationBudget(budget, 0))
            self.assertEqual(run.result.resources, ResourceUsage(1))
            self.assertEqual(run.metadata["completed_updates"], 0)
            self.assertEqual(run.result.loss, 5.)

    def test_shot_limits_use_actual_callback_work_instead_of_iterations(self):
        fixture = SharedAngleQAOAFixture(shots=32)
        problem = fixture.problem()
        for method in ("cobyla", "spsa", "adam"):
            run = run_optimizer(problem, np.array([.3, .2]), config=OptimizerConfig(method),
                                budget=OptimizationBudget(100, 32))
            self.assertEqual(run.result.resources.objective_evaluations, 1)
            self.assertEqual(run.result.resources.circuit_executions, 1)
            self.assertEqual(run.result.resources.shots, 32)

    def test_toy_qaoa_matches_independent_dense_hamiltonian_evolution(self):
        fixture = SharedAngleQAOAFixture()
        x = np.array([[0., 1.], [1., 0.]])
        identity = np.eye(2)
        mixer = np.kron(np.kron(x, identity), identity) + np.kron(np.kron(identity, x), identity) + np.kron(np.kron(identity, identity), x)
        for gamma, beta in ((.3, .2), (-.7, .5), (1.1, -.9)):
            state = expm(-1j * beta * mixer) @ expm(-1j * gamma * np.diag(fixture.costs)) @ (np.ones(8) / np.sqrt(8))
            np.testing.assert_allclose(fixture.probabilities(fixture.parameter_map @ [gamma, beta]), np.abs(state)**2, atol=1e-12)
        self.assertAlmostEqual(fixture.exact_raw(np.array([0., .9])), 1.)

    def test_shared_parameter_shift_gradient_matches_independent_numerical_derivative(self):
        fixture = SharedAngleQAOAFixture()
        problem = fixture.problem()
        for theta in (np.array([.3, .2]), np.array([-.7, .5]), np.array([1.1, -.9])):
            plan = problem.gradient_factory(theta, problem.spec)
            actual = plan.weights @ np.array([request.objective(request.parameters).loss for request in plan.requests])
            h = 1e-6
            reference = np.array([-(fixture.exact_raw(theta + np.eye(2)[i] * h) - fixture.exact_raw(theta - np.eye(2)[i] * h)) / (2 * h)
                                  for i in range(2)])
            np.testing.assert_allclose(actual, reference, atol=1e-8)
            self.assertEqual(len(plan.requests), 10)
            self.assertEqual(plan.bound, ResourceUsage(10, 10))

    def test_sampled_adam_charges_all_shifted_circuits_and_monitoring(self):
        fixture = SharedAngleQAOAFixture(shots=64, seed=9)
        run = run_optimizer(fixture.problem(), np.array([.3, .2]), config=OptimizerConfig("adam", {"max_updates": 1}),
                            budget=OptimizationBudget(12, 12 * 64))
        self.assertEqual(run.result.resources, ResourceUsage(12, 12, 768, 1))
        self.assertEqual(run.metadata["gradient_plans"][0]["requests"], 10)
        returned_monitor = [entry for entry in run.trace if entry["purpose"] == "monitoring"][-1]
        self.assertEqual(run.result.loss, returned_monitor["loss"])
        np.testing.assert_array_equal(run.result.parameters, returned_monitor["parameters"])

    def test_finite_shot_fixture_is_reproducible_with_fresh_provider(self):
        runs = [run_optimizer(SharedAngleQAOAFixture(shots=64, seed=77).problem(), np.array([.3, .2]),
                              config=OptimizerConfig("spsa", {"max_updates": 2}, seed=8),
                              budget=OptimizationBudget(20, 1280)) for _ in range(2)]
        self.assertEqual(runs[0].trace, runs[1].trace)
        np.testing.assert_array_equal(runs[0].result.parameters, runs[1].result.parameters)

    def test_trace_and_purpose_totals_match_every_charged_resource(self):
        run = run_optimizer(SharedAngleQAOAFixture(shots=16).problem(), np.array([.3, .2]),
                            config=OptimizerConfig("adam", {"max_updates": 2}), budget=OptimizationBudget(30, 480))
        for field, value in asdict(run.result.resources).items():
            self.assertEqual(sum(entry["resources"][field] for entry in run.trace), value)
            self.assertEqual(sum(usage[field] for usage in run.metadata["usage_by_purpose"].values()), value)
        times = run.to_dict()["trace_elapsed_seconds"]
        self.assertEqual(len(times), len(run.trace))
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(times[0], 0)
        self.assertLessEqual(times[-1], run.metadata["elapsed_seconds"])

    def test_partial_failed_gradient_retains_consumed_work_without_completed_gradient(self):
        fixture = SharedAngleQAOAFixture(shots=16)
        original = fixture.expanded_objective
        calls = [0]

        def failing(angles):
            calls[0] += 1
            if calls[0] == 2:
                raise ObjectiveFailure("sample request failed", ResourceUsage(1, 1, 8))
            return original(angles)

        problem = fixture.problem()
        problem = OptimizationProblem(problem.objective, problem.spec, problem.evaluation_bound,
                                       pauli_rotation_gradient(failing, fixture.expanded_spec, fixture.usage,
                                                                parameter_map=fixture.parameter_map,
                                                                gate_types=("RZZ", "RZZ", "RX", "RX", "RX")))
        run = run_optimizer(problem, np.array([.3, .2]), config=OptimizerConfig("adam"), budget=OptimizationBudget(40, 640))
        self.assertEqual(run.result.status, "failed")
        self.assertTrue(run.accounting_complete)
        self.assertEqual(run.result.resources, ResourceUsage(3, 3, 40, 0))
        self.assertIn("sample request failed", run.result.termination_reason)

    def test_unreported_failure_is_not_claimed_to_have_zero_consumption(self):
        def failing(theta):
            raise RuntimeError("no usage supplied")

        spec = ObjectiveSpec("failure", ("x",))
        problem = OptimizationProblem(failing, spec, ResourceUsage(1))
        run = run_optimizer(problem, np.array([1.]), config=OptimizerConfig("spsa"), budget=OptimizationBudget(20, 0))
        self.assertFalse(run.accounting_complete)
        self.assertEqual(run.to_dict()["resources_interpretation"], "known_lower_bound")
        adapter = OptimizerAdapter(OptimizerConfig("spsa"), ResourceUsage(1))
        with self.assertRaisesRegex(RuntimeError, "accounting incomplete"):
            adapter(failing, np.array([1.]), spec=spec, budget=OptimizationBudget(20, 0))

    def test_provider_bound_violation_preserves_actual_consumption(self):
        spec = ObjectiveSpec("bad_provider", ("x",))

        def objective(theta):
            return ObjectiveEvaluation(1., 1., ResourceUsage(1, 2, 20))

        problem = OptimizationProblem(objective, spec, ResourceUsage(1, 1, 10))
        run = run_optimizer(problem, np.array([1.]), config=OptimizerConfig("spsa"), budget=OptimizationBudget(10, 10))
        self.assertEqual(run.result.status, "failed")
        self.assertEqual(run.result.resources.shots, 20)
        self.assertIn("declared_resource_bound_exceeded", run.result.termination_reason)

    def test_invalid_configurations_callbacks_and_unsupported_gradients_are_explicit(self):
        for method, settings in (("unknown", {}), ("adam", {"beta1": 1}), ("adam", {"epsilon": 0}),
                                 ("spsa", {"pairs": 0}), ("spsa", {"c": -1}), ("cobyla", {"tol": np.nan}),
                                 ("cobyla", {"unsupported": 1})):
            with self.assertRaises(ValueError):
                OptimizerConfig(method, settings)
        problem = quadratic_problem()
        without_gradient = OptimizationProblem(problem.objective, problem.spec, problem.evaluation_bound)
        with self.assertRaisesRegex(ValueError, "explicit gradient"):
            run_optimizer(without_gradient, np.ones(2), config=OptimizerConfig("adam"), budget=OptimizationBudget(20, 0))
        with self.assertRaisesRegex(ValueError, "supported Pauli"):
            pauli_rotation_gradient(problem.objective, problem.spec, problem.evaluation_bound,
                                    parameter_map=np.eye(2), gate_types=("unsupported", "RX"))
        spec = ObjectiveSpec("bad_sign", ("x",))
        bad = OptimizationProblem(lambda theta: ObjectiveEvaluation(1., -1., ResourceUsage(1)), spec, ResourceUsage(1))
        run = run_optimizer(bad, np.ones(1), config=OptimizerConfig("spsa"), budget=OptimizationBudget(10, 0))
        self.assertEqual(run.result.status, "failed")
        self.assertIn("direction_mismatch", run.result.termination_reason)

    def test_restarts_share_budget_and_use_fresh_seeded_providers(self):
        seeds = []

        def factory(seed):
            seeds.append(seed)
            return quadratic_problem(seed=seed, noise_std=.01)

        report = run_optimizer_restarts(factory, [np.array([1., -1.])] * 3,
                                        config=OptimizerConfig("spsa", {"max_updates": 1}), budget=OptimizationBudget(6, 0))
        self.assertEqual(report["attempted_restarts"], 3)
        self.assertEqual(report["resources"]["objective_evaluations"], 6)
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual([run["restart_index"] for run in report["runs"]], [0, 1, 2])
        for run in report["runs"]:
            self.assertNotEqual(run["configuration"]["seed"], run["provider_seed"])
        second = run_optimizer_restarts(lambda seed: quadratic_problem(seed=seed, noise_std=.01),
                                        [np.array([1., -1.])] * 3, config=OptimizerConfig("spsa", {"max_updates": 1}),
                                        budget=OptimizationBudget(6, 0))
        self.assertEqual([run["trace"] for run in report["runs"]], [run["trace"] for run in second["runs"]])

    def test_runner_accepts_optimizer_result_and_charges_once(self):
        problem = quadratic_problem()
        config = OptimizerConfig("adam", {"max_updates": 1})

        def pipeline(features, tracker):
            with tracker.stage("optimization"):
                run = run_optimizer(problem, np.array([1., -1.]), config=config, budget=OptimizationBudget(6, 0))
                tracker.outputs["optimizer_run"] = run.to_dict()
                tracker.record_optimizer(run.result)
            tracker.record_usage("final", ResourceUsage())
            return SolverResult(features.sample_ids, (0, 0, 1, 1), "completed")

        with tempfile.TemporaryDirectory() as temporary:
            record = run_experiment(pipeline, feature_fixture(), dataset={"id": "synthetic"},
                                    configuration={"optimizer": config.to_dict()}, project_root=ROOT,
                                    output_dir=temporary, kind="fixture")
            self.assertEqual(load_run(Path(temporary) / record["run_id"] / "record.json"), record)
        self.assertEqual(record["resources"]["total"], asdict(ResourceUsage(6, 0, 0, 1)))
        self.assertEqual(record["outputs"]["optimizer_run"]["configuration"], config.to_dict())


if __name__ == "__main__":
    unittest.main()
