import json
import tempfile
import unittest
from functools import reduce
from pathlib import Path
from unittest import mock

import numpy as np
import pennylane as qml
from scipy.linalg import expm

from quantum_clustering.data import EvaluationLabels, FeatureData
from quantum_clustering.evaluation import prepare_evaluation_space
from quantum_clustering.graphs import GraphConfig
from quantum_clustering.interfaces import OptimizationBudget, OptimizerResult, ResourceUsage, WeightedGraph
from quantum_clustering.objective import (
    IsingHamiltonian, enumerate_assignments, exact_solve, original_cost, to_ising,
)
from quantum_clustering.optimizers import OptimizerConfig, OptimizerRun, run_optimizer
from quantum_clustering.qaoa import (
    QAOAConfig, QAOAObjective, QAOASolver, build_circuit, canonical_partition, circuit_probabilities,
    decode_counts, indices_to_counts, parameter_names, run_qaoa, run_qaoa_experiment, sample_and_decode,
)
from quantum_clustering.run_records import load_run, validate_run_record

ROOT = Path(__file__).resolve().parents[1]

I2, X, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1.0, -1.0])


def graph(weights):
    w = np.array(weights, dtype=float)
    return WeightedGraph(tuple(f"s{i}" for i in range(len(w))), w, {"method": "test_fixture"})


def random_graph(n, seed):
    rng = np.random.default_rng(seed)
    w = np.triu(rng.uniform(0.05, 2.0, (n, n)) * (rng.random((n, n)) > 0.3), k=1)
    return graph(w + w.T)


# Two tight pairs {0,1} and {2,3}, weakly linked: optimum 0011 / 1100.
TWO_PAIRS = graph([[0, 1, .1, .1], [1, 0, .1, .1], [.1, .1, 0, 1], [.1, .1, 1, 0]])


def on(op, wire, n):
    """Operator on ``wire`` with vertex 0 as the leftmost Kronecker factor (display order)."""
    return reduce(np.kron, [op if k == wire else I2 for k in range(n)])


def reference_probabilities(h: IsingHamiltonian, theta):
    """Direct matrix calculation: prod_l expm(-i b_l sum X) expm(-i g_l H_C) |+>^n."""
    n = h.n
    hc = h.constant * np.eye(2 ** n) + sum(h.h[i] * on(Z, i, n) for i in range(n))
    for i in range(n):
        for j in range(i + 1, n):
            hc = hc + h.J[i, j] * on(Z, i, n) @ on(Z, j, n)
    hb = sum(on(X, i, n) for i in range(n))
    state = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)
    for gamma, beta in np.reshape(theta, (-1, 2)):
        state = expm(-1j * beta * hb) @ (expm(-1j * gamma * hc) @ state)
    return np.abs(state) ** 2


ASYMMETRIC = IsingHamiltonian(0.7, np.array([0.9, -0.4, 0.0]),
                              np.array([[0, 0.5, -1.2], [0, 0, 0.3], [0, 0, 0]]))


class CircuitConventionTests(unittest.TestCase):
    def test_matches_direct_matrix_calculation(self):
        """Phases, signs, layer order and bit order against expm of the full matrices."""
        for h in (ASYMMETRIC, to_ising(random_graph(4, 3), 0.8)):
            for p in (1, 2, 3):
                theta = np.random.default_rng(p).uniform(-1.5, 1.5, 2 * p)
                circuit = build_circuit(h, p)
                np.testing.assert_allclose(circuit_probabilities(circuit, theta),
                                           reference_probabilities(h, theta), atol=1e-10)

    def test_cost_sign_convention(self):
        """exp(-i gamma H) and exp(+i gamma H) give different distributions; we use the minus sign."""
        theta = np.array([0.6, 0.4])
        circuit = build_circuit(ASYMMETRIC, 1)
        ours = circuit_probabilities(circuit, theta)
        flipped = reference_probabilities(ASYMMETRIC, np.array([-0.6, 0.4]))
        self.assertGreater(np.abs(ours - flipped).max(), 1e-3)
        np.testing.assert_allclose(ours, reference_probabilities(ASYMMETRIC, theta), atol=1e-10)

    def test_bit_order_vertex_zero_is_leftmost(self):
        # Only vertex 0 has a field, so only the leftmost displayed bit may be biased.
        h = IsingHamiltonian(0.0, np.array([1.0, 0.0, 0.0]), np.zeros((3, 3)))
        probs = build_circuit(h, 1)
        probs = circuit_probabilities(probs, np.array([np.pi / 4, np.pi / 8]))
        rows = enumerate_assignments(3)
        marginals = rows.T @ probs                       # P(x_i = 1) per displayed position
        single = qml.matrix(qml.RX(np.pi / 4, wires=0)) @ qml.matrix(qml.RZ(np.pi / 2, wires=0))
        expected = abs((single @ np.array([1, 1]) / np.sqrt(2))[1]) ** 2
        self.assertAlmostEqual(marginals[0], expected, places=10)
        self.assertNotAlmostEqual(marginals[0], 0.5, places=3)
        np.testing.assert_allclose(marginals[1:], 0.5, atol=1e-10)

    def test_objective_distribution_matches_reference(self):
        """The callback's own circuit path, on a graph with no mirror symmetry."""
        g = random_graph(4, 3)
        for p in (1, 2):
            theta = np.random.default_rng(10 + p).uniform(-1.2, 1.2, 2 * p)
            obj = QAOAObjective(g, 0.8, p=p)
            np.testing.assert_allclose(obj.probabilities(theta),
                                       reference_probabilities(to_ising(g, 0.8), theta), atol=1e-10)

    def test_expectation_equals_direct_cost_average(self):
        g = random_graph(5, 7)
        obj = QAOAObjective(g, 0.6, p=2)
        theta = np.array([0.3, 0.7, -0.2, 0.4])
        direct = original_cost(g, enumerate_assignments(5), 0.6)      # no Ising algebra
        self.assertAlmostEqual(obj.exact_expectation(theta), float(obj.probabilities(theta) @ direct), places=10)
        self.assertAlmostEqual(obj(theta).raw_value, obj.exact_expectation(theta), places=12)

    def test_zero_angles_give_uniform_distribution(self):
        g = random_graph(4, 1)
        obj = QAOAObjective(g, 1.0, p=1)
        np.testing.assert_allclose(obj.probabilities(np.zeros(2)), 1 / 16, atol=1e-12)
        self.assertAlmostEqual(obj(np.zeros(2)).raw_value, float(obj.costs.mean()), places=12)

    def test_parameter_order_and_gate_map(self):
        self.assertEqual(parameter_names(2), ("gamma_0", "beta_0", "gamma_1", "beta_1"))
        circuit = build_circuit(to_ising(TWO_PAIRS, 1.0), 2)
        theta = np.array([0.1, 0.2, 0.3, 0.4])
        angles = dict(zip(circuit.gate_names, circuit.gate_angles(theta)))
        J = circuit.hamiltonian.J
        self.assertAlmostEqual(angles["l0_RZZ_0_2"], 2 * J[0, 2] * 0.1)
        self.assertAlmostEqual(angles["l1_RZZ_0_2"], 2 * J[0, 2] * 0.3)
        self.assertAlmostEqual(angles["l0_RX_3"], 2 * 0.2)
        self.assertAlmostEqual(angles["l1_RX_0"], 2 * 0.4)
        # w_01 = w_23 = lambda gives J = 0: those gates are omitted.
        self.assertNotIn("l0_RZZ_0_1", angles)

    def test_resources(self):
        res = build_circuit(to_ising(TWO_PAIRS, 1.0), 3).resources()
        self.assertEqual((res["qubits"], res["layers"], res["rzz_per_layer"], res["two_qubit_gates"]), (4, 3, 4, 12))
        dense = build_circuit(to_ising(random_graph(5, 2), 0.37), 1).resources()
        self.assertEqual(dense["rzz_per_layer"], 10)  # n(n-1)/2: the balance term is dense

    def test_other_device_same_distribution(self):
        obj = QAOAObjective(TWO_PAIRS, 1.0, p=1, device=qml.device("default.mixed", wires=4))
        theta = np.array([0.5, 0.3])
        ref = QAOAObjective(TWO_PAIRS, 1.0, p=1)
        np.testing.assert_allclose(obj.probabilities(theta), ref.probabilities(theta), atol=1e-10)


class CallbackTests(unittest.TestCase):
    def test_resource_increment_per_call(self):
        self.assertEqual(QAOAObjective(TWO_PAIRS, 1.0)(np.zeros(2)).resources,
                         ResourceUsage(objective_evaluations=1, circuit_executions=1, shots=0))
        self.assertEqual(QAOAObjective(TWO_PAIRS, 1.0, shots=50)(np.zeros(2)).resources,
                         ResourceUsage(objective_evaluations=1, circuit_executions=1, shots=50))

    def test_shot_estimates_are_seeded_and_unbiased(self):
        theta = np.array([0.4, 0.3])
        a = [QAOAObjective(TWO_PAIRS, 1.0, shots=200, seed=5)(theta).raw_value for _ in range(2)]
        self.assertEqual(a[0], a[1])
        obj = QAOAObjective(TWO_PAIRS, 1.0, shots=20000, seed=9)
        exact = obj.exact_expectation(theta)
        probs = obj.probabilities(theta)
        std = np.sqrt(probs @ (obj.costs - exact) ** 2 / 20000)
        self.assertLess(abs(obj(theta).raw_value - exact), 4 * std)

    def test_spec_is_json_and_minimize(self):
        obj = QAOAObjective(TWO_PAIRS, 1.0, p=2, shots=10)
        self.assertEqual(obj.spec.direction, "minimize")
        self.assertEqual(obj.spec.parameter_names, parameter_names(2))
        json.dumps(obj.spec.to_dict(), allow_nan=False)

    def test_parameter_shift_gradient_matches_finite_difference(self):
        obj = QAOAObjective(random_graph(4, 11), 0.7, p=2)
        problem = obj.problem()
        for seed in range(3):
            theta = np.random.default_rng(seed).uniform(-1, 1, 4)
            plan = problem.gradient_factory(theta, problem.spec)
            shift = plan.weights @ np.array([r.objective(r.parameters).loss for r in plan.requests])
            eps = 1e-5
            fd = [(obj.exact_expectation(theta + eps * e) - obj.exact_expectation(theta - eps * e)) / (2 * eps)
                  for e in np.eye(4)]
            np.testing.assert_allclose(shift, fd, atol=1e-6)
            self.assertEqual(len(plan.requests), 2 * len(obj.circuit.gate_types))

    def test_optimizers_reduce_expected_cost_and_account(self):
        start = np.array([0.2, 0.2])
        for method, budget in (("cobyla", OptimizationBudget(60, 0)), ("spsa", OptimizationBudget(200, 0)),
                               ("adam", OptimizationBudget(400, 0))):
            settings = {"max_updates": 10} if method != "cobyla" else {}
            obj = QAOAObjective(TWO_PAIRS, 1.0, p=1)
            run = run_optimizer(obj.problem(), start, config=OptimizerConfig(method, settings), budget=budget)
            self.assertEqual(run.result.status, "completed", method)
            self.assertTrue(run.accounting_complete)
            self.assertLess(run.result.loss, obj.exact_expectation(start), method)
        # Adam: 10 updates x (2 shifts x gates) + 11 monitoring evaluations.
        gates = len(obj.circuit.gate_types)
        self.assertEqual(run.result.resources.objective_evaluations, 10 * 2 * gates + 11)
        self.assertEqual(run.result.resources.gradient_evaluations, 10)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            QAOAObjective(TWO_PAIRS, 1.0, p=0)
        with self.assertRaises(ValueError):
            QAOAObjective(TWO_PAIRS, 1.0, shots=-1)
        with self.assertRaises(ValueError):
            QAOAObjective(TWO_PAIRS, -1.0)
        with self.assertRaises(ValueError):
            QAOAObjective(graph(np.zeros((21, 21))), 1.0)
        with self.assertRaises(ValueError):
            QAOAObjective(TWO_PAIRS, 1.0)(np.zeros(3))


class DecodingTests(unittest.TestCase):
    def test_lowest_cost_valid_not_most_frequent(self):
        d = decode_counts({"0000": 60, "0101": 30, "0011": 10}, TWO_PAIRS, 1.0)
        self.assertEqual(d.most_frequent.bitstring, "0000")
        self.assertFalse(d.most_frequent.valid)
        self.assertEqual(d.selected.bitstring, "0011")
        self.assertAlmostEqual(d.selected.cost, float(original_cost(TWO_PAIRS, "0011", 1.0)))
        self.assertEqual((d.shots, d.valid_shots), (100, 40))
        expected_mean = sum(c * float(original_cost(TWO_PAIRS, s, 1.0))
                            for s, c in {"0000": 60, "0101": 30, "0011": 10}.items()) / 100
        self.assertAlmostEqual(d.sampled_mean_cost, expected_mean)
        self.assertNotAlmostEqual(d.sampled_mean_cost, d.selected.cost)

    def test_complements_are_one_partition(self):
        d = decode_counts({"0011": 3, "1100": 4, "0101": 5}, TWO_PAIRS, 1.0)
        self.assertEqual(canonical_partition("1100"), "0011")
        self.assertEqual({s.bitstring: s.count for s in d.partitions}, {"0011": 7, "0101": 5})
        self.assertEqual(d.most_frequent.bitstring, "0011")

    def test_ties_by_count_then_string(self):
        g = graph(np.zeros((4, 4)))                   # every balanced split costs 0
        d = decode_counts({"0011": 2, "0101": 5, "0110": 5}, g, 1.0)
        self.assertEqual(d.selected.bitstring, "0101")
        self.assertEqual(d.tied, ("0101", "0110", "0011"))

    def test_no_valid_sample_is_reported_invalid(self):
        d = decode_counts({"0000": 7, "1111": 3}, TWO_PAIRS, 1.0)
        self.assertIsNone(d.selected)
        self.assertEqual(d.status, "no_two_group_assignment_sampled")
        result = d.solver_result(TWO_PAIRS.sample_ids)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "no_two_group_assignment_sampled")
        self.assertEqual(result.labels, (0, 0, 0, 0))

    def test_indices_to_counts_display_order(self):
        self.assertEqual(indices_to_counts(np.array([3, 3, 12]), 4), {"0011": 2, "1100": 1})

    def test_rejects_malformed_counts(self):
        for counts in ({"001": 1}, {"0021": 1}, {"0011": -1}, {"0011": 0}):
            with self.assertRaises(ValueError):
                decode_counts(counts, TWO_PAIRS, 1.0)


class RunTests(unittest.TestCase):
    def test_fixed_parameters_run_is_reproducible(self):
        config = QAOAConfig(p=1, penalty=1.0, final_shots=500, seed=3)
        a = run_qaoa(TWO_PAIRS, config, parameters=np.array([0.4, 0.3]))
        b = run_qaoa(TWO_PAIRS, config, parameters=np.array([0.4, 0.3]))
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual(a.final_resources, ResourceUsage(circuit_executions=1, shots=500))
        self.assertEqual(a.solver_result.sample_ids, TWO_PAIRS.sample_ids)
        self.assertEqual(a.decoding.shots, 500)
        json.dumps(a.to_dict(), allow_nan=False)

    def test_optimized_run_finds_exact_optimum(self):
        config = QAOAConfig(p=2, penalty=1.0, final_shots=1000, seed=1)
        run = run_qaoa(TWO_PAIRS, config, optimizer=OptimizerConfig("cobyla"),
                       budget=OptimizationBudget(80, 0), initial_parameters=np.full(4, 0.3))
        best = exact_solve(TWO_PAIRS, 1.0)
        self.assertIn(run.decoding.selected.bitstring, best.best_valid_minimizers)
        self.assertTrue(run.solver_result.valid)
        self.assertAlmostEqual(run.solver_result.objective_value, best.best_valid_cost)
        self.assertAlmostEqual(run.ideal_expected_cost, run.optimizer.result.loss)
        self.assertGreater(run.ideal_expected_cost, best.best_valid_cost)   # expectation != selected cost

    def test_training_and_final_sampling_use_separate_seeds(self):
        seeds = QAOAConfig(seed=7).seeds()
        self.assertNotEqual(seeds["optimization_sampling"], seeds["final_sampling"])

    def test_final_samples_do_not_depend_on_training_draws(self):
        config = QAOAConfig(p=1, final_shots=200, seed=7)
        trainer = QAOAObjective(TWO_PAIRS, 1.0, shots=50, seed=config.seeds()["optimization_sampling"])
        theta = np.array([0.4, 0.3])
        first = sample_and_decode(trainer, theta, config)[0]
        trainer(theta)                                   # a training draw in between
        self.assertEqual(sample_and_decode(trainer, theta, config)[0], first)

    def test_solver_protocol(self):
        solver = QAOASolver(QAOAConfig(p=1, final_shots=200), parameters=(0.4, 0.3))
        result = solver(TWO_PAIRS)
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.labels), 4)

    def test_requires_exactly_one_parameter_source(self):
        with self.assertRaises(ValueError):
            run_qaoa(TWO_PAIRS)
        with self.assertRaises(ValueError):
            run_qaoa(TWO_PAIRS, parameters=np.zeros(2), optimizer=OptimizerConfig("cobyla"))
        with self.assertRaises(ValueError):
            run_qaoa(TWO_PAIRS, optimizer=OptimizerConfig("cobyla"))

    def test_config_validation(self):
        for kwargs in ({"p": 0}, {"final_shots": 0}, {"optimization_shots": -1}, {"penalty": -1}, {"seed": -1}):
            with self.assertRaises(ValueError):
                QAOAConfig(**kwargs)


def two_group_points(n_per_group=3, seed=0):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(0, 0.2, (n_per_group, 2)), rng.normal(3, 0.2, (n_per_group, 2))])
    return FeatureData(tuple(f"p{i}" for i in range(len(x))), ("x", "y"), x)


class ExperimentRecordTests(unittest.TestCase):
    """run_qaoa_experiment writes one v1 run record per attempt."""

    def run_record(self, temporary, **kwargs):
        options = dict(dataset={"id": "two-groups-fixture"}, kind="fixture", project_root=ROOT,
                       output_dir=temporary, config=QAOAConfig(p=1, penalty=1.0, final_shots=300, seed=4),
                       graph_config=GraphConfig("full_rbf"))
        options.update(kwargs)
        return run_qaoa_experiment(two_group_points(), **options)

    def test_optimized_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            record = self.run_record(temporary, optimizer=OptimizerConfig("cobyla"),
                                     budget=OptimizationBudget(40, 0), initial_parameters=np.array([0.2, 0.2]))
            validate_run_record(record)
            self.assertEqual(load_run(Path(temporary) / record["run_id"] / "record.json"), record)
        self.assertEqual(record["status"], "completed", record["failure_reason"])
        self.assertTrue(record["validity"]["valid"])
        config = record["configuration"]
        self.assertEqual(config["method"], "qaoa_similarity_cut")
        self.assertTrue(config["objective"]["optimizes_qaoa_objective"])
        self.assertFalse(config["execution"]["hardware"])
        self.assertEqual(config["execution"]["qubits"], 6)
        self.assertEqual(config["budget"], {"max_objective_evaluations": 40, "max_shots": 0})
        self.assertEqual(set(record["timing"]["components_seconds"]),
                         {"preprocessing", "graph", "qaoa_training", "final_sampling"})
        optimizer = record["outputs"]["optimizer"]["resources"]
        self.assertEqual(record["resources"]["training"], optimizer)
        self.assertEqual(record["resources"]["final"],
                         {"objective_evaluations": 0, "circuit_executions": 1, "shots": 300, "gradient_evaluations": 0})
        self.assertEqual(record["resources"]["total"]["circuit_executions"], optimizer["circuit_executions"] + 1)
        qaoa = record["outputs"]["qaoa"]
        selected = qaoa["final_sampling"]["selected"]
        self.assertEqual(record["outputs"]["solver"]["objective_value"], selected["cost"])
        self.assertEqual("".join(map(str, record["outputs"]["solver"]["labels"])), selected["bitstring"])
        self.assertEqual(qaoa["final_sampling"]["shots"], 300)
        self.assertEqual(set(record["seeds"]), {"qaoa_root", "optimization_sampling", "final_sampling", "optimizer"})

    def test_fixed_parameters_record_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            a = self.run_record(temporary, parameters=np.array([0.4, 0.3]))
            b = self.run_record(temporary, parameters=np.array([0.4, 0.3]))
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["outputs"]["qaoa"]["final_sampling"], b["outputs"]["qaoa"]["final_sampling"])
        self.assertEqual(a["outputs"]["solver"], b["outputs"]["solver"])
        self.assertEqual(a["configuration"]["parameters"]["mode"], "fixed")
        self.assertEqual(a["resources"]["training"],
                         {"objective_evaluations": 0, "circuit_executions": 0, "shots": 0, "gradient_evaluations": 0})
        self.assertIsNone(a["configuration"]["optimizer"])

    def test_optimizer_failure_gives_failed_record_without_sampling(self):
        failed = OptimizerResult(parameter_names(1), np.array([0.1, 0.1]), None, "failed", "RuntimeError: boom",
                                 ResourceUsage(objective_evaluations=3, circuit_executions=3))
        stub = OptimizerRun(failed, {}, (), True)
        with mock.patch("quantum_clustering.qaoa.run_optimizer", return_value=stub), \
                tempfile.TemporaryDirectory() as temporary:
            record = self.run_record(temporary, optimizer=OptimizerConfig("cobyla"),
                                     budget=OptimizationBudget(40, 0), initial_parameters=np.array([0.2, 0.2]))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["failure_reason"], "optimizer_failed: RuntimeError: boom")
        self.assertEqual(record["resources"]["training"]["objective_evaluations"], 3)
        self.assertEqual(record["resources"]["final"]["shots"], 0)
        self.assertNotIn("final_sampling", record["outputs"]["qaoa"])
        self.assertNotIn("final_sampling", record["timing"]["components_seconds"])

    def test_rejected_before_execution(self):
        many = FeatureData(tuple(f"p{i}" for i in range(21)), ("x",), np.arange(21.0)[:, None])
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "one qubit per sample"):
                run_qaoa_experiment(many, dataset={"id": "big"}, parameters=np.zeros(2),
                                    project_root=ROOT, output_dir=temporary)
            for kwargs in ({}, {"parameters": np.zeros(2), "optimizer": OptimizerConfig("cobyla")},
                           {"optimizer": OptimizerConfig("cobyla"), "initial_parameters": np.zeros(2)},
                           {"parameters": np.zeros(3)}):
                with self.assertRaises(ValueError):
                    self.run_record(temporary, **kwargs)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_labels_need_an_evaluation_space(self):
        labels = EvaluationLabels(two_group_points().sample_ids, ("B", "B", "B", "M", "M", "M"))
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(ValueError):
            self.run_record(temporary, parameters=np.zeros(2), evaluation_labels=labels)

    def test_evaluated_record_scores_after_clustering(self):
        points = two_group_points()
        labels = EvaluationLabels(points.sample_ids, ("B", "B", "B", "M", "M", "M"))
        with tempfile.TemporaryDirectory() as temporary:
            record = self.run_record(temporary, optimizer=OptimizerConfig("cobyla"),
                                     budget=OptimizationBudget(40, 0), initial_parameters=np.array([0.2, 0.2]),
                                     evaluation_space=prepare_evaluation_space(points), evaluation_labels=labels)
        self.assertTrue(record["validity"]["valid"])
        self.assertIsNotNone(record["metrics"]["silhouette"]["value"])
        self.assertIsNotNone(record["metrics"]["ari"]["value"])


if __name__ == "__main__":
    unittest.main()
