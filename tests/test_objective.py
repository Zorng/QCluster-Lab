import itertools
import json
import unittest

import numpy as np

from quantum_clustering.fixtures import feature_fixture, graph_fixture
from quantum_clustering.interfaces import WeightedGraph
from quantum_clustering.objective import (
    EXACT_MAX_VERTICES, QUBO, as_assignment, assignment_string, balance_penalty, bits_to_spins,
    cut_weight, enumerate_assignments, exact_solve, is_valid_partition, objective_configuration,
    original_cost, qubo_to_ising, spins_to_bits, to_ising, to_qubo,
)

PENALTIES = (0.0, 0.3, 1.0, 5.0)


def graph(weights):
    w = np.array(weights, dtype=float)
    return WeightedGraph(tuple(f"s{i}" for i in range(len(w))), w, {"method": "test_fixture"})


def from_edges(n, edges):
    w = np.zeros((n, n))
    for i, j, value in edges:
        w[i, j] = w[j, i] = value
    return graph(w)


def random_graph(n, seed, zero_fraction=0.4):
    rng = np.random.default_rng(seed)
    w = np.triu(rng.uniform(0.05, 2.0, (n, n)) * (rng.random((n, n)) > zero_fraction), k=1)
    return graph(w + w.T)


TRIANGLE = from_edges(3, [(0, 1, 1.0), (0, 2, 2.0), (1, 2, 0.5)])   # odd n
FIXTURES = {
    "interfaces_fixture_n4": graph_fixture(feature_fixture()),      # two disjoint edges
    "triangle_n3": TRIANGLE,
    "random_sparse_n5": random_graph(5, seed=1),                    # odd n, zero weights
    "random_sparse_n6": random_graph(6, seed=2),
    "zero_weights_n4": graph(np.zeros((4, 4))),
    "zero_weights_n5": graph(np.zeros((5, 5))),
    "single_edge_n2": from_edges(2, [(0, 1, 1.0)]),
}


class AgreementTests(unittest.TestCase):
    """Original, QUBO and Ising costs agree for every assignment of every fixture."""

    def test_all_assignments_agree(self):
        for (name, g), lam in itertools.product(FIXTURES.items(), PENALTIES):
            with self.subTest(fixture=name, penalty=lam):
                rows = enumerate_assignments(g.weights.shape[0])
                original = original_cost(g, rows, lam)
                qubo = to_qubo(g, lam)
                ising = to_ising(g, lam)
                np.testing.assert_allclose(qubo.energy(rows), original, rtol=0, atol=1e-12)
                np.testing.assert_allclose(ising.energy(rows), original, rtol=0, atol=1e-12)
                np.testing.assert_allclose(ising.energy_spins(bits_to_spins(rows)), original, atol=1e-12)
                np.testing.assert_allclose(ising.diagonal(), original, atol=1e-12)

    def test_single_assignments_and_strings(self):
        g = FIXTURES["random_sparse_n5"]
        for x in ("00000", "10110", "11111"):
            vec = as_assignment(x, 5)
            expected = original_cost(g, vec, 1.0)
            self.assertIsInstance(expected, float)
            self.assertAlmostEqual(original_cost(g, x, 1.0), expected)
            self.assertAlmostEqual(to_qubo(g, 1.0).energy(x), expected)
            self.assertAlmostEqual(to_ising(g, 1.0).energy(x), expected)

    def test_closed_form_ising_matches_general_conversion(self):
        for (name, g), lam in itertools.product(FIXTURES.items(), PENALTIES):
            with self.subTest(fixture=name, penalty=lam):
                direct, general = to_ising(g, lam), qubo_to_ising(to_qubo(g, lam))
                self.assertAlmostEqual(direct.constant, general.constant, places=12)
                np.testing.assert_allclose(direct.h, general.h, atol=1e-12)
                np.testing.assert_allclose(direct.J, general.J, atol=1e-12)

    def test_general_qubo_to_ising_with_nonzero_fields(self):
        rng = np.random.default_rng(7)
        q = QUBO(1.5, rng.normal(size=4), np.triu(rng.normal(size=(4, 4)), k=1))
        ising = qubo_to_ising(q)
        self.assertTrue(np.any(ising.h != 0))
        rows = enumerate_assignments(4)
        np.testing.assert_allclose(ising.energy(rows), q.energy(rows), atol=1e-12)

    def test_label_swap_symmetry_and_zero_fields(self):
        for name, g in FIXTURES.items():
            with self.subTest(fixture=name):
                rows = enumerate_assignments(g.weights.shape[0])
                np.testing.assert_allclose(original_cost(g, rows, 0.7), original_cost(g, 1 - rows, 0.7))
                np.testing.assert_array_equal(to_ising(g, 0.7).h, 0.0)


class HandComputedTests(unittest.TestCase):
    """Triangle w01=1, w02=2, w12=0.5 with penalty 1 (n=3, degrees 3, 1.5, 2.5)."""

    def test_original_terms(self):
        self.assertEqual(cut_weight(TRIANGLE, as_assignment("100", 3)), 3.0)
        self.assertEqual(balance_penalty(3, as_assignment("100", 3), 1.0), 0.25)
        self.assertEqual(original_cost(TRIANGLE, "100", 1.0), 3.25)
        self.assertEqual(original_cost(TRIANGLE, "000", 1.0), 2.25)

    def test_qubo_coefficients(self):
        q = to_qubo(TRIANGLE, 1.0)
        self.assertEqual(q.constant, 2.25)
        np.testing.assert_allclose(q.linear, [1.0, -0.5, 0.5])
        np.testing.assert_allclose(q.quadratic, [[0, 0, -2], [0, 0, 1], [0, 0, 0]])

    def test_ising_coefficients(self):
        h = to_ising(TRIANGLE, 1.0)
        self.assertAlmostEqual(h.constant, 3.5 / 2 + 3 / 4)
        np.testing.assert_allclose(h.J, [[0, 0, -0.5], [0, 0, 0.25], [0, 0, 0]])
        self.assertEqual(h.terms(), [((0, 2), -0.5), ((1, 2), 0.25)])

    def test_each_edge_counted_once(self):
        g = FIXTURES["single_edge_n2"]
        self.assertEqual(original_cost(g, "01", 0.0), 1.0)
        self.assertEqual(to_qubo(g, 0.0).energy("01"), 1.0)

    def test_constant_is_retained(self):
        g = FIXTURES["zero_weights_n4"]
        ising = to_ising(g, 1.0)
        self.assertEqual(ising.constant, 1.0)                 # lam * n / 4
        self.assertEqual(ising.energy("0000"), 4.0)           # lam * n**2 / 4
        without_constant = ising.energy("0000") - ising.constant
        self.assertNotEqual(without_constant, original_cost(g, "0000", 1.0))


class ConventionTests(unittest.TestCase):
    def test_enumeration_order_matches_display_strings(self):
        rows = enumerate_assignments(4)
        self.assertEqual(rows.shape, (16, 4))
        for k in range(16):
            self.assertEqual(assignment_string(rows[k]), format(k, "04b"))
        np.testing.assert_array_equal(as_assignment("0011", 4), rows[3])

    def test_spin_convention(self):
        np.testing.assert_array_equal(bits_to_spins([0, 1]), [1, -1])
        rows = enumerate_assignments(3)
        np.testing.assert_array_equal(spins_to_bits(bits_to_spins(rows)), rows)
        with self.assertRaises(ValueError):
            spins_to_bits([0, 1])

    def test_balance_interactions_are_dense(self):
        g = FIXTURES["interfaces_fixture_n4"]      # 2 edges out of 6 pairs
        self.assertEqual(len(to_ising(g, 0.0).terms()), 2)
        self.assertEqual(len(to_ising(g, 0.3).terms()), 6)

    def test_configuration_record(self):
        config = objective_configuration(0.3)
        self.assertEqual(json.loads(json.dumps(config)), config)
        self.assertEqual(config["penalty"], 0.3)
        self.assertEqual(config["direction"], "minimize")


class ExactEnumerationTests(unittest.TestCase):
    def test_not_maxcut_of_similarity(self):
        # Two strong pairs joined by a weak link: the cut should separate the weak link.
        path = from_edges(4, [(0, 1, 5.0), (1, 2, 0.1), (2, 3, 5.0)])
        exact = exact_solve(path, 1.0)
        self.assertEqual(exact.best_valid_minimizers, ("0011", "1100"))
        self.assertAlmostEqual(exact.best_valid_cost, 0.1)
        maxcut = max(enumerate_assignments(4), key=lambda x: cut_weight(path, x))
        self.assertEqual(assignment_string(maxcut), "0101")
        self.assertGreater(original_cost(path, maxcut, 1.0), exact.best_valid_cost)

    def test_zero_penalty_prefers_single_group_and_reports_it(self):
        exact = exact_solve(TRIANGLE, 0.0)
        self.assertEqual(exact.unconstrained_cost, 0.0)
        self.assertEqual(exact.unconstrained_minimizers, ("000", "111"))
        self.assertTrue(exact.unconstrained_includes_single_group)
        self.assertFalse(exact.unconstrained_is_valid)
        self.assertEqual(exact.best_valid_minimizers, ("010", "101"))
        self.assertEqual(exact.best_valid_cost, 1.5)

    def test_small_penalty_still_single_group_large_penalty_valid(self):
        small = exact_solve(TRIANGLE, 0.1)
        self.assertTrue(small.unconstrained_includes_single_group)
        self.assertAlmostEqual(small.unconstrained_cost, small.single_group_cost)
        large = exact_solve(TRIANGLE, 5.0)
        self.assertTrue(large.unconstrained_is_valid)
        self.assertEqual(large.unconstrained_cost, large.best_valid_cost)

    def test_odd_n_balance_floor(self):
        exact = exact_solve(FIXTURES["zero_weights_n5"], 1.0)
        self.assertEqual(exact.best_valid_cost, 0.25)
        self.assertEqual(len(exact.best_valid_minimizers), 20)      # C(5,2) + C(5,3)
        self.assertTrue(all(as_assignment(s, 5).sum() in (2, 3) for s in exact.best_valid_minimizers))

    def test_zero_weights_and_zero_penalty_all_tie(self):
        exact = exact_solve(FIXTURES["zero_weights_n4"], 0.0)
        self.assertEqual(len(exact.unconstrained_minimizers), 16)
        self.assertEqual(len(exact.best_valid_minimizers), 14)
        self.assertEqual(exact.best_valid_cost, 0.0)

    def test_gap_only_for_valid_candidates(self):
        exact = exact_solve(TRIANGLE, 0.1)
        self.assertAlmostEqual(exact.gap_to_best_valid("001", original_cost(TRIANGLE, "001", 0.1)), 1.0)
        with self.assertRaises(ValueError):
            exact.gap_to_best_valid("000", exact.single_group_cost)

    def test_matches_brute_force_on_random_graphs(self):
        for seed in range(5):
            g = random_graph(6, seed)
            exact = exact_solve(g, 0.5)
            costs = {"".join(map(str, x)): original_cost(g, np.array(x), 0.5)
                     for x in itertools.product((0, 1), repeat=6)}
            valid = {s: c for s, c in costs.items() if is_valid_partition(as_assignment(s, 6))}
            self.assertAlmostEqual(exact.unconstrained_cost, min(costs.values()))
            self.assertAlmostEqual(exact.best_valid_cost, min(valid.values()))
            self.assertIn(min(valid, key=valid.get), exact.best_valid_minimizers)
        self.assertEqual(json.loads(json.dumps(exact.to_dict())), exact.to_dict())


class ValidationTests(unittest.TestCase):
    def test_rejects_bad_inputs(self):
        for bad in (-1.0, float("nan"), float("inf"), True, "1"):
            with self.subTest(penalty=bad), self.assertRaises(ValueError):
                to_qubo(TRIANGLE, bad)
        with self.assertRaises(TypeError):
            to_qubo(np.zeros((3, 3)), 1.0)
        with self.assertRaises(ValueError):
            as_assignment("01", 3)
        with self.assertRaises(ValueError):
            as_assignment([0, 2, 1], 3)
        with self.assertRaises(ValueError):
            enumerate_assignments(EXACT_MAX_VERTICES + 1)
        with self.assertRaises(ValueError):
            QUBO(0.0, np.zeros(2), np.array([[0.0, 0.0], [1.0, 0.0]]))

    def test_coefficients_are_read_only(self):
        q = to_qubo(TRIANGLE, 1.0)
        with self.assertRaises(ValueError):
            q.linear[0] = 9.0


if __name__ == "__main__":
    unittest.main()
