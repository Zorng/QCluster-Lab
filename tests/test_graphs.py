import inspect
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import kneighbors_graph

from quantum_clustering.data import FeatureData
from quantum_clustering.fixtures import feature_fixture, label_fixture
from quantum_clustering.graphs import (
    GraphConfig, GraphConnectivityError, build_similarity_graph, connected_components,
    graph_diagnostics, make_graph_builder, median_pairwise_distance, pairwise_squared_distances,
)
from quantum_clustering.interfaces import WeightedGraph, validate_graph_output

ROOT = Path(__file__).resolve().parents[1]


def line(*values, prefix="p"):
    """One-dimensional points with readable IDs p0, p1, ..."""
    return FeatureData(tuple(f"{prefix}{i}" for i in range(len(values))), ("x",),
                       np.array(values, dtype=float)[:, None])


FULL = GraphConfig("full_rbf", sigma=1.0)


def knn(k, symmetrization, **kwargs):
    return GraphConfig("knn_rbf", sigma=kwargs.pop("sigma", 1.0), n_neighbors=k,
                       symmetrization=symmetrization, **kwargs)


class HandComputedFixtureTests(unittest.TestCase):
    """Points 0, 1, 3 with sigma = 1: squared distances 1, 9, 4."""

    def setUp(self):
        self.data = line(0, 1, 3)
        self.w01, self.w02, self.w12 = np.exp(-0.5), np.exp(-4.5), np.exp(-2.0)

    def test_full_rbf_matches_hand_calculation(self):
        graph = build_similarity_graph(self.data, FULL)
        expected = [[0, self.w01, self.w02], [self.w01, 0, self.w12], [self.w02, self.w12, 0]]
        np.testing.assert_allclose(graph.weights, expected, rtol=0, atol=1e-15)
        self.assertEqual(graph.sample_ids, ("p0", "p1", "p2"))
        self.assertEqual(graph.construction["sigma"], 1.0)
        self.assertEqual(graph.construction["sigma_source"], "fixed")
        self.assertEqual(graph.construction["diagnostics"]["n_edges"], 3)

    def test_knn_union_and_mutual_differ_as_expected(self):
        # Nearest neighbour lists (k=1): p0 -> p1, p1 -> p0, p2 -> p1.
        union = build_similarity_graph(self.data, knn(1, "union"))
        np.testing.assert_allclose(union.weights, [[0, self.w01, 0], [self.w01, 0, self.w12], [0, self.w12, 0]])
        mutual = build_similarity_graph(self.data, knn(1, "mutual"))
        np.testing.assert_allclose(mutual.weights, [[0, self.w01, 0], [self.w01, 0, 0], [0, 0, 0]])
        self.assertEqual(mutual.construction["diagnostics"]["isolated_sample_ids"], ["p2"])
        self.assertEqual(mutual.construction["diagnostics"]["component_sizes"], [2, 1])
        self.assertEqual(union.construction["diagnostics"]["n_components"], 1)

    def test_median_sigma_is_resolved_and_recorded(self):
        # Pair distances 1, 3, 2 -> median 2.
        graph = build_similarity_graph(self.data, GraphConfig("full_rbf"))
        self.assertEqual(graph.construction["sigma"], 2.0)
        self.assertEqual(graph.construction["sigma_source"], "median_pairwise_distance")
        self.assertAlmostEqual(graph.weights[0, 1], np.exp(-1 / 8))


class GraphContractTests(unittest.TestCase):
    def assert_valid_graph(self, graph, data):
        w = graph.weights
        self.assertIsInstance(graph, WeightedGraph)
        validate_graph_output(graph, data.sample_ids)
        self.assertTrue(np.array_equal(w, w.T))
        self.assertTrue(np.all(w >= 0) and np.all(w <= 1))
        self.assertTrue(np.all(np.diag(w) == 0))
        self.assertFalse(w.flags.writeable)
        json.dumps(graph.construction, allow_nan=False)

    def test_every_configuration_returns_the_shared_contract(self):
        rng = np.random.default_rng(3)
        data = FeatureData(tuple(f"s{i}" for i in range(12)), ("a", "b", "c"), rng.normal(size=(12, 3)))
        original = data.X.copy()
        for config in (FULL, GraphConfig(), knn(3, "union"), knn(3, "mutual"), knn(11, "mutual")):
            with self.subTest(config=config):
                self.assert_valid_graph(build_similarity_graph(data, config), data)
        np.testing.assert_array_equal(data.X, original)

    def test_agrees_with_scikit_learn_reference_without_ties(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(15, 4))
        data = FeatureData(tuple(f"s{i}" for i in range(15)), ("a", "b", "c", "d"), x)
        sigma, gamma = 1.3, 1 / (2 * 1.3 ** 2)
        reference = rbf_kernel(x, gamma=gamma)
        np.fill_diagonal(reference, 0)
        full = build_similarity_graph(data, GraphConfig("full_rbf", sigma=sigma))
        np.testing.assert_allclose(full.weights, reference, rtol=1e-12, atol=1e-15)
        directed = kneighbors_graph(x, 4, mode="connectivity", include_self=False).toarray() > 0
        for symmetrization, mask in (("union", directed | directed.T), ("mutual", directed & directed.T)):
            graph = build_similarity_graph(data, knn(4, symmetrization, sigma=sigma))
            np.testing.assert_allclose(graph.weights, np.where(mask, reference, 0), rtol=1e-12, atol=1e-15)

    def test_squared_distances_are_exactly_symmetric_and_nonnegative(self):
        x = np.random.default_rng(0).normal(scale=1e3, size=(20, 5))
        squared = pairwise_squared_distances(x)
        self.assertTrue(np.array_equal(squared, squared.T))
        self.assertTrue(np.all(squared >= 0) and np.all(np.diag(squared) == 0))

    def test_builder_adapter_and_representation_metadata(self):
        data = feature_fixture()
        builder = make_graph_builder(knn(1, "union"), representation_metadata={"space": "fixture_raw"})
        graph = validate_graph_output(builder(data), data.sample_ids)
        self.assertEqual(graph.construction["representation"]["metadata"], {"space": "fixture_raw"})
        self.assertEqual(graph.construction["representation"]["feature_names"], ["coordinate_x", "coordinate_y"])


class EdgeCaseTests(unittest.TestCase):
    def test_duplicate_points_keep_both_ids_with_unit_similarity(self):
        data = line(0, 0, 5)
        graph = build_similarity_graph(data, FULL)
        self.assertEqual(graph.sample_ids, ("p0", "p1", "p2"))
        self.assertEqual(graph.weights[0, 1], 1.0)
        self.assertEqual(graph.construction["construction_counts"]["n_duplicate_pairs"], 1)
        # Duplicates are excluded from the median rule: distances 5 and 5 remain.
        self.assertEqual(build_similarity_graph(data, GraphConfig("full_rbf")).construction["sigma"], 5.0)

    def test_all_identical_points_reject_median_but_allow_fixed_width(self):
        data = line(2, 2, 2)
        with self.assertRaisesRegex(ValueError, "identical"):
            build_similarity_graph(data, GraphConfig("full_rbf"))
        np.testing.assert_array_equal(build_similarity_graph(data, FULL).weights, 1 - np.eye(3))

    def test_ties_include_every_equidistant_neighbour_regardless_of_row_order(self):
        # p0 at 0 has two neighbours at distance 1; k=1 keeps both.
        data = line(0, -1, 1)
        graph = build_similarity_graph(data, knn(1, "union"))
        self.assertGreater(graph.weights[0, 1], 0)
        self.assertGreater(graph.weights[0, 2], 0)
        sizes = graph.construction["construction_counts"]["neighbour_list_sizes"]
        self.assertEqual((sizes["max"], sizes["n_vertices_extended_by_ties"]), (2, 1))
        order = [2, 0, 1]
        permuted = FeatureData(tuple(data.sample_ids[i] for i in order), ("x",), data.X[order])
        again = build_similarity_graph(permuted, knn(1, "union"))
        back = np.argsort(order)
        np.testing.assert_array_equal(again.weights[np.ix_(back, back)], graph.weights)

    def test_disconnected_components_are_recorded_or_rejected(self):
        data = line(0, 1, 100, 101)
        graph = build_similarity_graph(data, knn(1, "union"))
        self.assertEqual(graph.construction["diagnostics"]["component_sizes"], [2, 2])
        self.assertEqual(graph.construction["diagnostics"]["isolated_sample_ids"], [])
        with self.assertRaises(GraphConnectivityError) as caught:
            build_similarity_graph(data, knn(1, "union", on_disconnected="error"))
        self.assertEqual(caught.exception.diagnostics["n_components"], 2)

    def test_isolated_vertices_are_recorded_or_rejected(self):
        data = line(0, 1, 3)
        graph = build_similarity_graph(data, knn(1, "mutual"))
        self.assertEqual(len(graph.sample_ids), 3)  # never dropped
        with self.assertRaisesRegex(GraphConnectivityError, "p2"):
            build_similarity_graph(data, knn(1, "mutual", on_isolated="error"))

    def test_rbf_underflow_is_counted_not_hidden(self):
        graph = build_similarity_graph(line(0, 1000), FULL)
        self.assertEqual(graph.weights[0, 1], 0.0)
        counts = graph.construction["construction_counts"]
        self.assertEqual((counts["n_candidate_pairs"], counts["n_underflow_pairs"]), (1, 1))
        self.assertEqual(graph.construction["diagnostics"]["isolated_sample_ids"], ["p0", "p1"])

    def test_connected_components_helper(self):
        w = np.zeros((5, 5))
        w[0, 3] = w[3, 0] = w[1, 2] = w[2, 1] = 0.5
        self.assertEqual(connected_components(w), [[0, 3], [1, 2], [4]])
        self.assertEqual(median_pairwise_distance(pairwise_squared_distances(np.array([[0.], [3.], [4.]]))), 3.0)


class ValidationTests(unittest.TestCase):
    def test_invalid_widths(self):
        for sigma in (0, -1.0, np.nan, np.inf, True, "1.0", "silverman"):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                GraphConfig("full_rbf", sigma=sigma)

    def test_invalid_neighbour_settings(self):
        for k in (0, -1, 1.5, True, None):
            with self.subTest(k=k), self.assertRaises(ValueError):
                GraphConfig("knn_rbf", sigma=1.0, n_neighbors=k, symmetrization="union")
        with self.assertRaises(ValueError):
            GraphConfig("knn_rbf", sigma=1.0, n_neighbors=2)
        with self.assertRaises(ValueError):
            GraphConfig("knn_rbf", sigma=1.0, n_neighbors=2, symmetrization="max")
        with self.assertRaises(ValueError):
            GraphConfig("full_rbf", sigma=1.0, n_neighbors=2)
        with self.assertRaisesRegex(ValueError, "n - 1"):
            build_similarity_graph(line(0, 1, 2), knn(3, "union"))

    def test_invalid_kind_policy_and_unknown_keys(self):
        with self.assertRaises(ValueError):
            GraphConfig("epsilon_ball", sigma=1.0)
        with self.assertRaises(ValueError):
            GraphConfig("full_rbf", sigma=1.0, on_isolated="drop")
        with self.assertRaisesRegex(ValueError, "unknown"):
            GraphConfig.from_dict({"kind": "full_rbf", "sigma": 1.0, "labels": "diagnosis"})

    def test_nonfinite_or_too_few_coordinates(self):
        for bad in (np.nan, np.inf, -np.inf):
            data = FeatureData(("a", "b"), ("x",), np.array([[0.], [bad]]))
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                build_similarity_graph(data, FULL)
        with self.assertRaisesRegex(ValueError, "two samples"):
            build_similarity_graph(line(0), FULL)
        with self.assertRaisesRegex(ValueError, "overflow"):
            build_similarity_graph(line(0, 1e200), FULL)


class ReproducibilityAndLabelSeparationTests(unittest.TestCase):
    def test_repeated_builds_are_identical_and_config_round_trips(self):
        config = knn(2, "mutual", sigma="median_pairwise_distance")
        first = build_similarity_graph(feature_fixture(), config)
        second = build_similarity_graph(feature_fixture(), GraphConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        np.testing.assert_array_equal(first.weights, second.weights)
        self.assertEqual(first.construction, second.construction)

    def test_project_config_file_loads(self):
        settings = json.loads((ROOT / "configs" / "similarity_graphs.json").read_text())
        for name, values in settings["graphs"].items():
            with self.subTest(name=name):
                graph = build_similarity_graph(feature_fixture(), GraphConfig.from_dict(values))
                self.assertEqual(graph.construction["config"], GraphConfig.from_dict(values).to_dict())

    def test_labels_cannot_enter_construction(self):
        with self.assertRaisesRegex(ValueError, "FeatureData"):
            build_similarity_graph(label_fixture(), FULL)
        parameters = set(inspect.signature(build_similarity_graph).parameters)
        self.assertEqual(parameters, {"representation", "config", "representation_metadata"})
        self.assertNotIn("label", json.dumps(GraphConfig().to_dict()).lower())
        graph = build_similarity_graph(feature_fixture(), FULL)
        self.assertIs(graph.construction["labels_used"], False)
        self.assertEqual(graph_diagnostics(graph), graph.construction["diagnostics"])


if __name__ == "__main__":
    unittest.main()
