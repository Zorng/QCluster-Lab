import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse.csgraph import laplacian
from scipy.stats import ortho_group
from sklearn.cluster import SpectralClustering
from sklearn.datasets import make_circles, make_moons

from quantum_clustering.data import FeatureData
from quantum_clustering.fixtures import feature_fixture, graph_fixture
from quantum_clustering.graphs import GraphConfig, build_similarity_graph
from quantum_clustering.interfaces import WeightedGraph, validate_solver_output
from quantum_clustering.kmeans import KMeansConfig, solve_kmeans
from quantum_clustering.run_records import load_run, validate_run_record
from quantum_clustering.spectral import (
    SpectralConfig, SpectralEmbedding, SpectralInputError, fit_spectral, normalize_rows,
    normalized_affinity, run_spectral_experiment, solve_spectral, spectral_embedding,
)

ROOT = Path(__file__).resolve().parents[1]


def same_partition(left, right):
    """Compare membership relationships, never arbitrary cluster numbers."""
    a, b = np.asarray(left), np.asarray(right)
    return np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


def graph(weights, prefix="s"):
    w = np.array(weights, dtype=float)
    return WeightedGraph(tuple(f"{prefix}{i}" for i in range(len(w))), w, {"method": "test_fixture"})


def blocks(sizes, inside=1.0, between=0.0, seed=0):
    """Dense blocks of similarity ``inside`` (with mild noise) joined by weight ``between``."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    w = np.where(labels[:, None] == labels[None, :], inside, between) * rng.uniform(0.8, 1.0, (n, n))
    w = np.triu(w, 1)
    return graph(w + w.T), labels


def points(x, prefix="p"):
    return FeatureData(tuple(f"{prefix}{i}" for i in range(len(x))), ("x", "y"), np.asarray(x, dtype=float))


MOONS_X, MOONS_Y = make_moons(n_samples=60, noise=0.05, random_state=0)
MOONS = build_similarity_graph(points(MOONS_X), GraphConfig("knn_rbf", sigma=0.3, n_neighbors=6,
                                                            symmetrization="union"))


class ReferenceAgreementTests(unittest.TestCase):
    """Controlled graphs agree with independent references, up to permutation and basis."""

    def test_partition_matches_scikit_learn_reference(self):
        for name, (g, truth) in {"moons": (MOONS, MOONS_Y), "blocks": blocks([7, 5], between=0.05)}.items():
            with self.subTest(graph=name):
                ours = solve_spectral(g)
                reference = SpectralClustering(2, affinity="precomputed", random_state=0,
                                               assign_labels="kmeans").fit_predict(g.weights)
                self.assertTrue(ours.valid)
                self.assertTrue(same_partition(ours.labels, reference))
                self.assertTrue(same_partition(ours.labels, truth))

    def test_eigenvalues_and_eigenspace_match_scipy_laplacian(self):
        lap = laplacian(MOONS.weights, normed=True)
        values, vectors = np.linalg.eigh(lap)
        for r in (1, 2, 4):
            with self.subTest(n_components=r):
                emb = spectral_embedding(MOONS.weights, r)
                np.testing.assert_allclose(emb.eigenvalues, 1 - values[:r], atol=1e-10)
                ours = emb.eigenvectors @ emb.eigenvectors.T            # basis-free projector
                theirs = vectors[:, :r] @ vectors[:, :r].T
                np.testing.assert_allclose(ours, theirs, atol=1e-8)

    def test_normalized_affinity_definition(self):
        w = blocks([3, 3], between=0.2)[0].weights
        d = w.sum(axis=1)
        np.testing.assert_allclose(normalized_affinity(w), w / np.sqrt(np.outer(d, d)))

    def test_rotation_within_eigenspace_does_not_change_rows_or_partition(self):
        emb = spectral_embedding(MOONS.weights, 2)
        q = ortho_group.rvs(2, random_state=3)
        rows, _ = normalize_rows(emb.eigenvectors)
        rotated, _ = normalize_rows(emb.eigenvectors @ q)
        np.testing.assert_allclose(rotated, rows @ q, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), 1.0)

    def test_deterministic_sign_and_seeded_result(self):
        emb = spectral_embedding(MOONS.weights, 3)
        pivots = np.argmax(np.abs(emb.eigenvectors), axis=0)
        self.assertTrue(np.all(emb.eigenvectors[pivots, range(3)] > 0))
        first, second = fit_spectral(MOONS), fit_spectral(MOONS)
        self.assertEqual(first.solver_result.labels, second.solver_result.labels)
        np.testing.assert_array_equal(first.row_normalized, second.row_normalized)


class DistinctionTests(unittest.TestCase):
    def test_spectral_separates_rings_where_direct_kmeans_cannot(self):
        x, truth = make_circles(n_samples=80, factor=0.4, noise=0.03, random_state=1)
        data = points(x)
        g = build_similarity_graph(data, GraphConfig("knn_rbf", sigma=0.3, n_neighbors=6, symmetrization="union"))
        self.assertTrue(same_partition(solve_spectral(g).labels, truth))
        self.assertFalse(same_partition(solve_kmeans(data).labels, truth))

    def test_embedding_has_one_row_per_sample_not_per_feature(self):
        fit = fit_spectral(MOONS, config=SpectralConfig(n_components=3, kmeans=KMeansConfig()))
        self.assertEqual(fit.row_normalized.shape, (60, 3))       # n samples x retained dimension
        self.assertEqual(fit.to_dict()["configuration"]["retained_dimension"], 3)
        self.assertFalse(fit.to_dict()["optimizes_qaoa_objective"])
        self.assertIsNone(fit.solver_result.objective_value)


class DegenerateInputTests(unittest.TestCase):
    def test_isolated_vertex_policies(self):
        w = blocks([3, 3], between=0.1)[0].weights
        w = np.pad(w, ((0, 1), (0, 1)))
        g = graph(w)
        fit = fit_spectral(g)
        self.assertEqual(fit.solver_result.status, "completed")
        self.assertIsNone(fit.solver_result.labels)
        self.assertFalse(fit.solver_result.valid)
        self.assertEqual(fit.solver_result.reason, "isolated_vertices_degree_zero")
        self.assertEqual(fit.isolated_sample_ids, ("s6",))
        with self.assertRaises(SpectralInputError):
            fit_spectral(g, config=SpectralConfig(on_isolated="error"))

    def test_disconnected_two_components_and_eigenspace_ambiguity(self):
        two = graph_fixture(feature_fixture())                    # two separate edges
        fit = fit_spectral(two)
        self.assertEqual(fit.n_graph_components, 2)
        self.assertTrue(same_partition(fit.solver_result.labels, (0, 0, 1, 1)))
        np.testing.assert_allclose(fit.embedding.eigenvalues, [1.0, 1.0])
        self.assertFalse(fit.embedding.eigenspace_ambiguous)       # next eigenvalue is -1
        three, _ = blocks([3, 3, 3])                               # three components, k = 2
        fit3 = fit_spectral(three)
        self.assertEqual(fit3.n_graph_components, 3)
        self.assertTrue(fit3.embedding.eigenspace_ambiguous)
        self.assertTrue(fit3.to_dict()["eigenspace_ambiguous"])

    def test_zero_embedding_row_policies(self):
        g, _ = blocks([3, 3], between=0.1)
        vectors = np.ones((6, 2))
        vectors[4] = 0.0
        fake = SpectralEmbedding(np.array([1.0, .5]), vectors, .2, .3)
        with patch("quantum_clustering.spectral.spectral_embedding", return_value=fake):
            fit = fit_spectral(g)
            self.assertIsNone(fit.solver_result.labels)
            self.assertEqual(fit.solver_result.reason, "zero_embedding_rows")
            self.assertEqual(fit.zero_row_sample_ids, ("s4",))
            with self.assertRaises(SpectralInputError):
                fit_spectral(g, config=SpectralConfig(on_zero_row="error"))
        rows, mask = normalize_rows(vectors)
        np.testing.assert_array_equal(mask, [False] * 4 + [True, False])
        np.testing.assert_array_equal(rows[4], [0.0, 0.0])

    def test_small_sample_counts(self):
        pair = graph([[0, 1], [1, 0]])
        result = solve_spectral(pair)
        self.assertTrue(result.valid)
        self.assertEqual(sorted(result.labels), [0, 1])
        with self.assertRaises(ValueError):
            solve_spectral(pair, config=SpectralConfig(n_clusters=3, kmeans=KMeansConfig(n_clusters=3)))
        with self.assertRaises(ValueError):
            solve_spectral(pair, config=SpectralConfig(n_components=3))

    def test_too_few_distinct_embedding_rows_is_explained_invalid(self):
        complete = graph(np.ones((4, 4)) - np.eye(4))   # top eigenvector constant; k=1 rows identical
        result = solve_spectral(complete, config=SpectralConfig(n_components=1))
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "insufficient_distinct_samples")


class ContractTests(unittest.TestCase):
    def test_solver_contract_preserves_ids_and_order(self):
        shuffled = WeightedGraph(tuple(f"id-{c}" for c in "dbca"), graph_fixture(feature_fixture()).weights,
                                 {"method": "fixture"})
        result = solve_spectral(shuffled)
        validate_solver_output(result, shuffled.sample_ids)
        self.assertEqual(result.sample_ids, ("id-d", "id-b", "id-c", "id-a"))

    def test_records_are_json_and_config_round_trips(self):
        config = SpectralConfig(n_components=3, kmeans=KMeansConfig(random_state=7))
        self.assertEqual(SpectralConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        record = fit_spectral(MOONS, config=config).to_dict()
        self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)
        self.assertEqual(record["kmeans"]["configuration"]["random_state"], 7)

    def test_committed_configuration_loads(self):
        settings = json.loads((ROOT / "configs/spectral_baseline.json").read_text())
        self.assertEqual(SpectralConfig.from_dict(settings["spectral"]), SpectralConfig())
        GraphConfig.from_dict(settings["graph"])

    def test_config_validation(self):
        for kwargs in ({"n_clusters": 1}, {"n_components": 0}, {"n_components": True},
                       {"on_isolated": "drop"}, {"on_zero_row": "keep"},
                       {"n_clusters": 3}):                          # kmeans default has 2 clusters
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                SpectralConfig(**kwargs)
        with self.assertRaises(ValueError):
            SpectralConfig.from_dict({"unknown": 1})
        with self.assertRaises(ValueError):
            fit_spectral(np.zeros((3, 3)))

    def test_experiment_record(self):
        x, _ = make_moons(n_samples=20, noise=0.05, random_state=2)
        with tempfile.TemporaryDirectory() as temporary:
            record = run_spectral_experiment(
                points(x), dataset={"id": "moons-fixture"}, scaling="zscore", kind="fixture",
                graph_config=GraphConfig("knn_rbf", sigma="median_pairwise_distance", n_neighbors=5,
                                         symmetrization="union"),
                project_root=ROOT, output_dir=temporary)
            validate_run_record(record)
            self.assertEqual(load_run(Path(temporary) / record["run_id"] / "record.json"), record)
        self.assertEqual(record["status"], "completed", record["failure_reason"])
        self.assertEqual(record["configuration"]["method"], "spectral_clustering_njw")
        self.assertEqual(record["configuration"]["graph"]["kind"], "knn_rbf")
        self.assertFalse(record["configuration"]["objective"]["optimizes_qaoa_objective"])
        self.assertEqual(record["seeds"]["kmeans_initialization"], 42)
        self.assertIn("graph", record["outputs"])
        self.assertIn("spectral", record["outputs"])
        self.assertEqual(record["resources"]["total"]["shots"], 0)
        self.assertIn("graph", record["timing"]["components_seconds"])


if __name__ == "__main__":
    unittest.main()
