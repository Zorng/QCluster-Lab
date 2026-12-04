import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import adjusted_rand_score

from quantum_clustering.data import FeatureData
from quantum_clustering.evaluation import EvaluationSpace
from quantum_clustering.full_pca_clustering import CONFIG, _cluster_fit, _fit_representation, fit_full_representation
from quantum_clustering.full_pca_experiment import prepare_full_pca
from quantum_clustering.graphs import GraphConfig
from quantum_clustering.interfaces import OptimizationBudget
from quantum_clustering.kmeans import KMeansConfig
from quantum_clustering.optimizers import OptimizerConfig
from quantum_clustering.pca_clustering import check_projection_rotation, run_projection_clustering
from quantum_clustering.qaoa import QAOAConfig

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
POINTS = FeatureData(("a", "b", "c", "d"), ("x", "y"), np.array([[-3, 0], [-2.5, 0.1], [3, -0.1], [4, 0.2]]))


class FullPcaClusteringTests(unittest.TestCase):
    def test_orthonormal_rotation_preserves_geometry_and_fixture_partitions(self):
        rotation = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2)
        graph = GraphConfig(kind="full_rbf", sigma=1.5)
        self.assertTrue(check_projection_rotation(POINTS, rotation, graph)["passed"])
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            check_projection_rotation(POINTS, 2 * rotation, graph)
        rotated = FeatureData(POINTS.sample_ids, POINTS.feature_names, POINTS.X @ rotation)
        scaled, scaler, _ = prepare_full_pca(POINTS, "zscore")
        with tempfile.TemporaryDirectory() as folder:
            common = dict(dataset={"id": "fixture"}, evaluation_space=EvaluationSpace(scaled, scaler),
                          project_root=ROOT, output_dir=folder, kind="fixture")
            options = dict(kmeans=KMeansConfig(n_threads=1, random_state=6101), qaoa=QAOAConfig(final_shots=1024),
                           optimizer=OptimizerConfig("cobyla", settings={"max_evaluations": 30}),
                           budget=OptimizationBudget(30, 0), initial_parameters=[0.2, 0.2], graph_config=graph)
            left = run_projection_clustering(POINTS, **options, options=common)
            right = run_projection_clustering(rotated, **options, options=common)
        for method in left:
            with self.subTest(method=method):
                first, second = left[method], right[method]
                self.assertTrue(first["validity"]["valid"], first["failure_reason"])
                self.assertTrue(second["validity"]["valid"], second["failure_reason"])
                self.assertEqual(adjusted_rand_score(first["outputs"]["solver"]["labels"],
                                                    second["outputs"]["solver"]["labels"]), 1.)
                self.assertEqual(first["metrics"]["silhouette"], second["metrics"]["silhouette"])

    def test_unresolved_fit_keeps_spent_measurements_and_skips_all_solvers(self):
        scaled, scaler, _ = prepare_full_pca(POINTS, "zscore")
        measured = {"status": "failed", "reason": "unresolved reconstructed subspace boundary", "scores": None,
                    "diagnostics": {"timing_seconds": {"discovery_seconds": 0.1}},
                    "resources": {"discovery_shots": 512, "tomography_shots": 0, "tomography_settings": 0}}
        with patch("quantum_clustering.full_pca_clustering.fit_full_quantum_pca", return_value=measured):
            fit, projection = _fit_representation(scaled, 2, PROTOCOL["quantum_pca"], 7)
        self.assertIsNone(projection)
        self.assertEqual(fit["status"], "unresolved")
        self.assertEqual(fit["resources"]["discovery_shots"], 512)
        subjects = {4801: (EvaluationSpace(scaled, scaler), list(range(4)), GraphConfig(sigma=1.5))}
        with patch("quantum_clustering.full_pca_clustering.run_projection_clustering") as cluster:
            rows, _ = _cluster_fit(fit, projection, dataset={"id": "fixture"}, subjects=subjects, labels=None,
                                   scaler=scaler, options=[{}, {}], config=PROTOCOL, root=ROOT, output=ROOT,
                                   provenance={"study_id": "fixture"})
        cluster.assert_not_called()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["status"] == "skipped" and row["run_id"] is None and row["reason"] == fit["reason"]
                            for row in rows))

    def test_public_fit_entry_point_is_the_study_fit_without_fallback(self):
        scaled, _, _ = prepare_full_pca(POINTS, "zscore")
        classical, projection = fit_full_representation(scaled, 2)
        self.assertEqual((classical["branch"], classical["status"]), ("classical", "completed"))
        self.assertEqual(projection.sample_ids, scaled.sample_ids)                 # full population, same order
        measured = {"status": "failed", "reason": "unresolved reconstructed subspace boundary", "scores": None,
                    "diagnostics": {"timing_seconds": {}}, "resources": {"discovery_shots": 64}}
        with patch("quantum_clustering.full_pca_clustering.fit_full_quantum_pca", return_value=measured):
            quantum, projection = fit_full_representation(scaled, 2, PROTOCOL["quantum_pca"], 7)
        self.assertEqual((quantum["branch"], quantum["status"], projection), ("quantum", "unresolved", None))

    def test_quantum_fit_rejects_score_rows_in_the_wrong_order(self):
        scaled, _, _ = prepare_full_pca(POINTS, "zscore")
        measured = {"status": "completed", "sample_ids": list(reversed(scaled.sample_ids)),
                    "feature_names": list(scaled.feature_names), "scores": scaled.X.tolist(),
                    "diagnostics": {"timing_seconds": {}}, "resources": {"discovery_shots": 32}}
        with patch("quantum_clustering.full_pca_clustering.fit_full_quantum_pca", return_value=measured):
            fit, projection = _fit_representation(scaled, 2, PROTOCOL["quantum_pca"], 7)
        self.assertIsNone(projection)
        self.assertEqual(fit["status"], "failed")
        self.assertIn("row order", fit["reason"])
