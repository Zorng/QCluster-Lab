import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from quantum_clustering.data import EvaluationLabels, FeatureData
from quantum_clustering.run_records import load_run

if find_spec("qiskit") is not None:
    from quantum_clustering.pca_clustering import run_pca_clustering

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(find_spec("qiskit") is None, "install the quantum extra")
class PCAClusteringTests(unittest.TestCase):
    def run_fixture(self, index):
        protocol = json.loads((ROOT / "configs/pca_clustering_comparison.json").read_text(encoding="utf-8"))
        fixture = protocol["fixtures"][index]
        ids = tuple(f"sample-{i}" for i in range(len(fixture["coordinates"])))
        data = FeatureData(ids, ("x", "y"), np.asarray(fixture["coordinates"], dtype=float))
        labels = None if fixture["labels"] is None else EvaluationLabels(ids, tuple(fixture["labels"]))
        with tempfile.TemporaryDirectory() as folder:
            result = run_pca_clustering(data, labels, protocol, dataset={"id": fixture["id"]},
                                        quantum_seeds=fixture["quantum_seeds"], kind="fixture",
                                        project_root=ROOT, output_dir=folder)
            for record in result["records"]:
                self.assertEqual(record, load_run(Path(folder) / record["run_id"] / "record.json"))
        return ids, result

    def test_matched_handoffs_and_sign_invariance(self):
        ids, result = self.run_fixture(0)
        self.assertEqual(len(result["records"]), 6)
        self.assertEqual(len(result["pairs"]), 3)
        attempts = {attempt["representation_id"]: attempt for attempt in result["representation_attempts"]}
        graphs = {}
        for record in result["records"]:
            config = record["configuration"]
            rep = config["representation"]
            meta = rep["input_metadata"]
            attempt = attempts[meta["pca_source_id"]]
            self.assertEqual(record["sample_ids"], list(ids))
            self.assertEqual(record["dataset"]["shape"], [len(ids), 1])
            self.assertEqual(config["evaluation"], result["evaluation"])
            self.assertIsNone(rep["pca_components"])
            self.assertIsNone(rep["scaling"])
            self.assertIsNone(record["outputs"]["representation"]["fit"]["pca"])
            bandwidth = 0.0 if config["graph"] is None else result["bandwidth_seconds"]
            self.assertEqual(record["timing"]["shared_setup_seconds"], attempt["preprocessing_seconds"] + bandwidth)
            self.assertTrue(attempt["sign_check"]["passed"])
            if config["graph"] is not None:
                self.assertEqual(config["graph"], result["graph"])
                graphs.setdefault(attempt["branch"], []).append(record["outputs"]["graph"]["weights"])
        for spectral, qaoa in graphs.values():
            np.testing.assert_array_equal(spectral, qaoa)
        self.assertEqual(result["representation_attempts"][1]["resources"]["shots"], 32768)
        for pair in result["pairs"]:
            self.assertEqual(pair["partition_ari"], 1.0)
            self.assertTrue(pair["same_partition"])
            self.assertAlmostEqual(pair["silhouette_delta"], 0)
            if pair["method"] == "kmeans":
                self.assertIsNone(pair["graph_weight_mae"])
            else:
                self.assertGreaterEqual(pair["graph_weight_mae"], 0)

    def test_unresolved_fit_retains_work_without_downstream_fallback(self):
        with self.assertWarnsRegex(UserWarning, "degenerate or unresolved"):
            _, result = self.run_fixture(1)
        quantum = result["representation_attempts"][1]
        self.assertEqual(quantum["status"], "unresolved")
        self.assertIn("spectrum", quantum["reason"])
        self.assertGreater(quantum["resources"]["shots"], 0)
        self.assertEqual(quantum["downstream_run_ids"], {})
        self.assertEqual(len(result["records"]), 3)
        for pair in result["pairs"]:
            self.assertEqual(pair["quantum_pca_id"], quantum["representation_id"])
            self.assertEqual(pair["quantum_outcome"], "not_attempted")
            self.assertIsNone(pair["quantum_run_id"])
            self.assertIsNone(pair["quantum_silhouette"])
            self.assertEqual(pair["quantum_silhouette_reason"], quantum["reason"])

    def test_failed_downstream_attempts_remain_in_pairs(self):
        with patch("quantum_clustering.kmeans.fit_kmeans", side_effect=RuntimeError("fixture error")):
            _, result = self.run_fixture(0)
        pair = next(row for row in result["pairs"] if row["method"] == "kmeans")
        self.assertEqual((pair["classical_outcome"], pair["quantum_outcome"]), ("failed", "failed"))
        self.assertIsNotNone(pair["quantum_run_id"])
        self.assertIsNone(pair["partition_ari"])
        self.assertIsNone(pair["silhouette_delta"])

