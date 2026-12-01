import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from quantum_clustering.comparison import (
    comparison_rows, load_comparison_config, method_summary, qaoa_objective_gap, run_comparison,
    settings_from_config,
)
from quantum_clustering.data import EvaluationLabels, FeatureData
from quantum_clustering.run_records import load_run, method_of, summary_rows, validate_run_record

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_comparison_config(ROOT / "configs/end_to_end_comparison.json")


def small_config():
    config = copy.deepcopy(CONFIG)
    config["dataset"] = {"id": "two-blobs-fixture", "sha256": None}
    config["subsets"] = {"n_samples": 6, "seeds": [0, 1]}
    config["qaoa"].update(p=1, final_shots=128, initial_parameters=[0.2, 0.2],
                          optimizer={"method": "cobyla", "settings": {"max_evaluations": 20}, "seed": 42},
                          budget={"max_objective_evaluations": 20, "max_shots": 0})
    return config


def blobs(n_per_group=5, seed=0):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(0, 0.3, (n_per_group, 3)), rng.normal(3, 0.3, (n_per_group, 3))])
    ids = tuple(f"s{i}" for i in range(len(x)))
    return (FeatureData(ids, ("a", "b", "c"), x),
            EvaluationLabels(ids, ("B",) * n_per_group + ("M",) * n_per_group))


class SettingsTests(unittest.TestCase):
    def test_shipped_configuration_is_valid(self):
        settings = settings_from_config(CONFIG)
        self.assertEqual(settings.methods, ("kmeans", "spectral", "qaoa"))
        self.assertLessEqual(settings.n_samples, 20)
        self.assertEqual(len(settings.initial_parameters), 2 * settings.qaoa.p)

    def test_rejects_bad_settings_before_running(self):
        changes = [
            lambda c: c["subsets"].update(n_samples=21),
            lambda c: c["subsets"].update(seeds=[1, 1]),
            lambda c: c.update(methods=["kmeans", "dbscan"]),
            lambda c: c["qaoa"].update(initial_parameters=[0.2]),
            lambda c: c["evaluation"].update(fit_population="selected_rows"),
            lambda c: c.update(config_version=2),
        ]
        for change in changes:
            config = small_config()
            change(config)
            with self.assertRaises(ValueError):
                settings_from_config(config)

    def test_qaoa_limit_only_applies_when_qaoa_runs(self):
        config = small_config()
        config["subsets"]["n_samples"] = 40
        config["methods"] = ["kmeans", "spectral"]
        self.assertEqual(settings_from_config(config).n_samples, 40)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.labels = blobs()
        cls.settings = settings_from_config(small_config())
        cls.directory = tempfile.TemporaryDirectory()
        cls.records = run_comparison(cls.features, cls.labels, cls.settings, source_sha256=None,
                                     project_root=ROOT, output_dir=cls.directory.name, kind="fixture")
        cls.rows = comparison_rows(cls.records)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_every_method_on_every_subset_is_saved(self):
        self.assertEqual(len(self.records), 2 * 3)
        for record in self.records:
            validate_run_record(record)
            saved = Path(self.directory.name) / record["run_id"] / "record.json"
            self.assertEqual(load_run(saved), record)
        self.assertEqual(sorted((r["subset_seed"], r["method"]) for r in self.rows),
                         sorted((s, m) for s in (0, 1) for m in ("kmeans", "spectral", "qaoa")))

    def test_methods_share_subset_and_representation(self):
        for seed in (0, 1):
            group = [r for r in self.records if r["dataset"]["selection"]["seed"] == seed]
            self.assertEqual(len({tuple(r["sample_ids"]) for r in group}), 1)
            self.assertEqual(len({json.dumps(r["configuration"]["representation"], sort_keys=True)
                                  for r in group}), 1)
            self.assertEqual(len({json.dumps(r["outputs"]["representation"], sort_keys=True)
                                  for r in group}), 1)
            self.assertEqual(len({json.dumps(r["configuration"]["evaluation"], sort_keys=True)
                                  for r in group}), 1)

    def test_labels_only_reach_evaluation(self):
        for record in self.records:
            self.assertFalse(record["dataset"]["selection"]["labels_used"])
            text = json.dumps(record["configuration"])
            self.assertNotIn('"M"', text)
            self.assertNotIn('"B"', text)
            self.assertIsNotNone(record["outputs"]["evaluation"]["reference_labels"])
            space = record["configuration"]["evaluation"]
            self.assertEqual(len(space["scaler"]["fit_sample_ids"]), 10)    # fitted on the full table
            self.assertEqual(space["identity"]["shape"][0], 6)               # scored on the subset

    def test_rows_keep_reasons_and_qaoa_gap(self):
        qaoa = [r for r in self.rows if r["method"] == "qaoa"]
        for row in qaoa:
            self.assertIsNotNone(row["qaoa_exact_best_cost"])
            self.assertGreaterEqual(row["qaoa_gap"], -1e-9)
            self.assertGreater(row["circuit_executions"], 0)
        for row in self.rows:
            if row["ari"] is None:
                self.assertIsNotNone(row["ari_reason"])
        classical = [r for r in self.rows if r["method"] != "qaoa"]
        self.assertTrue(all(r["shots"] == 0 and r["qaoa_gap"] is None for r in classical))

    def test_summary_counts_and_medians(self):
        summary = {s["method"]: s for s in method_summary(self.rows)}
        self.assertEqual(set(summary), {"kmeans", "spectral", "qaoa"})
        for s in summary.values():
            self.assertEqual(s["attempts"], 2)
            self.assertEqual(s["valid"] + s["invalid"] + s["failed"], 2)
        self.assertGreater(summary["qaoa"]["shots_total"], 0)

    def test_method_is_one_shared_mapping(self):
        rows = {r["run_id"]: r for r in summary_rows(self.records)}
        for record, row in zip(self.records, comparison_rows(self.records)):
            self.assertEqual(method_of(record), row["method"])
            self.assertEqual(rows[record["run_id"]]["method"], row["method"])
        self.assertEqual({row["method"] for row in self.rows}, {"kmeans", "spectral", "qaoa"})
        self.assertEqual(method_of({"kind": "fixture", "configuration": {}}), "fixture")

    def test_checksum_mismatch_is_rejected(self):
        settings = settings_from_config({**small_config(), "dataset": {"id": "x", "sha256": "0" * 64}})
        with self.assertRaisesRegex(ValueError, "checksum"):
            run_comparison(self.features, self.labels, settings, source_sha256="1" * 64,
                           project_root=ROOT, output_dir=self.directory.name, kind="fixture")


class SummaryTests(unittest.TestCase):
    def test_unavailable_values_are_not_counted_as_zero(self):
        base = {"status": "completed", "valid": True, "end_to_end_seconds": 1.0, "circuit_executions": 0,
                "shots": 0}
        rows = [{**base, "method": "m", "silhouette": 0.5, "ari": None},
                {**base, "method": "m", "silhouette": None, "ari": 0.0},
                {**base, "method": "m", "silhouette": 0.1, "ari": None, "valid": False}]
        (summary,) = method_summary(rows)
        self.assertEqual((summary["silhouette_n"], summary["ari_n"]), (2, 1))
        self.assertAlmostEqual(summary["silhouette_median"], 0.3)
        self.assertEqual(summary["ari_median"], 0.0)
        self.assertEqual((summary["valid"], summary["invalid"]), (2, 1))

    def test_gap_needs_a_partition(self):
        record = {"outputs": {"graph": None, "solver": {"labels": None}}, "configuration": {"qaoa": {"penalty": 1}}}
        self.assertEqual(qaoa_objective_gap(record)["reason"], "no_graph_or_partition")


if __name__ == "__main__":
    unittest.main()
