import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from quantum_clustering.data import FEATURE_NAMES, FeatureData, select_features
from quantum_clustering.full_pca_clustering import CONFIG, run_full_pca_clustering_study
from quantum_clustering.full_pca_experiment import (feature_panel_details, fit_full_quantum_pca, prepare_full_pca,
                                                     run_comparison, validate_paired_components)
from quantum_clustering.pca import fit_pca


ROOT = Path(__file__).resolve().parents[1]
TWO = ["mean_texture", "mean_radius"]
MEASUREMENT = {"phase_bits": 8, "discovery_shots": 8192, "tomography_shots_per_basis": 2048}


class FeatureSelectionTests(unittest.TestCase):
    def setUp(self):
        self.data = FeatureData(("row-b", "row-a", "row-c"), ("radius", "constant", "texture"),
                                np.array([[1., 7., 0.], [2., 7., 1.], [5., 7., -1.]]))

    def test_selection_uses_source_order_and_keeps_all_rows(self):
        self.assertIs(select_features(self.data), self.data)
        self.assertIs(select_features(self.data, ["texture", "constant", "radius"]), self.data)
        selected = select_features(self.data, ["texture", "radius"])
        self.assertEqual(selected.sample_ids, self.data.sample_ids)
        self.assertEqual(selected.feature_names, ("radius", "texture"))
        np.testing.assert_array_equal(selected.X, self.data.X[:, [0, 2]])
        self.assertFalse(np.shares_memory(selected.X, self.data.X))

    def test_invalid_feature_names_are_rejected(self):
        for names, message in (([], "at least one"), (["radius", "radius"], "duplicate"),
                               (["diagnosis"], "unknown"), ("radius", "by name"), ([1], "strings")):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, message):
                select_features(self.data, names)

    def test_validation_uses_effective_features_after_constant_drop(self):
        selected = select_features(self.data, ["texture", "constant", "radius"])
        scaled, scaler, _ = prepare_full_pca(selected, "zscore")
        self.assertEqual(scaled.feature_names, ("radius", "texture"))
        details = feature_panel_details(scaler, MEASUREMENT)
        self.assertEqual(details["requested_feature_count"], 3)
        self.assertEqual(details["effective_feature_count"], 2)
        self.assertEqual(details["dropped_feature_names"], ["constant"])
        for components in ([2], [], [1, 1], [True]):
            with self.subTest(components=components), self.assertRaisesRegex(ValueError, "2 effective features"):
                validate_paired_components(scaled, components)
        validate_paired_components(scaled, [1])
        self.assertEqual(fit_pca(scaled, 1).transform(scaled).X.shape, (3, 1))

    def test_three_selected_real_columns_use_padding(self):
        x = np.array([[3, 1, 0], [-3, -1, 0], [0, 2, 1], [0, -2, -1], [0, 0, 1], [0, 0, -1]], float)
        data = FeatureData(tuple(map(str, range(6))), ("a", "b", "c", "omitted"), np.c_[x, np.arange(6)])
        selected = select_features(data, ["c", "a", "b"])
        scaled, scaler, _ = prepare_full_pca(selected, "zscore")
        config = {**MEASUREMENT, "phase_bits": 9, "discovery_shots": 100000, "tomography_shots_per_basis": 8000}
        panel = feature_panel_details(scaler, config)
        self.assertEqual(panel["covariance_shape"], [3, 3])
        self.assertEqual(panel["padded_shape"], [4, 4])
        self.assertEqual(panel["feature_register_qubits"], 2)
        self.assertEqual(panel["planned_tomography_settings"], 9)
        fit = fit_full_quantum_pca(scaled, 1, config, 4)
        self.assertEqual(fit["status"], "completed", fit["reason"])
        self.assertEqual(fit["sample_ids"], list(data.sample_ids))
        self.assertEqual(fit["feature_names"], ["a", "b", "c"])
        self.assertEqual(fit["resources"]["tomography_shots"], panel["planned_tomography_shots"])
        classical = np.asarray(fit_pca(scaled, 1).components).T
        measured = np.asarray(fit["axis"])
        self.assertLess(np.linalg.norm(classical @ classical.T - measured @ measured.T), .2)

    def test_resource_estimates_for_example_panel_widths(self):
        rng = np.random.default_rng(10)
        data = FeatureData(tuple(map(str, range(40))), FEATURE_NAMES, rng.normal(size=(40, 30)))
        for width, padded, qubits, settings in ((4, 4, 2, 9), (8, 8, 3, 27), (16, 16, 4, 81), (30, 32, 5, 243)):
            with self.subTest(width=width):
                panel = select_features(data, FEATURE_NAMES[:width])
                _, scaler, _ = prepare_full_pca(panel, "zscore")
                details = feature_panel_details(scaler, MEASUREMENT)
                self.assertEqual(details["covariance_shape"], [width, width])
                self.assertEqual(details["padded_shape"], [padded, padded])
                self.assertEqual(details["feature_register_qubits"], qubits)
                self.assertEqual(details["planned_tomography_settings"], settings)
                self.assertEqual(details["planned_total_shots"], 8192 + settings * 2048)


class SelectedFeatureStudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "fixture.data"
        rng = np.random.default_rng(71)
        values = rng.normal(size=(569, 30))
        values[:, 1] = .6 * values[:, 0] + .8 * values[:, 1]
        with self.data.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for index, row in enumerate(values):
                writer.writerow([index + 1000, "B" if row[0] > 0 else "M", *row])
        self.protocol = json.loads((ROOT / CONFIG).read_bytes())
        self.protocol["dataset"].update(path=self.data.name, sha256=sha256(self.data.read_bytes()).hexdigest(),
                                        subset_size=4, subset_seeds=[4801, 4802])
        self.protocol["components"] = [1]
        self.protocol["quantum_pca"].update(MEASUREMENT, seeds=[7, 42])
        self.protocol["qaoa"]["circuit"]["final_shots"] = 128
        self.protocol["qaoa"]["optimizer"]["settings"]["max_evaluations"] = 12
        self.protocol["qaoa"]["budget"]["max_objective_evaluations"] = 12

    def test_comparison_records_selected_input_and_actual_resources(self):
        config = {**MEASUREMENT, "feature_names": TWO, "scaling": "zscore", "data_path": str(self.data),
                  "components": [1], "seeds": [7]}
        output = self.root / "comparison"
        result = run_comparison(config, output)
        self.assertEqual(config["feature_names"], TWO)
        self.assertEqual(result["configuration"]["feature_names"], list(FEATURE_NAMES[:2]))
        self.assertEqual(result["fit_input"]["shape"], [569, 2])
        self.assertEqual(result["feature_panel"]["planned_total_shots"], 8192 + 3 * 2048)
        measured = result["runs"][0]["quantum"]
        self.assertEqual(measured["status"], "completed", measured["reason"])
        resources = measured["resources"]
        self.assertEqual(resources["tomography_accepted_shots"] + resources["tomography_rejected_shots"],
                         resources["tomography_shots"])
        self.assertGreater(result["runs"][0]["metrics"]["quantum_captured_variance"], .75)
        with self.assertRaises(FileExistsError):
            run_comparison(config, output)

    def test_comparison_rejects_invalid_retained_count_before_sampling(self):
        config = {**MEASUREMENT, "feature_names": TWO, "scaling": "zscore", "data_path": str(self.data),
                  "components": [2], "seeds": [7]}
        with patch("quantum_clustering.full_pca_experiment.fit_full_quantum_pca") as measured:
            with self.assertRaisesRegex(ValueError, "2 effective features"):
                run_comparison(config, self.root / "invalid")
        measured.assert_not_called()
        self.assertFalse((self.root / "invalid").exists())

    def test_selected_feature_study_keeps_original_scoring_space_and_pairs(self):
        output, study = run_full_pca_clustering_study(self.root, feature_names=TWO, config=self.protocol)
        self.assertEqual(output.parent.name, "selected_feature_pca_clustering")
        self.assertEqual(study["kind"], "selected_feature_pca_clustering")
        self.assertNotIn("feature_names", self.protocol)
        saved_config = (output / "config.json").read_bytes()
        self.assertEqual(json.loads(saved_config)["feature_names"], list(FEATURE_NAMES[:2]))
        self.assertEqual(study["configuration_sha256"], sha256(saved_config).hexdigest())
        self.assertEqual(study["fit_input"]["shape"], [569, 2])
        self.assertEqual(study["dataset"]["scaled"]["shape"], [569, 30])
        self.assertNotEqual(study["scaled_input_sha256"], study["evaluation_input_sha256"])
        self.assertEqual(study["accounting"]["pca_shots_recorded"], 2 * (8192 + 3 * 2048))
        self.assertTrue(study["rotation_checks_passed"])
        self.assertEqual([row["status"] for row in study["fit_records"]], ["completed"] * 3)
        with (output / "pairs.csv").open(newline="", encoding="utf-8") as handle:
            pairs = list(csv.DictReader(handle))
        self.assertEqual(len(pairs), 24)
        self.assertEqual({row["components"] for row in pairs}, {"1"})
        fingerprints = {}
        for item in study["run_records"]:
            record = json.loads((output / item["path"]).read_bytes())
            evaluation = record["configuration"]["evaluation"]["identity"]
            sample_ids = tuple(evaluation["sample_ids"])
            self.assertEqual(len(evaluation["feature_names"]), 30)
            fingerprints.setdefault(sample_ids, set()).add(evaluation["input_sha256"])
        self.assertEqual([len(items) for items in fingerprints.values()], [1, 1])

    def test_unresolved_fit_spends_discovery_shots_and_skips_solvers(self):
        self.protocol["quantum_pca"]["discovery_shots"] = 1
        output, study = run_full_pca_clustering_study(self.root, feature_names=TWO, config=self.protocol)
        self.assertEqual(study["attempt_counts"]["skipped"], 24)
        self.assertEqual(study["accounting"]["pca_shots_recorded"], 2)
        for row in study["fit_records"][1:]:
            fit = json.loads((output / row["record_path"]).read_bytes())
            self.assertEqual(fit["status"], "unresolved")
            self.assertIn("insufficient resolved phase peaks", fit["reason"])
            self.assertEqual(fit["resources"]["discovery_shots"], 1)
            self.assertEqual(fit["downstream_run_ids"], [])


if __name__ == "__main__":
    unittest.main()
