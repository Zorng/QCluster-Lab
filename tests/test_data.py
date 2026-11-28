import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from quantum_clustering.data import FEATURE_NAMES, load_wdbc, select_subset


def record(sample_id="1", label="B", value="1"):
    return [sample_id, label] + [value] * 30


class WDBCTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "wdbc.data"

    def write(self, rows):
        with self.path.open("w", newline="", encoding="utf-8") as target:
            csv.writer(target).writerows(rows)

    def test_load_schema_and_keep_duplicate_features(self):
        self.write([record("001", "B"), record("002", "M")])
        features, labels = load_wdbc(self.path)
        self.assertEqual(features.sample_ids, ("001", "002"))
        self.assertEqual(features.feature_names, FEATURE_NAMES)
        self.assertEqual(features.X.shape, (2, 30))
        self.assertEqual(labels.diagnosis, ("B", "M"))
        self.assertFalse(hasattr(features, "diagnosis"))

    def test_feature_order_and_label_alignment(self):
        self.write([["101", "B", *map(str, range(30))], ["202", "M", *map(str, range(30, 60))]])
        features, labels = load_wdbc(self.path)
        for index, name in [(0, "mean_radius"), (10, "se_radius"),
                            (20, "worst_radius"), (29, "worst_fractal_dimension")]:
            self.assertEqual(features.feature_names[index], name)
            self.assertEqual(features.X[0, index], index)
            self.assertEqual(features.X[1, index], 30 + index)
        reversed_labels = labels.for_ids(("202", "101"))
        self.assertEqual(reversed_labels.diagnosis, ("M", "B"))
        with self.assertRaises(ValueError):
            labels.for_ids(("missing",))

    def test_selection_reproducible_label_independent_and_copy_safe(self):
        rows = [record(str(i), "B" if i % 2 else "M", str(i)) for i in range(1, 11)]
        self.write(rows)
        features, labels = load_wdbc(self.path)
        selected = select_subset(features, 4, 23)
        again = select_subset(features, 4, 23)
        self.assertEqual(selected.sample_ids, again.sample_ids)
        np.testing.assert_array_equal(selected.X, again.X)
        self.assertEqual(labels.for_ids(selected.sample_ids).sample_ids, selected.sample_ids)
        changed = [[r[0], "M" if r[1] == "B" else "B", *r[2:]] for r in rows]
        self.write(changed)
        features2, _ = load_wdbc(self.path)
        selected2 = select_subset(features2, 4, 23)
        self.assertEqual(selected.sample_ids, selected2.sample_ids)
        np.testing.assert_array_equal(selected.X, selected2.X)
        selected.X[0, 0] = -999
        self.assertNotIn(-999, features.X)
        for n, seed in [(0, 1), (11, 1), (True, 1), (2, 1.5)]:
            with self.subTest(n=n, seed=seed), self.assertRaises(ValueError):
                select_subset(features, n, seed)

    def test_reject_invalid_records(self):
        cases = [[], [record()[:-1]], [record("", "B")], [record("1", "?")],
                 [record("1", "B", "")], [record("1", "B", "oops")],
                 [record("1", "B", "nan")], [record("1", "B", "inf")],
                 [record("1"), record("1", "M")]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.write(rows)
                load_wdbc(self.path)


if __name__ == "__main__":
    unittest.main()
