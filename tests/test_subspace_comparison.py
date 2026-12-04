"""Subspace agreement between classical and measured PCA fits (#78)."""

import unittest

import numpy as np

from quantum_clustering.data import FeatureData
from quantum_clustering.full_pca_experiment import captured_variance, compare_subspaces, fit_axes


def population(seed=0, n=60, d=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * np.array([5, 3, 1, 0.5, 0.2, 0.1])
    return FeatureData(tuple(str(i) for i in range(n)), tuple(f"f{i}" for i in range(d)), x)


class SubspaceComparison(unittest.TestCase):
    def test_identical_subspaces_agree_fully_whatever_the_axes(self):
        data = population()
        basis = np.eye(6)[:, :2]
        rng = np.random.default_rng(1)
        rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        flipped = basis @ rotation @ np.diag([-1, 1])            # rotated, reordered and sign-flipped
        result = compare_subspaces(data, basis, flipped)
        self.assertAlmostEqual(result["subspace_agreement"], 1.0)
        self.assertAlmostEqual(result["projector_distance"], 0.0)
        np.testing.assert_allclose(result["principal_angles_radians"], [0, 0], atol=1e-7)

    def test_orthogonal_subspaces_do_not_agree(self):
        result = compare_subspaces(population(), np.eye(6)[:, :2], np.eye(6)[:, 2:4])
        self.assertAlmostEqual(result["subspace_agreement"], 0.0)
        self.assertAlmostEqual(result["projector_distance"], 2.0)

    def test_measures_are_invariant_to_any_basis_of_either_subspace(self):
        data = population(3)
        rng = np.random.default_rng(4)
        v, w = np.linalg.qr(rng.normal(size=(6, 3)))[0], np.linalg.qr(rng.normal(size=(6, 3)))[0]
        base = compare_subspaces(data, v, w)
        r = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        moved = compare_subspaces(data, v @ r, -w[:, ::-1])
        self.assertAlmostEqual(base["subspace_agreement"], moved["subspace_agreement"])
        self.assertAlmostEqual(base["projector_distance"], moved["projector_distance"])
        self.assertAlmostEqual(base["captured_variance"]["quantum"], moved["captured_variance"]["quantum"])

    def test_captured_variance_of_the_leading_axes(self):
        data = population(5, n=4000)
        self.assertGreater(captured_variance(data, np.eye(6)[:, :2]), 0.9)
        self.assertLess(captured_variance(data, np.eye(6)[:, 4:6]), 0.01)

    def test_fit_axes_reads_both_record_shapes(self):
        classical = {"branch": "classical", "fit": {"components": [[1, 0, 0], [0, 1, 0]]}}
        quantum = {"branch": "quantum", "fit": {"axis": [[1, 0], [0, 1], [0, 0]]}}
        np.testing.assert_array_equal(fit_axes(classical), fit_axes(quantum))
        self.assertIsNone(fit_axes({"branch": "quantum", "fit": {"axis": None}}))

    def test_mismatched_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            compare_subspaces(population(), np.eye(6)[:, :2], np.eye(6)[:, :3])


if __name__ == "__main__":
    unittest.main()
