import json
import unittest
import warnings

import numpy as np

from quantum_clustering.data import FeatureData
from quantum_clustering.pca import FittedPCA, fit_pca


def dataset(x, ids=None, names=None):
    x = np.asarray(x)
    return FeatureData(tuple(ids or (f'i{i}' for i in range(len(x)))), tuple(names or ('x', 'y')), x)


class PCATests(unittest.TestCase):
    def test_hand_spectrum_and_covariance_reference(self):
        data = dataset([[2., 0.], [-2., 0.], [0., 1.], [0., -1.]])
        original = data.X.copy()
        fit = fit_pca(data, 1)
        np.testing.assert_allclose(fit.eigenvalues, [8/3, 2/3])
        np.testing.assert_allclose(fit.explained_variance_ratio, [.8, .2])
        cov = np.cov(data.X, rowvar=False, ddof=1)
        eigen, vectors = np.linalg.eigh(cov)
        np.testing.assert_allclose(fit.eigenvalues, eigen[::-1])
        c = np.array(fit.components).T
        np.testing.assert_allclose(c @ c.T, vectors[:, -1:] @ vectors[:, -1:].T, atol=1e-12)
        np.testing.assert_allclose(data.X, original)
        self.assertFalse(fit.boundary_ambiguous)
        self.assertEqual(fit.numerical_rank, 2)

    def test_rotated_shifted_covariance_and_reconstruction(self):
        theta = .37
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        points = np.array([[2., 0.], [-2., 0.], [0., 1.], [0., -1.]]) @ rotation.T + [8., -3.]
        data = dataset(points)
        fit = fit_pca(data, 1)
        values, vectors = np.linalg.eigh(np.cov(points, rowvar=False, ddof=1))
        direction = np.asarray(fit.components).T
        np.testing.assert_allclose(direction @ direction.T, vectors[:, -1:] @ vectors[:, -1:].T, atol=1e-12)
        np.testing.assert_allclose(fit.eigenvalues, values[::-1])
        full = fit_pca(data, 2)
        scores = full.transform(data).X
        np.testing.assert_allclose(scores @ np.asarray(full.components) + np.asarray(full.mean), points, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(scores[0] - scores[1]), np.linalg.norm(points[0] - points[1]))

    def test_held_out_centering_roundtrip_and_copy(self):
        train = dataset([[1., 2.], [3., 4.], [5., 2.]])
        fit = fit_pca(train, 2)
        loaded = FittedPCA.from_dict(json.loads(json.dumps(fit.to_dict())))
        held = dataset([[7., 8.]], ids=('held',))
        expected = (held.X - np.array(fit.mean)) @ np.array(fit.components).T
        scores = loaded.transform(held)
        self.assertEqual(scores.sample_ids, ('held',))
        self.assertEqual(scores.feature_names, ('PC1', 'PC2'))
        np.testing.assert_allclose(scores.X, expected)
        scores.X[0, 0] = 0
        self.assertEqual(held.X[0, 0], 7)
        with self.assertRaises(ValueError): loaded.transform(dataset([[1., 2.]], ids=('h',), names=('y', 'x')))

    def test_rank_degeneracy_and_invalid_data(self):
        rank1 = dataset([[1., 1.], [2., 2.], [3., 3.]])
        with self.assertRaises(ValueError): fit_pca(rank1, 2)
        for k in (True, 0, 3, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError): fit_pca(rank1, k)
        for bad in (dataset([[2., 2.], [2., 2.]]), dataset([[1., np.nan], [2., 1.]]), dataset([[1., 2.]]), dataset([[1e308, 0.], [-1e308, 0.]])):
            with self.subTest(data=bad), self.assertRaises(ValueError): fit_pca(bad, 1)
        symmetric = dataset([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        with self.assertWarns(UserWarning): split = fit_pca(symmetric, 1)
        self.assertTrue(split.boundary_ambiguous)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            whole = fit_pca(symmetric, 2)
        self.assertFalse(whole.boundary_ambiguous)
        v = np.array(whole.components).T
        np.testing.assert_allclose(v @ v.T, np.eye(2), atol=1e-12)

    def test_wide_matrix_obeys_centered_rank(self):
        wide = dataset([[1., 0., 2., 1.], [0., 1., 1., 0.], [-1., -1., -3., -1.]], names=('a', 'b', 'c', 'd'))
        fit = fit_pca(wide, 2)
        self.assertEqual(fit.numerical_rank, 2)
        self.assertEqual(len(fit.singular_values), 3)
        with self.assertRaises(ValueError): fit_pca(wide, 3)

    def test_reject_bad_serialized_state(self):
        fit = fit_pca(dataset([[2., 0.], [-2., 0.], [0., 1.], [0., -1.]]), 1)
        for key, value in [('mean', ['1', '2']), ('components', [[1, 1]]), ('singular_values', [[1], [2]]),
                           ('n_components', True), ('numerical_rank', 1), ('boundary_ambiguous', True)]:
            metadata = fit.to_dict(); metadata[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): FittedPCA.from_dict(metadata)


if __name__ == '__main__': unittest.main()
