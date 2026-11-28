import json
import unittest

import numpy as np

from quantum_clustering.data import FeatureData
from quantum_clustering.preprocessing import FittedScaler, fit_scaler


def data(x, ids=('a', 'b', 'c'), names=('x', 'constant', 'y')):
    return FeatureData(ids, names, np.array(x))


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.training = data([[1., 4., 2.], [3., 4., 4.], [5., 4., 6.]])

    def test_zscore_expected_and_held_out(self):
        original = self.training.X.copy()
        fit = fit_scaler(self.training)
        self.assertEqual(fit.fit_sample_ids, ('a', 'b', 'c'))
        self.assertEqual(fit.kept_features, ('x', 'y'))
        self.assertEqual(fit.dropped_features, ('constant',))
        result = fit.transform(self.training)
        np.testing.assert_allclose(result.X, [[-np.sqrt(1.5), -np.sqrt(1.5)], [0, 0], [np.sqrt(1.5), np.sqrt(1.5)]])
        held = data([[7., 99., 8.]], ('held',))
        transformed = fit.transform(held)
        self.assertEqual(transformed.sample_ids, ('held',))
        np.testing.assert_allclose(transformed.X, [[np.sqrt(6), np.sqrt(6)]])
        np.testing.assert_array_equal(self.training.X, original)
        transformed.X[0, 0] = -1
        self.assertEqual(held.X[0, 0], 7)

    def test_range_and_json_round_trip(self):
        fit = fit_scaler(self.training, 'range')
        rebuilt = FittedScaler.from_dict(json.loads(json.dumps(fit.to_dict())))
        self.assertEqual(rebuilt, fit)
        np.testing.assert_allclose(rebuilt.transform(self.training).X, [[-.5, -.5], [0, 0], [.5, .5]])

    def test_reject_bad_inputs_and_schema(self):
        fit = fit_scaler(self.training)
        cases = [data([['1', '4', '2'], ['3', '4', '4'], ['5', '4', '6']]),
                 data([[None, 4, 2], [3, 4, 4], [5, 4, 6]]),
                 data([[np.nan, 4, 2], [3, 4, 4], [5, 4, 6]]),
                 data([[np.inf, 4, 2], [3, 4, 4], [5, 4, 6]]),
                 data([[1, 4, 2], [1, 4, 2], [1, 4, 2]]),
                 data([[1, 4, 2]], ('a', 'b')),
                 data([[1, 4, 2], [3, 4, 4], [5, 4, 6]], ('a', 'a', 'c'))]
        for invalid in cases:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError): fit_scaler(invalid)
        with self.assertRaises(ValueError): fit.transform(data(self.training.X, names=('y', 'constant', 'x')))
        with self.assertRaises(ValueError): fit_scaler(self.training, 'other')
        metadata = fit.to_dict(); metadata['scale'][0] = 0
        with self.assertRaises(ValueError): FittedScaler.from_dict(metadata)
        for invalid in ([['1'], ['2']], ['1', '2']):
            metadata = fit.to_dict(); metadata['center'] = invalid
            with self.assertRaises(ValueError): FittedScaler.from_dict(metadata)
        tiny = fit_scaler(data([[0.], [1e-100]], ('a', 'b'), ('tiny',)))
        with self.assertRaises(ValueError): tiny.transform(data([[1e308]], ('h',), ('tiny',)))


if __name__ == '__main__': unittest.main()
