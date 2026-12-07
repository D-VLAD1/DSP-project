import unittest

import numpy as np

from run_model.acoustic import features, periodicity
from run_model.evaluate import folds, select


class AcousticTests(unittest.TestCase):
    def test_tone(self):
        wave = np.sin(2*np.pi*200*np.arange(8000)/8000)
        pitch, strength = periodicity(wave[:480][None, :], 8000)
        self.assertAlmostEqual(pitch[0], 200, delta=1)
        self.assertGreater(strength[0], .99)
        x = features(wave, 8000)
        self.assertEqual(x.shape, (91,))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x, features(2*wave, 8000))
        with self.assertRaises(ValueError):
            features(np.zeros_like(wave), 8000)

    def test_grouped_nested_validation(self):
        groups = np.repeat(np.arange(80), 2)
        y = groups % 2
        x = np.random.default_rng(42).normal(size=(len(y), 91))
        seen = np.zeros(len(y), int)
        for a, b in folds(y, groups, 42):
            self.assertFalse(set(groups[a]) & set(groups[b]))
            seen[b] += 1
        np.testing.assert_array_equal(seen, np.ones(len(y)))
        model, threshold = select(x[a], y[a], groups[a])
        self.assertTrue(0 < threshold < 1)
        np.testing.assert_allclose(model[0].quantiles_[0], x[a].min(0))
        np.testing.assert_allclose(model[0].quantiles_[-1], x[a].max(0))
