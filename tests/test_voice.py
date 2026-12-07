import pickle
import unittest

import numpy as np
from scipy.optimize import check_grad

from run_model.chen import mfcc, split
from run_model.network import VoiceDNN, autoencoder_loss, classification_loss
from run_model.train import parse_args


class VoiceTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(parse_args([]).repeats, 1)
        self.assertEqual(parse_args(['--repeats', '10']).repeats, 10)

    def test_mfcc(self):
        t = np.arange(8000) / 8000
        features = mfcc(np.sin(2*np.pi*200*t), 8000)
        self.assertEqual(features.shape[1], 12)
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(features, mfcc(2*np.sin(2*np.pi*200*t), 8000))
        with self.assertRaises(ValueError):
            mfcc(np.zeros(8000), 8000)

    def test_group_split(self):
        groups = np.repeat(np.arange(40), 2)
        train, test = split(groups, groups % 2)
        self.assertFalse(set(groups[train]) & set(groups[test]))
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(groups)))
        self.assertEqual(len(test), 24)

    def test_autoencoder_gradient(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(8, 3))
        theta = rng.normal(scale=.2, size=3*4+4+4*3+3)
        objective = lambda p: autoencoder_loss(p, x, 4)
        self.assertLess(check_grad(lambda p: objective(p)[0], lambda p: objective(p)[1], theta), 1e-5)

    def test_classifier_gradient(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(8, 3))
        y = np.arange(8) % 2
        weights = np.full(8, 1/8)
        shapes = [(3, 4), (4,), (4, 2), (2,), (2, 2), (2,)]
        theta = rng.normal(scale=.2, size=sum(np.prod(s) for s in shapes))
        objective = lambda p: classification_loss(p, x, y, weights, shapes)
        self.assertLess(check_grad(lambda p: objective(p)[0], lambda p: objective(p)[1], theta), 1e-5)

    def test_classifier_learns_and_roundtrips(self):
        rng = np.random.default_rng(4)
        y = np.repeat([0, 1], 30)
        x = rng.normal(scale=.25, size=(60, 12)) + y[:, None] * 2
        model = VoiceDNN(pretrain_iterations=50, iterations=100).fit(x, y)
        probs = model.predict_proba(x)
        np.testing.assert_allclose(probs.sum(axis=1), 1.)
        self.assertGreater((model.predict(x) == y).mean(), .95)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(probs, restored.predict_proba(x))


if __name__ == '__main__':
    unittest.main()
