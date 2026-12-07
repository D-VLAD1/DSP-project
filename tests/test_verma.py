import unittest
from unittest.mock import patch

import numpy as np

from run_model import verma
from run_model.train import parse_args


class VermaTests(unittest.TestCase):
    def test_default_and_architecture(self):
        self.assertEqual(parse_args([]).method, 'verma')
        lstm, ann = verma.networks()
        self.assertEqual(lstm.input_shape, (None, None, 20))
        self.assertEqual(ann.input_shape, (None, 4))
        self.assertEqual([layer.units for layer in lstm.layers], [64, 32, 16, 1])
        self.assertEqual([getattr(layer, 'units', None) for layer in ann.layers],
                         [128, 64, None, 16, 1])
        self.assertEqual(ann.layers[2].rate, .2)
        for model in (lstm, ann):
            self.assertEqual(model.layers[-1].activation.__name__, 'sigmoid')

    def test_features(self):
        x = np.sin(2*np.pi*200*np.arange(16000)/8000)
        seq, values = verma.features(x, 8000, 35, 'F')
        self.assertEqual(seq.shape[1], 20)
        self.assertGreater(len(seq), 1)
        self.assertAlmostEqual(values[0], 200, delta=3)
        self.assertAlmostEqual(values[1], 200, delta=10)
        np.testing.assert_array_equal(values[2:], [35, 0])

    def test_scaling_is_train_only(self):
        rows = [(np.ones((n, 20)), np.full(4, n)) for n in (2, 3)]
        scale = verma.Scaling().fit(rows)
        seq, static = scale.transform([(np.full((5, 20), 10), np.full(4, 10))])
        self.assertEqual(seq.shape, (1, 3, 20))
        np.testing.assert_allclose(scale.static.mean_, 2.5)
        np.testing.assert_allclose(static, 15.)
        np.testing.assert_allclose(scale.audio.mean_, 5/6)

    def test_no_group_in_own_stacking_predictions(self):
        groups = np.repeat(np.arange(40), 2)
        def fit(rows, y, seed):
            return set(rows), None, None
        def predict(training, models, rows):
            self.assertTrue(training.isdisjoint(rows))
            return np.full((len(rows), 2), .4)
        with patch.object(verma, 'fit_base', fit), patch.object(verma, 'probabilities', predict):
            scores, folds = verma.stack_inputs(list(groups), groups % 2, groups, 42)
        np.testing.assert_allclose(scores, .4)
        np.testing.assert_array_equal(folds[::2], folds[1::2])
        self.assertEqual(len(set(folds)), 5)
