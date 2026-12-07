import unittest
from unittest.mock import patch

import numpy as np

from run_model import verma
from run_model.train import parse_args


class VermaTests(unittest.TestCase):
    def test_default_and_architecture(self):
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
        def fit(rows, y, seed, weighted=False):
            return set(rows), None, None
        def predict(training, models, rows):
            self.assertTrue(training.isdisjoint(rows))
            return np.full((len(rows), 2), .4)
        with patch.object(verma, 'fit_base', fit), patch.object(verma, 'probabilities', predict):
            scores, folds = verma.stack_inputs(list(groups), groups % 2, groups, 42)
        np.testing.assert_allclose(scores, .4)
        np.testing.assert_array_equal(folds[::2], folds[1::2])
        self.assertEqual(len(set(folds)), 5)


    def test_even_folds_preserve_ids_and_class_counts(self):
        groups = np.r_[np.arange(143), 41, 42]
        y = (groups >= 40).astype(int)
        seen = np.zeros(len(y), int)
        for a, b in verma.even_folds(y, groups, 42):
            self.assertFalse(set(groups[a]) & set(groups[b]))
            np.testing.assert_array_equal(np.bincount(y[b]), [8, 21])
            seen[b] += 1
        np.testing.assert_array_equal(seen, np.ones(len(y)))

    def test_weights_balance_training_loss(self):
        for counts in ((40, 105), (32, 84), (31, 85)):
            weights = verma.class_weights(np.repeat([0, 1], counts))
            for i, count in enumerate(counts):
                self.assertAlmostEqual(count * weights[i], sum(counts)/2)
        with self.assertRaises(ValueError):
            verma.class_weights(np.zeros(8, dtype=int))

    def test_variants_keep_original_outputs(self):
        self.assertEqual(parse_args([]).variant, 'weighted')
        self.assertEqual(parse_args([]).output.name, 'verma-weighted')
        self.assertEqual(parse_args(['--variant', 'paper']).output.name, 'verma')
        for variant in ('even', 'weighted'):
            args = parse_args(['--variant', variant])
            self.assertEqual(args.output.name, 'verma-' + variant)


    def test_dropout_graph_failure_restarts_ann(self):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(42)
        _, ann = verma.networks()
        initial = ann.get_weights()
        original_fit = ann.fit
        rng = np.random.default_rng(42)
        x = rng.normal(size=(41, 4)).astype(np.float32)
        y = np.arange(41) % 2

        def fit(*args, **kwargs):
            if not ann.run_eagerly:
                # Simulate failure after updating weights during training.
                ann.set_weights([np.zeros_like(w) for w in initial])
                raise tf.errors.InvalidArgumentError(
                    None, None, 'dropout/SelectV2: condition [0], then [32,64]')
            for actual, expected in zip(ann.get_weights(), initial):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(int(ann.optimizer.iterations.numpy()), 0)
            return original_fit(*args, **kwargs)

        with patch.object(ann, 'fit', side_effect=fit):
            history = verma.fit_network(ann, 'ann', x, y, 2, verma.class_weights(y), 42)
        self.assertTrue(ann.run_eagerly)
        self.assertTrue(np.isfinite(history['loss']).all())

    def test_unrelated_tensorflow_error_is_not_hidden(self):
        import tensorflow as tf
        _, ann = verma.networks()
        with patch.object(ann, 'fit', side_effect=tf.errors.InvalidArgumentError(
                None, None, 'Unrelated shape failure')):
            with self.assertRaises(tf.errors.InvalidArgumentError):
                verma.fit_network(ann, 'ann', np.zeros((2, 4)), np.array([0, 1]), 1, None, 42)


    def test_default_evaluation(self):
        from run_model import evaluate
        with patch('sys.argv', ['evaluate']), patch.object(evaluate, 'evaluate_verma') as run:
            evaluate.main()
        _, path, variant, train_only = run.call_args.args
        self.assertEqual(path.as_posix(), 'artifacts/verma-weighted/nested.csv')
        self.assertEqual(variant, 'weighted')
        self.assertFalse(train_only)

    def test_default_training(self):
        from run_model import train
        with patch('sys.argv', ['train']), patch.object(verma, 'train') as run:
            train.main()
        _, path, variant = run.call_args.args
        self.assertEqual(path.as_posix(), 'artifacts/verma-weighted')
        self.assertEqual(variant, 'weighted')
