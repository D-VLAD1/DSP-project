import pickle
import unittest
from contextlib import redirect_stderr
from io import StringIO

import numpy as np

from run_model.network import fit_svm, predict, schedule
from run_model.peng import LLTSA, balanced, spectrum, split, vote, windows
from run_model.train import parse_args


class VoiceTests(unittest.TestCase):
    def test_training_defaults(self):
        self.assertEqual(parse_args([]), parse_args(['--paper', '--repeats', '1']))
        self.assertTrue(parse_args([]).paper)
        self.assertEqual(parse_args([]).repeats, 1)
        self.assertEqual(parse_args(['--repeats', '10']).repeats, 10)
        grouped = parse_args(['--grouped'])
        self.assertFalse(grouped.paper)
        self.assertEqual(grouped.repeats, 1)
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(['--paper', '--grouped'])
            with self.assertRaises(SystemExit):
                parse_args(['--repeats', '0'])

    def test_frames(self):
        x = np.arange(38080, dtype=float)
        w = windows(x, 8000)
        self.assertEqual(w.shape, (8, 8192))
        self.assertEqual(w[0, 0], 1200)
        np.testing.assert_array_equal(w[0, 4096:], w[1, :4096])
        mel = spectrum(np.sin(2*np.pi*200*w[0]/8000))
        self.assertEqual(mel.shape, (128, 199, 1))
        self.assertTrue(np.isfinite(mel).all())

    def test_groups_and_balance(self):
        groups = np.repeat(np.arange(40), 2)
        train, test = split(groups, groups % 4)
        self.assertFalse(set(groups[train]) & set(groups[test]))
        y = np.repeat(np.arange(4), 300)
        idx = balanced(y, 42, 260)
        self.assertEqual(len(set(idx)), 1040)
        np.testing.assert_array_equal(np.bincount(y[idx]), [260]*4)

    def test_classifier_roundtrip(self):
        x = np.random.default_rng(10).normal(size=(100, 512))
        model = fit_svm(x[:90], np.arange(90) % 4)
        self.assertEqual(model['projection'].transform(x[90:]).shape, (10, 40))
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(predict(model, x[90:]), predict(restored, x[90:]))

    def test_lltsa_excludes_null_space(self):
        x = np.random.default_rng(42).normal(size=(80, 100))
        z = LLTSA(dimensions=10, neighbors=20).fit(x).transform(x)
        np.testing.assert_allclose(z.T @ z, np.eye(10), atol=1e-8)

    def test_schedule_and_votes(self):
        self.assertAlmostEqual(schedule(9), .001*.4**4)
        np.testing.assert_array_equal(vote(np.array([0, 2, 2, 3]), np.array([0, 0, 0, 1]), 2), [2, 3])
