import unittest

import numpy as np

from run_model.dataset import split


class DatasetTests(unittest.TestCase):
    def test_group_split(self):
        groups = np.repeat(np.arange(40), 2)
        train, test = split(groups, groups % 2)
        self.assertFalse(set(groups[train]) & set(groups[test]))
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(groups)))
        self.assertEqual(len(test), 24)

    def test_conflicting_group_labels_rejected(self):
        with self.assertRaises(ValueError):
            split(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 0]))
