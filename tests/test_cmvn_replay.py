import unittest

import numpy as np

from experiments.cmvn_replay import cmvn, summarize


class CmvnReplayTest(unittest.TestCase):
    def test_normalization_is_local_to_each_window_and_floors_small_variance(self):
        frames = np.array([[[1, 3], [3, 3]], [[10, 2], [14, 2.125]]])
        np.testing.assert_array_equal(cmvn(frames), [[[-8, 0], [8, 0]], [[-8, -1], [8, 1]]])

    def test_budget_rejects_ties_and_unscored_clips(self):
        result = summarize([0.5, 2.0, float('inf')], [1.0, 1.0, float('inf')], 1)
        self.assertEqual(result, dict(boundary_exclusive=1.0, hits=1, targets=3, false_accepts=0, controls=3))
        self.assertIsNone(summarize([0.5, float('inf')], [float('inf')], 0)['boundary_exclusive'])
