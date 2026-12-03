import unittest

import numpy as np

from experiments.contrastive_replay import greedy_phones


class GreedyPhonesTest(unittest.TestCase):
    def test_blank_separates_equal_phones(self):
        frames = np.eye(3)[[0, 1, 1, 0, 1, 2, 2, 0]]
        self.assertEqual(greedy_phones(frames, 0, {1: 'ə', 2: 'θ'}), ['ə', 'ə', 'θ'])

    def test_empty_or_all_blank_has_no_phones(self):
        for frames in (np.empty((0, 3)), np.eye(3)[[0, 0]]):
            self.assertEqual(greedy_phones(frames, 0, {}), [])
