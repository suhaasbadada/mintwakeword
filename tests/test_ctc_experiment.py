from itertools import groupby, product
import unittest

import numpy as np

from experiments.ctc_score import competitor_margin, occurrence_log_odds, score


class CtcScoreTest(unittest.TestCase):
    def test_occurrence_matches_exhaustive_paths(self):
        probabilities = np.array([[.2, .1, .7], [.1, .6, .3], [.7, .1, .2],
                                  [.3, .6, .1], [.6, .1, .3]])
        blank = 1
        for labels in [(0,), (0, 0), (0, 2), (2, 0, 2), (0, 2, 0, 2)]:
            hit = miss = 0.0
            for path in product(range(3), repeat=len(probabilities)):
                collapsed = tuple(token for token, _ in groupby(path) if token != blank)
                mass = np.prod(probabilities[np.arange(len(path)), path])
                if any(collapsed[i:i + len(labels)] == labels for i in range(len(collapsed))):
                    hit += mass
                else:
                    miss += mass
            self.assertAlmostEqual(occurrence_log_odds(np.log(probabilities), labels, blank=blank),
                                   np.log(hit / miss))

    def test_occurrence_handles_certain_and_impossible_phrase(self):
        certain = np.array([[-np.inf, 0], [0, -np.inf], [-np.inf, 0]])
        self.assertEqual(occurrence_log_odds(certain, [1, 1]), np.inf)
        self.assertEqual(occurrence_log_odds(certain, [1, 1, 1]), -np.inf)

    def test_forward_sum_matches_exhaustive_paths(self):
        probabilities = np.array([[.2, .7, .1], [.7, .2, .1], [.1, .3, .6]])
        expected = {}
        for path in product(range(3), repeat=3):
            collapsed = tuple(token for token, _ in groupby(path) if token != 0)
            mass = np.prod(probabilities[np.arange(3), path])
            expected[collapsed] = expected.get(collapsed, 0) + mass
        for labels in ((), (1,), (1, 2), (1, 1), (2, 1, 2), (1, 1, 1)):
            self.assertAlmostEqual(np.exp(score(np.log(probabilities), labels)),
                                   expected.get(labels, 0))

    def test_competitor_margin_on_one_frame(self):
        emission = np.log([[.1, .6, .3]])
        self.assertAlmostEqual(competitor_margin(emission, [1], [[2]]), np.log(2))
        self.assertAlmostEqual(competitor_margin(emission, [2], [[1]]), -np.log(2))
        self.assertEqual(competitor_margin(emission, [1, 1], [[2, 2]]), -np.inf)
        with self.assertRaises(ValueError):
            competitor_margin(emission, [1], [[1]])
