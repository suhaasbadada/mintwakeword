from itertools import groupby, product
import unittest

import numpy as np

from experiments.ctc_score import OccurrenceStream, any_occurrence_log_odds, competitor_margin, occurrence_log_odds, score
from experiments.contrastive_replay import scores


class CtcScoreTest(unittest.TestCase):
    def test_incremental_filler_matches_full_path_enumeration(self):
        probabilities = np.array([[.2, .1, .3, .4], [.1, .4, .3, .2],
                                  [.3, .5, .1, .1], [.4, .1, .2, .3]])
        blank = 2
        variants = [(0, 0), (0, 3)]
        stream = OccurrenceStream(variants, vocab_size=4, blank=blank)
        for end in range(1, 5):
            hit = miss = 0.
            for path in product(range(4), repeat=end):
                phones = tuple(token for token, _ in groupby(path) if token != blank)
                mass = np.prod(probabilities[np.arange(end), path])
                if any(phones[i:i + len(v)] == v for i in range(len(phones)) for v in variants):
                    hit += mass
                else:
                    miss += mass
            actual = stream.feed(np.log(probabilities[end - 1:end]))
            self.assertAlmostEqual(actual, np.log(hit / miss) if hit else -np.inf)
        stream.reset()
        self.assertEqual(stream.feed(np.empty((0, 4))), -np.inf)
        self.assertAlmostEqual(stream.feed(np.log(probabilities)), actual)

    def test_invalid_chunk_does_not_advance_stream(self):
        stream = OccurrenceStream([(1, 1)], vocab_size=3)
        stream.feed(np.log([[.1, .8, .1]]))
        with self.assertRaises(ValueError):
            stream.feed(np.array([[0, -np.inf, -np.inf], [-np.inf, -np.inf, -np.inf]]))
        self.assertEqual(stream.feed(np.empty((0, 3))), -np.inf)

    def test_rival_penalty_cannot_boost_target_evidence(self):
        emission = np.log([[.1, .25, .15, .5]])
        result = scores(emission, [(1,), (2,)], [(3,)], blank=0)
        self.assertGreater(result['union'], result['canonical'])
        self.assertAlmostEqual(result['contrast'], 2 * result['union'] - result['rival'])
        result = scores(emission, [(3,), (2,)], [(1,)], blank=0)
        self.assertEqual(result['contrast'], result['union'])

    def test_variant_union_matches_exhaustive_paths(self):
        probabilities = np.array([[.3, .1, .6], [.1, .6, .3], [.7, .1, .2], [.3, .6, .1]])
        blank = 1
        for variants in ([(0, 2), (2, 0)], [(0,), (2, 0, 2)], [(2, 2), (0, 2), (2, 2)],
                         [(2, 0, 2), (0, 2, 0), (0, 0)]):
            hit = miss = 0.0
            for path in product(range(3), repeat=len(probabilities)):
                collapsed = tuple(token for token, _ in groupby(path) if token != blank)
                mass = np.prod(probabilities[np.arange(len(path)), path])
                if any(collapsed[i:i + len(v)] == v for v in variants for i in range(len(collapsed))):
                    hit += mass
                else:
                    miss += mass
            self.assertAlmostEqual(any_occurrence_log_odds(np.log(probabilities), variants, blank=blank),
                                   np.log(hit / miss))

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
