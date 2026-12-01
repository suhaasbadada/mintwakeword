import unittest

from experiments.cascade_replay import Trial, compare


class CascadeReplayTest(unittest.TestCase):
    def test_external_calibration_rejects_speaker_overlap(self):
        test = Trial('Neo', 'A', True, False, True, 2.)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            compare([test], calibration=[Trial('Nova', 'A', False, False, False, 1.)])
        report = compare([test], calibration=[Trial('Nova', 'B', False, False, False, 2.)])
        self.assertEqual(report['Neo']['cascade']['hits'], 0)

    def test_verifies_only_new_candidates_and_holds_out_phrase_and_speaker(self):
        trials = [
            Trial('Neo', 'A', True, True, False, None),
            Trial('Neo', 'A', True, False, True, 2.),
            Trial('Neo', 'A', False, False, True, 1.),
            Trial('Neo', 'A', False, False, False, 3.),
            Trial('Neo', 'B', False, False, False, 8.),
            Trial('Nova', 'A', False, False, False, 8.),
            Trial('Nova', 'B', False, False, False, 1.),
        ]
        self.assertEqual(compare(trials)['Neo'], {
            'narrow': {'hits': 1, 'false_accepts': 0},
            'wide': {'hits': 1, 'false_accepts': 1},
            'cascade': {'hits': 2, 'false_accepts': 0},
        })
