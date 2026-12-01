import unittest

import numpy as np

from experiments.cascade_replay import Trial, candidate_window, compare


class CascadeReplayTest(unittest.TestCase):
    def test_independent_phones_can_recover_a_search_miss(self):
        trials = [Trial('Neo', 'A', True, False, False, 2.),
                  Trial('Neo', 'A', False, False, False, 1.)]
        result = compare(trials, calibration=[Trial('Nova', 'B', False, False, False, 1.)],
                         independent_phones=True)['Neo']
        self.assertEqual(result['cascade']['hits'], 0)
        self.assertEqual(result['independent_rescue'], {'hits': 1, 'false_accepts': 0})

    def test_candidate_window_excludes_future_samples(self):
        samples = np.arange(32000)
        event = dict(emitted_s=1.25, token_times_s=[.5, 1.125])
        np.testing.assert_array_equal(candidate_window(samples, event), samples[4800:20000])

    def test_invalid_timing_falls_back_to_audio_available_at_emission(self):
        samples = np.arange(32000)
        for times in ([], [.75, .5], [float('nan')], [1.5]):
            event = dict(emitted_s=1., token_times_s=times)
            np.testing.assert_array_equal(candidate_window(samples, event), samples[:16000])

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
