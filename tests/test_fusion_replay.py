import unittest

from experiments.fusion_replay import Trial, clamp, compare


class FusionReplayTest(unittest.TestCase):
    def make_trials(self):
        return [Trial(phrase, voice, positive, 2. if positive else 0., 3. if positive else 0.)
                for phrase in ('Neo', 'Nova') for voice in ('voice-a', 'voice-b')
                for positive in (False, True)]

    def test_calibration_excludes_either_matching_group(self):
        trials = self.make_trials() + [Trial('Neo', 'voice-b', False, 80., 100.),
                                       Trial('Nova', 'voice-a', False, 90., 100.)]
        fold = next(f for f in compare(trials)['folds'] if (f['phrase'], f['speaker']) == ('Neo', 'voice-a'))
        self.assertEqual(fold['thresholds'], dict(phoneme=0., whisper=0., fusion=0.))

    def test_negative_ties_are_rejected(self):
        for methods in compare(self.make_trials())['phrases'].values():
            for counts in methods.values():
                self.assertEqual(counts, dict(hits=2, positives=2, false_accepts=0, negatives=2))

    def test_incomplete_calibration_fails(self):
        with self.assertRaises(ValueError):
            compare([r for r in self.make_trials() if r.phrase == 'Neo'])

    def test_clamp_disallows_nan(self):
        self.assertEqual(clamp(float('-inf')), -100.)
        with self.assertRaises(ValueError):
            clamp(float('nan'))
