import unittest

import numpy as np

from experiments.english_phoneme import ignore_separator
from experiments.rate_bank import resample_at_rate


class EncoderExperimentsTest(unittest.TestCase):
    def test_separator_mass_moves_to_blank(self):
        frame = np.log([[.2, .4, .1, .3]])
        remapped = ignore_separator(frame, blank=2, separator=0)
        np.testing.assert_allclose(np.exp(remapped), [[0, .4, .3, .3]])
        self.assertTrue(np.isfinite(frame[0, 0]))

    def test_rate_one_is_identity_and_rate_two_halves_length(self):
        clip = np.array([.25, .5, -.25, -.5], dtype=np.float32)
        np.testing.assert_array_equal(resample_at_rate(clip, 1), clip)
        np.testing.assert_array_equal(resample_at_rate(clip, 2), clip[::2])
        with self.assertRaises(ValueError):
            resample_at_rate(clip, float('nan'))
