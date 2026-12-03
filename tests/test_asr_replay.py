import unittest

from experiments.asr_replay import contains_phrase, words


class AsrReplayTest(unittest.TestCase):
    def test_contiguous_words_with_case_and_punctuation(self):
        phrase = words('Hey Athena')
        self.assertTrue(contains_phrase('Okay, HEY Athena, turn on the lights.', phrase))
        self.assertFalse(contains_phrase('Hey there Athena', phrase))
        self.assertFalse(contains_phrase("Hey Athena’s", phrase))
        self.assertFalse(contains_phrase('Hey Athenas', phrase))
        self.assertFalse(contains_phrase('Hey Athena', []))
