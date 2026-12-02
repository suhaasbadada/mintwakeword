import unittest

from experiments.frozen_replay import keyword_lines


class Tokenizer:
    def encode(self, phrase, *, out_type):
        return ['HE', 'Y']

    def nbest_encode_as_pieces(self, phrase, count):
        return [['HE', 'Y'], ['<unk>'], ['H', 'EY'], ['HEY']][:count]


class KeywordTokenizationsTest(unittest.TestCase):
    def test_canonical_first_and_alternates_share_label(self):
        tokens = {'HE', 'Y', 'H', 'EY', '<unk>'}
        self.assertEqual(keyword_lines(Tokenizer(), ['HEY'], tokens, 4), ['HE Y @HEY\n', 'H EY @HEY\n'])
        self.assertEqual(keyword_lines(Tokenizer(), ['HEY'], tokens, 1), ['HE Y @HEY\n'])

    def test_missing_canonical_or_invalid_limit(self):
        with self.assertRaisesRegex(ValueError, 'cannot recognize'):
            keyword_lines(Tokenizer(), ['HEY'], {'H', 'EY'}, 4)
        with self.assertRaisesRegex(ValueError, '1–8'):
            keyword_lines(Tokenizer(), ['HEY'], {'HE', 'Y'}, 9)
