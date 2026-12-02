from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.librispeech_background import chapter_inputs, first_chapters


class LibriSpeechBackgroundTest(unittest.TestCase):
    def test_subset_selects_distinct_speakers_in_numeric_order(self):
        rows = [('100', '8', []), ('9', '20', []), ('20', '1', []), ('9', '3', [])]
        self.assertEqual(first_chapters(rows, 2), [('9', '3', []), ('20', '1', [])])
        with self.assertRaises(ValueError):
            first_chapters(rows, 4)

    def test_order_and_target_screen_across_utterances(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            chapter = root / '10' / '20'
            chapter.mkdir(parents=True)
            transcript = chapter / '10-20.trans.txt'
            for suffix in ('0001', '0002'):
                (chapter / f'10-20-{suffix}.flac').touch()
            transcript.write_text('10-20-0002 WIND BLOWS\n10-20-0001 THE\n')
            [(speaker, book, paths)] = list(chapter_inputs(root))
            self.assertEqual((speaker, book), ('10', '20'))
            self.assertEqual([p.stem for p in paths], ['10-20-0001', '10-20-0002'])
            transcript.write_text('10-20-0002 NEO\n10-20-0001 HEY\n')
            with self.assertRaisesRegex(ValueError, 'HEY NEO'):
                list(chapter_inputs(root))
            transcript.write_text('10-20-0001 WIND BLOWS\n')
            with self.assertRaisesRegex(ValueError, 'IDs differ'):
                list(chapter_inputs(root))
