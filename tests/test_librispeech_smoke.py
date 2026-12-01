from pathlib import Path
import tempfile
import unittest

from experiments.librispeech_smoke import check_transcripts, prepare


class LibriSpeechSmokeTest(unittest.TestCase):
    def test_target_check_includes_joins_and_respects_word_boundaries(self):
        check_transcripts(['HEY NEON', 'IS A GAS'])
        with self.assertRaisesRegex(ValueError, 'HEY NEO'):
            check_transcripts(['SAY HEY', 'NEO, THEN WAIT'])

    def test_wrong_sample_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'sample.parquet'
            source.write_bytes(b'wrong data')
            output = Path(tmp) / 'out'
            with self.assertRaisesRegex(ValueError, 'checksum'):
                prepare(source, output)
            self.assertFalse(output.exists())
