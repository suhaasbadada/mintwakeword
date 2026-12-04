from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from experiments.sphinx_replay import replay


class SphinxReplayTests(unittest.TestCase):
    def test_never_scores_teardown_and_restarts_only_after_emission(self):
        class Decoder:
            def __init__(self):
                self.bytes = []
                self.starts = self.stops = 0

            def start_utt(self): self.starts += 1
            def end_utt(self): self.stops += 1

            def process_raw(self, pcm, no_search, full_utt):
                self.bytes.append((len(pcm), no_search, full_utt))

            def hyp(self): return object() if len(self.bytes) == 2 else None

        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / 'partial.wav'
            with wave.open(str(wav), 'wb') as stream:
                stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                stream.writeframes(bytes(7200))  # 225 ms, no fabricated flush.
            d = Decoder()
            self.assertEqual(replay(d, wav), {'duration_s': .225, 'events': [{'emitted_s': .2}]})
            self.assertEqual(d.bytes, [(3200, False, False), (3200, False, False), (800, False, False)])
            self.assertEqual((d.starts, d.stops), (2, 2))
