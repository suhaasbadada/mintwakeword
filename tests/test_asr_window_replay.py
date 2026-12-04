from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from experiments.asr_window_replay import replay
from mintwakeword.audio import RATE


class AsrWindowReplayTest(unittest.TestCase):
    def test_causal_windows_suppress_overlapping_hits_and_do_not_flush_eof(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.wav'
            hop = RATE // 5
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                wav.writeframes(np.repeat(np.arange(1, 6, dtype='<i2'), hop).tobytes())
                wav.writeframes(np.full(hop - 1, 6, dtype='<i2').tobytes())
            calls = []

            def detect(samples):
                calls.append(tuple((samples[::hop] * 32768).astype(int)))
                return calls[-1][-1] in (2, 3, 5, 6)

            duration, events, windows, _ = replay(path, detect, window_ms=400, hop_ms=200)
            self.assertEqual(calls, [(1,), (1, 2), (2, 3), (3, 4), (4, 5)])
            self.assertEqual(windows, 5)
            self.assertEqual(events, [0.4, 1.0])
            self.assertEqual(duration, (6 * hop - 1) / RATE)
