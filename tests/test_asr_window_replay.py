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

            duration, events, windows, skipped, _ = replay(path, detect, window_ms=400, hop_ms=200)
            self.assertEqual(calls, [(1,), (1, 2), (2, 3), (3, 4), (4, 5)])
            self.assertEqual(windows, 5)
            self.assertEqual(skipped, 0)
            self.assertEqual(events, [0.4, 1.0])
            self.assertEqual(duration, (6 * hop - 1) / RATE)

    def test_gate_keeps_preroll_and_skips_silence_without_duplicate_event(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.wav'
            hop = RATE // 5
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                wav.writeframes(np.repeat(np.array([10, 10000, 0, 10000, 0, 0, 10000], dtype='<i2'), hop).tobytes())
            calls = []

            def detect(samples):
                calls.append(tuple((samples[::hop] * 32768).astype(int)))
                return True

            _, events, windows, skipped, _ = replay(
                path, detect, window_ms=600, hop_ms=200, energy_dbfs=-30, hold_ms=200,
            )
            self.assertEqual(calls, [(10, 10000), (10000, 0, 10000), (0, 0, 10000)])
            self.assertEqual(events, [0.4, 1.4])
            self.assertEqual((windows, skipped), (3, 4))

    def test_ungated_adjacent_hits_stay_one_event_with_equal_hop_and_window(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.wav'
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                wav.writeframes(bytes(2 * RATE))
            _, events, windows, skipped, _ = replay(path, lambda _: True, window_ms=200, hop_ms=200)
            self.assertEqual(events, [0.2])
            self.assertEqual((windows, skipped), (5, 0))
