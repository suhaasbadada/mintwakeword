"""Check replay delivery and timestamps without downloading the model."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

from experiments.frozen_replay import replay
from mintwakeword.audio import RATE


class Spotter:
    def __init__(self):
        self.blocks = []
        self.ready = False

    def create_stream(self):
        return self

    def accept_waveform(self, rate, samples):
        assert rate == RATE
        self.blocks.append(samples.tolist())
        self.ready = True

    def is_ready(self, stream):
        return self.ready

    def decode_stream(self, stream):
        self.ready = False

    def get_result(self, stream):
        return 'TEST' if len(self.blocks) in (2, 3) else ''

    def reset_stream(self, stream):
        pass

class FrozenReplayTests(unittest.TestCase):
    def test_cli_rejects_invalid_threshold_before_loading_assets(self):
        for threshold in ('0', '1.01', 'nan', 'inf'):
            with self.subTest(threshold=threshold):
                result = subprocess.run(
                    [sys.executable, '-m', 'experiments.frozen_replay', 'missing-model',
                     '--phrase', 'Athena', '--threshold', threshold, 'missing.wav'],
                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn('keyword threshold must be greater than 0 and at most 1', result.stderr)
                self.assertEqual(result.stdout, '')

    def test_chunk_cadence_preserves_short_clip_and_exact_tail(self):
        spotter = Spotter()
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'clip.wav'
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, RATE, 0, 'NONE', ''))
                wav.writeframes(b'\x00\x40' * 500)
            result = replay(spotter, path, chunk_ms=30)
        self.assertEqual([len(block) for block in spotter.blocks], [480, 20] + [480] * 16 + [320])
        self.assertEqual(sum(spotter.blocks, []), [0.5] * 500 + [0.0] * 8000)
        self.assertEqual(result['duration_s'], 500 / RATE)
        self.assertEqual(result['events'], [
            {'phrase': 'TEST', 'emitted_s': 500 / RATE, 'in_padding': False},
            {'phrase': 'TEST', 'emitted_s': 980 / RATE, 'in_padding': True},
        ])


    def test_chunk_cadence_rejects_invalid_durations(self):
        for chunk_ms in (0, 9, 101, 30.5):
            with self.subTest(chunk_ms=chunk_ms), self.assertRaisesRegex(ValueError, 'chunk duration'):
                replay(None, Path('unused.wav'), chunk_ms=chunk_ms)
