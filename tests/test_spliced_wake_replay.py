from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from experiments.spliced_wake_replay import build_stream, tally
from mintwakeword.audio import RATE


class SplicedWakeReplayTest(unittest.TestCase):
    def test_interleaved_stream_and_half_open_scoring_slots(self):
        with TemporaryDirectory() as tmp:
            out, positive, control = (Path(tmp) / name for name in ('out.wav', 'a.wav', 'b.wav'))
            for path, data in ((positive, b'\x01\x00'), (control, b'\x02\x00')):
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                    wav.writeframes(data)
            slots = build_stream(out, [positive], [control])
            self.assertEqual([x[0] for x in slots], [True, False])
            self.assertEqual(slots[0][2], slots[1][1])
            with wave.open(str(out), 'rb') as wav:
                for (_, start, _), value in zip(slots, (1, 2), strict=True):
                    wav.setpos(start)
                    self.assertEqual(wav.readframes(1), bytes((value, 0)))
            events = [0, slots[0][1] / RATE, (slots[0][1] + 1) / RATE, slots[0][2] / RATE,
                      slots[1][2] / RATE]
            summary, counts = tally(slots, events)
            self.assertEqual(counts, [2, 1])
            self.assertEqual(summary, dict(hits=1, control_accepts=1, extra_events_in_slots=1,
                                           events_outside_slots=2))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                build_stream(out, [positive], [positive])
