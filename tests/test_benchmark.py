import json
import math
from pathlib import Path
import tempfile
import unittest
import wave

from mintwakeword.benchmark import match, run, upper_95


class BenchmarkTest(unittest.TestCase):
    def test_matching_does_not_reuse_events_or_annotations(self):
        delays = match([1, 2, 5], [0.5, 1.1, 1.2, 2.25, 6.25], 0.125, 1.0)
        self.assertEqual(len(delays), 2)
        self.assertAlmostEqual(delays[0], 0.1)
        self.assertEqual(delays[1], 0.25)
        self.assertEqual(match([1, 1.5], [1.5, 1.75], 0, 0.75), [0.5, 0.25])

    def test_poisson_bound(self):
        self.assertIsNone(upper_95(0, 0))
        self.assertAlmostEqual(upper_95(0, 20), 0.1497866137)
        # For one event, the exact bound solves exp(-m)*(1+m)=.05.
        # The conservative bound must have a strictly smaller tail sum.
        bound = upper_95(1, 1)
        self.assertLess(math.exp(-bound) * (1 + bound), 0.05)
        self.assertAlmostEqual(upper_95(1, 20), bound / 20)

    def test_report_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                dict(wav="target.wav", split="test", kind="positive", speaker="p1",
                     accent="A", ends_s=[1, 2]),
                dict(wav="near.wav", split="test", kind="near_miss", speaker="p2", accent="B"),
                dict(wav="background.wav", split="test", kind="background"),
                dict(wav="dev.wav", split="dev", kind="positive", speaker="p3", ends_s=[1]),
            ]
            for i, row in enumerate(rows):
                with wave.open(str(root / row["wav"]), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(bytes([i, 0]) * 48000)
            manifest = root / "benchmark.json"

            def replay(path):
                return 3, {"target.wav": [1.1, 1.2], "near.wav": [1, 2],
                           "background.wav": [2]}[path.name]

            manifest.write_text(json.dumps(rows))
            report = run(manifest, "test", replay)
            overall = report["overall"]
            self.assertEqual((overall["targets"], overall["misses"]), (2, 1))
            self.assertEqual(overall["unmatched_positive_wakes"], 1)
            self.assertAlmostEqual(overall["phrase_end_p95_s"], 0.1)
            self.assertEqual(overall["near_miss_false_accepts"], 1)
            self.assertEqual(overall["background_false_wakes"], 1)
            self.assertEqual(overall["false_wakes_per_hour"], 1200)
            self.assertEqual(report["by_accent"]["A"]["misses"], 1)
            self.assertIsNone(report["by_accent"]["B"]["miss_rate"])

            rows[-1]["speaker"] = "p1"
            manifest.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "speaker.*both splits"):
                run(manifest, "test", replay)
            rows[-1]["speaker"] = "p3"
            (root / "dev.wav").write_bytes((root / "target.wav").read_bytes())
            manifest.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "duplicate PCM audio"):
                run(manifest, "test", replay)
