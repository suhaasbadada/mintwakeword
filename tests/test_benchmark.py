import json
import math
from pathlib import Path
import tempfile
import unittest
import wave

from mintwakeword.benchmark import match, pilot_gate, run, upper_95


class BenchmarkTest(unittest.TestCase):
    def test_gate_checks_budgets_and_requires_evidence(self):
        metrics = dict(targets=30, background_hours=20, miss_rate=.15,
                       false_wakes_per_hour_upper_95=.5, phrase_end_p95_s=.5)
        report = dict(split='test', pilot_target='hey neo', overall=metrics)
        self.assertTrue(pilot_gate(report)['passed'])
        for metric, value in [('targets', 29), ('background_hours', 19.9), ('miss_rate', .16),
                              ('false_wakes_per_hour_upper_95', .51), ('phrase_end_p95_s', None),
                              ('phrase_end_p95_s', .51)]:
            with self.subTest(metric=metric, value=value):
                result = pilot_gate(dict(report, overall=dict(metrics, **{metric: value})))
                self.assertFalse(result['passed'])
                self.assertFalse(result['checks'][metric]['passed'])
        with self.assertRaises(ValueError):
            pilot_gate(dict(report, split='dev'))
        with self.assertRaises(ValueError):
            pilot_gate(dict(report, pilot_target=None))

    def test_pilot_requires_close_rivals_and_embedded_commands(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "pilot.json"
            rows = []
            for i, spoken in enumerate(("Hey Nova", "Hey Nova turn on the lights",
                                        "Hey Noah", "Hey Nora", "Hey Nola",
                                        "Hey Noah turn on the lights")):
                name = f"clip-{i}.wav"
                with wave.open(str(root / name), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(bytes([i, 0]) * 32000)
                rows.append(dict(wav=name, split="test", speaker="p1", spoken=spoken,
                                 kind="positive" if i < 2 else "near_miss",
                                 ends_s=[1.0] if i < 2 else []))

            def evaluate():
                manifest.write_text(json.dumps(rows))
                return run(manifest, "test", lambda path: (2, [1.1] if path.name in
                           {"clip-0.wav", "clip-1.wav", "clip-2.wav"} else []),
                           pilot_target="HEY NOVA")

            report = evaluate()
            self.assertEqual(report["pilot_target"], "hey nova")
            self.assertEqual(report["overall"]["misses"], 0)
            gate = pilot_gate(report)
            self.assertFalse(gate['passed'])
            self.assertFalse(gate['checks']['targets']['passed'])
            self.assertFalse(gate['checks']['background_hours']['passed'])
            self.assertEqual(report["by_prompt"]["hey noah"]["near_miss_false_accepts"], 1)
            self.assertEqual(report["by_prompt"]["hey noah turn on the lights"]["near_miss_false_accepts"], 0)
            embedded = rows.pop()
            with self.assertRaisesRegex(ValueError, "missing pilot near_miss prompts: hey noah turn on the lights"):
                evaluate()
            rows.append(embedded)
            rows[2]["spoken"] = "Smart Mirror"
            with self.assertRaisesRegex(ValueError, "pilot near_miss rows require a listed spoken prompt"):
                evaluate()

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
            self.assertNotIn('recordings', report)
            detailed = run(manifest, 'test', replay, details=True)
            self.assertEqual(detailed['overall'], report['overall'])
            self.assertEqual(detailed['recordings'][2], dict(split_row=3, kind='background',
                             duration_s=3, ends_s=[], emitted_s=[2], matched_delays_s=[]))
            self.assertNotIn('target.wav', json.dumps(detailed['recordings']))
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
