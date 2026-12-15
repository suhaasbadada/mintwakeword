import unittest

from experiments.compare_phone import compare, fuse


def report(checkpoint, emissions):
    return dict(checkpoint=checkpoint, phrase="Voyager", split="test", early_s=.2, late_s=1,
                recordings=[dict(split_row=1, kind="positive", duration_s=3.0,
                                 ends_s=[1.5], emitted_s=emissions)])


class PairedReplayTest(unittest.TestCase):
    def test_cooldown_is_from_accepted_event_and_includes_boundary(self):
        self.assertEqual(fuse([1.1, 1.7], [1.1, 1.6]), [1.1, 1.7])

    def test_false_early_event_can_suppress_real_hit(self):
        result = compare(report("gigaspeech", [1.6]), report("phone8", [1.1]))
        self.assertEqual(result["lost"], 1)
        self.assertEqual(result["fused_unmatched"], 1)
        self.assertIsNone(result["fused_p95_ms"])

    def test_different_annotations_cannot_be_paired(self):
        candidate = report("phone8", [1.6])
        candidate["recordings"][0]["ends_s"] = [1.7]
        with self.assertRaisesRegex(ValueError, "ends_s"):
            compare(report("gigaspeech", [1.8]), candidate)

    def test_recovery_is_not_counted_as_a_latency_gain(self):
        result = compare(report("gigaspeech", []), report("phone8", [1.6]))
        self.assertEqual(result["rescued"], 1)
        self.assertEqual(result["shared_earlier"], 0)
        self.assertEqual(result["fused_p95_ms"], 100)
