import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mintwakeword.audio import DIMS, RATE, write_wav
from mintwakeword.detect import Detector, dtw
from mintwakeword.package import Wake


def cli(*args, check=True):
    return subprocess.run([sys.executable, "-W", "error", "-m", "mintwakeword", *map(str, args)],
                          capture_output=True, text=True, check=check)


class CoreTests(unittest.TestCase):
    def test_weighted_dtw_constant_offset(self):
        # Every local distance is identical, so any complete path costs 4 MFCC units squared.
        reference = np.full((21, DIMS), 80, dtype=np.int8)
        batch = np.full((3, 27, DIMS), 96, dtype=np.int8)
        np.testing.assert_array_equal(dtw(reference, batch), [4, 4, 4])
        # int8 subtraction would overflow here.
        batch.fill(-120)
        np.testing.assert_array_equal(dtw(reference, batch), [625, 625, 625])

    def test_corrupted_or_incompatible_package(self):
        wake = Wake({"phrase": "test", "phones": "t eh s t", "locale": "en-US", "generator": "test"},
                    np.zeros((30, DIMS), dtype=np.int8), 2)
        raw = wake.encode()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.wake"
            path.write_bytes(raw)
            self.assertEqual(Wake.load(path).encode(), raw)
            for data, message in ((raw[:-1], "checksum"), (raw[:4] + b"\x02" + raw[5:], "header"),
                                  (b"wrong", "size")):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, message):
                    Wake.load(path)

    def test_pronunciation_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.wake"
            result = cli("generate", "Hey Nova", "--phones", "HH EY1 N OW1 V AH0", "-o", path, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("phones", result.stderr)
            self.assertFalse(path.exists())


@unittest.skipUnless(shutil.which("flite"), "requires Flite 2.2")
class EndToEnd(unittest.TestCase):
    def test_generate_replay_and_evaluate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            one, two, demo = (path / name for name in ("one.wake", "two.wake", "ref.wav"))
            options = ("generate", "Hey Nova", "--phones", "hh ey n ow v ax")
            report = json.loads(cli(*options, "-o", one, "--reference-wav", demo).stdout)
            cli(*options, "-o", two)
            self.assertEqual(one.read_bytes(), two.read_bytes())
            self.assertEqual(report["sha256"], hashlib.sha256(one.read_bytes()).hexdigest())
            self.assertLess(report["size_bytes"], 4096)

            # PCM16 WAV written by the generator is decoded with the standard library.
            import wave
            with wave.open(str(demo), "rb") as wav:
                phrase = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            pcm = np.concatenate((np.zeros(RATE, dtype=np.int16), phrase // 2,
                                  np.zeros(2*RATE, dtype=np.int16), phrase,
                                  np.zeros(RATE, dtype=np.int16)))
            positive, negative = (path / name for name in ("positive.wav", "negative.wav"))
            write_wav(positive, pcm)
            write_wav(negative, np.zeros(RATE * 2, dtype=np.int16))
            result = json.loads(cli("detect", one, positive).stdout)
            self.assertEqual(len(result["events"]), 2)
            for onset, event in zip((1, 3 + len(phrase) / RATE), result["events"]):
                self.assertLess(abs(onset - event["start_s"]), 0.2)
                self.assertLessEqual(event["distance"], 2)
            silence = json.loads(cli("detect", one, negative).stdout)
            self.assertEqual(silence["events"], [])
            self.assertIsNone(silence["best_distance"])
            if rust := os.environ.get("MINTWAKEWORD_RUST_BIN"):
                for wav_path, python in ((positive, result), (negative, silence)):
                    proc = subprocess.run([rust, str(one), str(wav_path)], capture_output=True,
                                          text=True, check=True)
                    native = json.loads(proc.stdout)
                    self.assertEqual(native["duration_s"], python["duration_s"])
                    if python["best_distance"] is None:
                        self.assertIsNone(native["best_distance"])
                    else:
                        self.assertAlmostEqual(native["best_distance"], python["best_distance"], places=7)
                    self.assertEqual(len(native["events"]), len(python["events"]))
                    for a, b in zip(native["events"], python["events"]):
                        for field in ("start_s", "end_s", "emitted_s", "distance"):
                            self.assertAlmostEqual(a[field], b[field], places=7)
            base = Detector(Wake.load(one))
            expected = base.feed(pcm.astype("<i2").tobytes()) + base.finish()
            split = Detector(Wake.load(one))
            observed = []
            for i in range(0, len(pcm), 317):
                observed.extend(split.feed(pcm[i:i+317].astype("<i2").tobytes()))
            self.assertEqual(expected, observed + split.finish())
            metrics = json.loads(cli("evaluate", one, "--positive", positive, "--negative", negative).stdout)
            self.assertEqual((metrics["false_wakes"], metrics["missed_positive_clips"]), (0, 0))
