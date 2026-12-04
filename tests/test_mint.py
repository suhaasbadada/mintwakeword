import errno
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from mintwakeword.audio import DIMS, RATE, write_wav
from mintwakeword.cli import main
from mintwakeword.detect import Detector, dtw, scan_wav
from mintwakeword.package import Wake


def cli(*args, check=True):
    return subprocess.run(["mintwakeword", *map(str, args)], capture_output=True, text=True,
                          check=check, env=dict(os.environ, PYTHONWARNINGS="error"))


WIRE_META = b'{"generator":"test","locale":"en-US","phones":"t eh s t","phrase":"test"}'
WIRE_HEADER = bytes.fromhex("4d57414b 01 0c 9001 a000 1400 803e0000 0000000000000440")
WIRE_PAYLOAD = bytes([0x81, 0x7f, 0, 1] * 60)


def checksummed(body):
    return body + hashlib.sha256(body).digest()


def wav_bytes(sample_bytes, fmt, data=None):
    data = bytes(sample_bytes) if data is None else data
    body = (b"WAVEJUNK\x01\0\0\0x\0fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", sample_bytes))
    return b"RIFF" + struct.pack("<I", len(body) + sample_bytes + sample_bytes % 2) + body + data


class CoreTests(unittest.TestCase):
    def test_weighted_dtw_constant_offset(self):
        # Every local distance is identical, so any complete path costs 4 MFCC units squared.
        reference = np.full((21, DIMS), 80, dtype=np.int8)
        batch = np.full((3, 27, DIMS), 96, dtype=np.int8)
        np.testing.assert_array_equal(dtw(reference, batch), [4, 4, 4])
        # int8 subtraction would overflow here.
        batch.fill(-120)
        np.testing.assert_array_equal(dtw(reference, batch), [625, 625, 625])

    def test_maximum_dtw_distance(self):
        reference = np.full((300, 12), -127, dtype=np.int8)
        batch = np.full((8, 435, 12), 127, dtype=np.int8)
        tracemalloc.start()
        try:
            scores = dtw(reference, batch)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 1024 * 1024)
        np.testing.assert_array_equal(scores, [1008.0625] * 8)

    def test_dtw_alignment_at_and_beyond_band_edge(self):
        reference = np.zeros((20, DIMS), dtype=np.int8)
        reference[5] = 8
        batch = np.zeros((2, 20, DIMS), dtype=np.int8)
        batch[0, 9] = batch[1, 10] = 8
        np.testing.assert_array_equal(dtw(reference, batch), [0, 2 / 40])

    def test_v1_wire_format_and_incompatible_header(self):
        rows = np.array([[-127, 127, 0, 1] * 3] * 20, dtype=np.int8)
        wake = Wake({"phrase": "test", "phones": "t eh s t", "locale": "en-US", "generator": "test"},
                    rows, 2.5)
        body = WIRE_HEADER + WIRE_META + WIRE_PAYLOAD
        raw = checksummed(body)
        self.assertEqual(wake.encode(), raw)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.wake"
            path.write_bytes(raw)
            loaded = Wake.load(path)
            self.assertEqual(loaded.metadata, wake.metadata)
            self.assertEqual(loaded.threshold, 2.5)
            np.testing.assert_array_equal(loaded.template, rows)
            for offset in (0, 4, 5, 6, 8, 12):
                incompatible = body[:offset] + bytes([body[offset] ^ 1]) + body[offset + 1:]
                path.write_bytes(checksummed(incompatible))
                with self.assertRaisesRegex(ValueError, "header"):
                    Wake.load(path)
            for data, message in ((raw[:-1], "checksum"), (b"wrong", "size")):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, message):
                    Wake.load(path)

    def test_metadata_validated_on_encode_and_load(self):
        meta = json.loads(WIRE_META)
        nested = 0
        for _ in range(130):
            nested = [nested]
        invalid = [[], ["test", "en-US", "t eh s t", "test"], dict(meta, phrase="\x1c　"),
                   dict(meta, phrase=42), dict(meta, phrase="\ud800"), dict(meta, locale="en-GB"),
                   dict(meta, phones=[]), dict(meta, generator=None),
                   dict(meta, extra=18446744073709551617), dict(meta, extra=nested)]
        invalid += [{key: value for key, value in meta.items() if key != missing} for missing in meta]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.wake"
            rows = np.zeros((20, 12), dtype=np.int8)
            for metadata in invalid:
                with self.subTest(metadata=ascii(metadata)):
                    with self.assertRaises(ValueError):
                        Wake(metadata, rows, 2.5).encode()
                    wire = json.dumps(metadata).encode("ascii")
                    path.write_bytes(checksummed(WIRE_HEADER + wire + WIRE_PAYLOAD))
                    with self.assertRaises(ValueError):
                        Wake.load(path)
            for previous in (b'"\\ud800"', b'"old"'):
                duplicate = b'{"phrase":' + previous + b',' + WIRE_META[1:]
                path.write_bytes(checksummed(WIRE_HEADER + duplicate + WIRE_PAYLOAD))
                with self.assertRaises(ValueError):
                    Wake.load(path)

    def test_sustained_match_can_emit_after_cooldown(self):
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 0.0)
        detector = Detector(wake)
        events = detector.feed(b"\x00\x10" * 28000) + detector.finish()
        self.assertEqual([(e.start_s, e.end_s, e.distance) for e in events],
                         [(0.01, 0.165, 0.0), (1.51, 1.665, 0.0)])

    def test_large_pcm_feed_uses_bounded_working_memory(self):
        pcm = bytes(1 << 20)
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 0.0)
        detector = Detector(wake)
        tracemalloc.start()
        try:
            events = detector.feed(pcm) + detector.finish()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(events, [])
        self.assertLess(peak, len(pcm) // 2)

    def test_detector_rejects_invalid_in_memory_packages(self):
        metadata = json.loads(WIRE_META)
        rows = np.zeros((20, 12), dtype=np.int8)
        for template, threshold in ((rows, float("inf")), (rows, float("nan")),
                                    (rows, -1), (rows, 1008.0626),
                                    (rows[:19], 0), (np.zeros((301, 12), dtype=np.int8), 0),
                                    (rows[:, :11], 0), (rows.ravel(), 0),
                                    (rows.astype(np.int16), 0), (np.full_like(rows, -128), 0)):
            with self.subTest(shape=template.shape, dtype=template.dtype, threshold=threshold):
                wake = Wake(metadata, template, threshold)
                with self.assertRaises(ValueError):
                    wake.encode()
                for override in (None, 2.5):
                    with self.assertRaises(ValueError):
                        Detector(wake, override)
        with self.assertRaises(ValueError):
            Detector(Wake(metadata, rows, 0), float("inf"))

    def test_detector_retains_its_validated_template(self):
        rows = np.zeros((20, 12), dtype=np.int8)
        detector = Detector(Wake(json.loads(WIRE_META), rows, 0))
        rows.fill(-128)
        events = detector.feed(b"\x00\x10" * 3200) + detector.finish()
        self.assertEqual([(e.start_s, e.end_s, e.distance) for e in events], [(0.01, 0.165, 0.0)])

    def test_classic_wav_framing(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        extensible = (b"\xfe\xff" + fmt[2:] + struct.pack("<HHI", 22, 16, 4)
                      + bytes.fromhex("01000000 0000 1000 8000 00aa00389b71"))
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.wav"
            classic = wav_bytes(9000, fmt)
            path.write_bytes(classic)
            self.assertEqual(scan_wav(wake, path), (0.28125, None, []))
            missing_partial = classic[:50] + struct.pack("<I", 9001) + classic[54:]
            for data, message in ((missing_partial, "whole 16-bit samples"),
                                  (wav_bytes(9001, fmt, bytes(9002)), "whole 16-bit samples"),
                                  (wav_bytes(9000, fmt, bytes(8999)), "truncated WAV data"),
                                  (wav_bytes(9000, extensible), "expected mono 16-bit PCM WAV")):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, message):
                    scan_wav(wake, path)

    def test_wav_writer_emits_little_endian_pcm16(self):
        pcm = np.array([256, -2, 32767, -32768], dtype="<i2")
        expected = b"data\x08\0\0\0" + bytes.fromhex("0001 feff ff7f 0080")
        stream = io.BytesIO()
        write_wav(stream, pcm)
        self.assertEqual(stream.getvalue()[36:], expected)

    def test_clip_evaluation_reports_no_hourly_inference(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)
            package, positive, silent, sustained = (
                root / p for p in ("test.wake", "pos.wav", "silent.wav", "sustained.wav"))
            wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 0.0)
            package.write_bytes(wake.encode())
            positive.write_bytes(wav_bytes(9000, fmt))
            silent.write_bytes(wav_bytes(3200, fmt))
            pcm = b"\x00\x10" * 28000
            sustained.write_bytes(wav_bytes(len(pcm), fmt, pcm))
            report = json.loads(cli("evaluate", package, "--positive", positive,
                                    "--negative", silent, "--negative", sustained).stdout)
            self.assertEqual(report, {"positive_clips": 1, "missed_positive_clips": 1,
                                      "false_reject_fraction": 1.0, "negative_clips": 2,
                                      "false_accept_fraction": 0.5, "false_wakes": 2,
                                      "negative_hours": (0.1 + 1.75) / 3600, "threshold": 0.0})

    def test_detection_commands_use_stored_threshold(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        pcm = b"\x00\x10" * 3200
        mic_block = struct.pack("=h", 4096) * 800
        template = bytes([16]) * 240
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)
            recording, negative = (root / name for name in ("constant.wav", "neg.wav"))
            for clip in (recording, negative):
                clip.write_bytes(wav_bytes(len(pcm), fmt, pcm))
            manifest = root / "benchmark.json"
            manifest.write_text(json.dumps([dict(wav=recording.name, split="test", kind="positive",
                                                 speaker="test-speaker", ends_s=[0.2])]))
            for threshold, wakes in ((3.0, 0), (5.0, 1)):
                with self.subTest(threshold=threshold):
                    package = root / f"{threshold}.wake"
                    header = WIRE_HEADER[:16] + struct.pack("<d", threshold)
                    package.write_bytes(checksummed(header + WIRE_META + template))
                    _, best, events = scan_wav(Wake.load(package), recording)
                    self.assertEqual(best, 4.0)
                    self.assertEqual([event.distance for event in events], [4.0] * wakes)
                    python = json.loads(cli("detect", package, recording).stdout)
                    self.assertEqual(python["threshold"], threshold)
                    self.assertEqual(python["best_distance"], 4.0)
                    self.assertEqual([event["distance"] for event in python["events"]], [4.0] * wakes)
                    bench = subprocess.run([sys.executable, "-m", "mintwakeword.benchmark",
                                            str(package), str(manifest), "--split", "test"],
                                           capture_output=True, text=True, check=True)
                    benchmark = json.loads(bench.stdout)
                    self.assertEqual(benchmark["threshold"], threshold)
                    self.assertEqual(benchmark["overall"]["misses"], 1 - wakes)
                    if rust := os.environ.get("MINTWAKEWORD_RUST_BIN"):
                        native = subprocess.run([rust, str(package), str(recording)], capture_output=True,
                                                text=True, check=True)
                        report = json.loads(native.stdout)
                        self.assertEqual(report["best_distance"], 4.0)
                        self.assertEqual([event["distance"] for event in report["events"]], [4.0] * wakes)

                    stream = MagicMock()
                    stream.__enter__.return_value.read.side_effect = [(mic_block, False)] * 4 + [KeyboardInterrupt]
                    audio = SimpleNamespace(RawInputStream=MagicMock(return_value=stream), PortAudioError=OSError)
                    stdout = io.StringIO()
                    with (patch.dict(sys.modules, sounddevice=audio), redirect_stdout(stdout),
                          redirect_stderr(io.StringIO())):
                        self.assertEqual(main(["listen", str(package)]), 0)
                    self.assertEqual([json.loads(line)["distance"] for line in stdout.getvalue().splitlines()],
                                     [4.0] * wakes)

                    metrics = json.loads(cli("evaluate", package, "--positive", recording,
                                             "--negative", negative).stdout)
                    self.assertEqual(metrics["threshold"], threshold)
                    self.assertEqual(metrics["missed_positive_clips"], 1 - wakes)
                    self.assertEqual(metrics["false_accept_fraction"], wakes)
                    self.assertEqual(metrics["false_wakes"], wakes)
            with self.assertRaises(TypeError):
                scan_wav(Wake.load(root / "3.0.wake"), recording, threshold=5.0)
            override = json.loads(cli("evaluate", root / "3.0.wake", "--positive", recording,
                                      "--negative", negative, "--threshold", "5").stdout)
            self.assertEqual((override["threshold"], override["missed_positive_clips"],
                              override["false_accept_fraction"], override["false_wakes"]),
                             (5.0, 0, 1.0, 1))

    def test_evaluation_rejects_file_aliases_within_and_across_labels(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package, positive, negative = (root / p for p in ("test.wake", "pos.wav", "neg.wav"))
            package.write_bytes(checksummed(WIRE_HEADER + WIRE_META + WIRE_PAYLOAD))
            positive.write_bytes(wav_bytes(9000, fmt))
            negative.write_bytes(positive.read_bytes())
            for label, original in (("--positive", positive), ("--negative", negative),
                                    ("--negative", positive)):
                alias = root / "alias.wav"
                alias.hardlink_to(original)
                result = cli("evaluate", package, "--positive", positive, "--negative", negative,
                             label, alias, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn("distinct file", result.stderr)
                self.assertFalse(result.stdout)
                alias.unlink()

    def test_evaluation_rejects_aliases_introduced_at_open(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)
            package, positive, negative, spare, alias = (
                root / name for name in ("test.wake", "pos.wav", "neg.wav", "spare.wav", "alias.wav"))
            package.write_bytes(checksummed(WIRE_HEADER + WIRE_META + WIRE_PAYLOAD))
            for clip in (positive, negative, spare):
                clip.write_bytes(wav_bytes(9000, fmt))
            real_open = open
            for label, original in (("--positive", positive), ("--negative", negative),
                                    ("--negative", positive)):
                with self.subTest(label=label, original=original):
                    alias.symlink_to(spare.name)

                    def open_with_alias(path, *args, **kwargs):
                        if os.fspath(path) == str(alias):
                            alias.unlink()
                            alias.symlink_to(original.name)
                        return real_open(path, *args, **kwargs)

                    stdout, stderr = io.StringIO(), io.StringIO()
                    with (patch("builtins.open", side_effect=open_with_alias),
                          redirect_stdout(stdout), redirect_stderr(stderr)):
                        status = main(["evaluate", str(package), "--positive", str(positive),
                                       "--negative", str(negative), label, str(alias)])
                    self.assertEqual(status, 2)
                    self.assertIn("distinct file", stderr.getvalue())
                    self.assertEqual(stdout.getvalue(), "")
                    alias.unlink()

    def test_cli_read_paths_preserve_trailing_slashes(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)
            package, positive, negative = (root / name for name in ("test.wake", "pos.wav", "neg.wav"))
            package.write_bytes(checksummed(WIRE_HEADER + WIRE_META + WIRE_PAYLOAD))
            for clip in (positive, negative):
                clip.write_bytes(wav_bytes(9000, fmt))
            audio = SimpleNamespace(RawInputStream=MagicMock(side_effect=OSError("unexpected microphone open")),
                                    PortAudioError=OSError)
            for args, bad_index in (
                (("detect", package, positive), 1),
                (("detect", package, positive), 2),
                (("listen", package), 1),
                (("evaluate", package, "--positive", positive, "--negative", negative), 1),
                (("evaluate", package, "--positive", positive, "--negative", negative), 3),
                (("evaluate", package, "--positive", positive, "--negative", negative), 5),
            ):
                argv = list(map(str, args))
                argv[bad_index] += "/"
                stdout, stderr = io.StringIO(), io.StringIO()
                with (self.subTest(argv=argv), patch.dict(sys.modules, sounddevice=audio),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    self.assertEqual(main(argv), 2)
                    self.assertIn(os.strerror(errno.ENOTDIR), stderr.getvalue())
                    self.assertIn(repr(argv[bad_index]), stderr.getvalue())
                    self.assertFalse(stdout.getvalue())
            audio.RawInputStream.assert_not_called()

    def test_cli_reports_symlink_loops_as_file_errors(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)
            package, recording, output, loop = (
                root / name for name in ("test.wake", "test.wav", "out.wake", "cycle"))
            package.write_bytes(checksummed(WIRE_HEADER + WIRE_META + WIRE_PAYLOAD))
            recording.write_bytes(wav_bytes(9000, fmt))
            loop.symlink_to(loop.name)
            for args in (("evaluate", loop, "--positive", recording, "--negative", loop),
                         ("evaluate", package, "--positive", loop, "--negative", recording),
                         ("evaluate", package, "--positive", recording, "--negative", loop),
                         ("listen", loop),
                         ("detect", loop, recording),
                         ("detect", package, loop),
                         ("generate", "test", "--phones", "t eh s t", "-o", loop),
                         ("generate", "test", "--phones", "t eh s t", "-o", output,
                          "--reference-wav", loop),
                         ("generate", "test", "--phones", "t eh s t", "-o", loop,
                          "--reference-wav", output)):
                with self.subTest(args=args):
                    result = cli(*args, check=False)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(os.strerror(errno.ELOOP), result.stderr)
                    self.assertTrue(result.stderr.startswith("mintwakeword:"))
                    self.assertFalse(result.stdout)
                    self.assertFalse(output.exists())

    def test_generate_rejects_output_aliases(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output, hardlink, symlink = (root / p for p in ("test.wake", "hard.wav", "sym.wav"))
            options = ("generate", "Hey Nova", "--phones", "hh ey n ow v ax", "-o", output)
            symlink.symlink_to(output)
            result = cli(*options, "--reference-wav", output, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("distinct files", result.stderr)
            self.assertFalse(output.exists())
            result = cli(*options, "--reference-wav", symlink, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertEqual(symlink.readlink(), output)
            self.assertEqual(output.read_bytes(), b"")
            output.write_bytes(b"keep me")
            hardlink.hardlink_to(output)
            for alias in (symlink, hardlink):
                result = cli(*options, "--reference-wav", alias, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn("distinct files", result.stderr)
                self.assertFalse(result.stdout)
                self.assertEqual(alias.read_bytes(), b"keep me")
            unsupported = root / "unsupported.wake"
            result = cli(*options, "--output", unsupported, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("unrecognized arguments: --output", result.stderr)
            self.assertFalse(unsupported.exists())
            self.assertEqual(output.read_bytes(), b"keep me")

    def test_generate_rejects_new_filesystem_aliases(self):
        for first, second in (("Demo.wake", "demo.wake"), ("café.wake", "cafe\u0301.wake")):
            with self.subTest(first=first, second=second), tempfile.TemporaryDirectory(dir=".") as temp:
                output, reference = Path(temp) / first, Path(temp) / second
                output.touch()
                aliases = reference.exists() and output.samefile(reference)
                output.unlink()
                if not aliases:
                    self.skipTest("filesystem distinguishes these names")
                wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)
                pcm = np.zeros(3200, dtype=np.int16)
                stdout, stderr = io.StringIO(), io.StringIO()
                with (patch("mintwakeword.cli.compile_phrase", return_value=(wake, pcm)),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    status = main(["generate", "test", "--phones", "t eh s t", "-o", str(output),
                                   "--reference-wav", str(reference)])
                self.assertEqual(status, 2)
                self.assertTrue(stderr.getvalue().startswith("mintwakeword:"))
                self.assertEqual(stdout.getvalue(), "")
                self.assertTrue(output.samefile(reference))
                self.assertEqual(output.read_bytes(), b"")

    def test_generate_rejects_hardlink_created_during_compilation(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            output, reference = (Path(temp) / name for name in ("test.wake", "reference.wav"))
            original = b"keep me"
            output.write_bytes(original)
            wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)

            def compile_with_alias(*args):
                reference.hardlink_to(output)
                return wake, np.zeros(3200, dtype=np.int16)

            stdout, stderr = io.StringIO(), io.StringIO()
            with (patch("mintwakeword.cli.compile_phrase", side_effect=compile_with_alias),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                status = main(["generate", "test", "--phones", "t eh s t", "-o", str(output),
                               "--reference-wav", str(reference)])
            self.assertEqual(status, 2)
            self.assertIn("distinct files", stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(reference.read_bytes(), original)

    def test_generate_does_not_normalize_output_paths(self):
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)
            output, reference = root / "package.wake", root / "reference.wav"
            output.write_bytes(b"old package")
            reference.write_bytes(b"old reference")
            for paired, invalid_option in ((False, "-o"), (True, "-o"), (True, "--reference-wav")):
                options = {"-o": str(output)}
                if paired:
                    options["--reference-wav"] = str(reference)
                valid = options[invalid_option]
                for invalid in (root / "missing" / ".." / Path(valid).name, f"{valid}/"):
                    args = ["generate", "test", "--phones", "t eh s t"]
                    for option, path in options.items():
                        args += [option, str(invalid) if option == invalid_option else path]
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with (self.subTest(args=args),
                          patch("mintwakeword.cli.compile_phrase",
                                 return_value=(wake, np.zeros(3200, dtype=np.int16))),
                          redirect_stdout(stdout), redirect_stderr(stderr)):
                        self.assertEqual(main(args), 2)
                        self.assertEqual(stdout.getvalue(), "")
                        self.assertEqual(output.read_bytes(), b"old package")
                        self.assertEqual(reference.read_bytes(), b"old reference")

    def test_generate_preserves_paired_outputs_on_render_failure(self):
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)

        for had_outputs in (False, True):
            with self.subTest(existing=had_outputs), tempfile.TemporaryDirectory(dir=".") as temp:
                root = Path(temp)
                output, reference = root / "package.wake", root / "reference.wav"
                originals = {output: b"old package", reference: b"old reference"}
                if had_outputs:
                    for path, data in originals.items():
                        path.write_bytes(data)
                stdout, stderr = io.StringIO(), io.StringIO()
                with (patch("mintwakeword.cli.compile_phrase",
                            return_value=(wake, np.zeros(3200, dtype=np.int16))),
                      patch("mintwakeword.cli.write_wav", side_effect=OSError("injected render failure")),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    status = main(["generate", "test", "--phones", "t eh s t", "-o", str(output),
                                   "--reference-wav", str(reference)])
                self.assertEqual(status, 2)
                self.assertIn("injected render failure", stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(set(root.iterdir()), set(originals) if had_outputs else set())
                if had_outputs:
                    for path, data in originals.items():
                        self.assertEqual(path.read_bytes(), data)

    def test_generate_writes_fresh_pairs_and_preserves_existing_outputs(self):
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)
        expected_package = checksummed(WIRE_HEADER + WIRE_META + bytes(240))
        pcm = np.zeros(3200, dtype=np.int16)
        for paired, existing in ((False, True), (True, True), (True, False)):
            with (self.subTest(paired=paired, existing=existing),
                  tempfile.TemporaryDirectory(dir=".") as temp):
                root = Path(temp)
                output, reference = root / "package.wake", root / "reference.wav"
                args = ["generate", "test", "--phones", "t eh s t", "-o", str(output)]
                destinations = (output, reference) if paired else (output,)
                if paired:
                    args += ["--reference-wav", str(reference)]
                for path in destinations if existing else ():
                    path.write_bytes(b"stale" * RATE)
                    path.chmod(0o640)
                    path.with_suffix(".link" + path.suffix).hardlink_to(path)
                with (patch("mintwakeword.cli.compile_phrase", return_value=(wake, pcm)),
                      redirect_stdout(io.StringIO())):
                    self.assertEqual(main(args), 0)
                for path in destinations if existing else ():
                    self.assertTrue(path.samefile(path.with_suffix(".link" + path.suffix)))
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
                self.assertEqual(output.read_bytes(), expected_package)
                if paired:
                    with wave.open(str(reference), "rb") as wav:
                        self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()),
                                         (1, 2, 16000))
                        self.assertEqual(wav.readframes(wav.getnframes()), bytes(6400))
                    self.assertEqual(reference.stat().st_size, 44 + 6400)

    @unittest.skipIf(os.geteuid() == 0, "root bypasses file mode restrictions")
    def test_generate_does_not_overwrite_read_only_destinations(self):
        wake = Wake(json.loads(WIRE_META), np.zeros((20, 12), dtype=np.int8), 2.5)
        for paired, protected_name in ((False, "package.wake"), (True, "package.wake"),
                                       (True, "reference.wav")):
            with (self.subTest(paired=paired, protected=protected_name),
                  tempfile.TemporaryDirectory(dir=".") as temp):
                root = Path(temp)
                output, reference = root / "package.wake", root / "reference.wav"
                args = ["generate", "test", "--phones", "t eh s t", "-o", str(output)]
                originals = {output: b"old package"}
                if paired:
                    originals[reference] = b"old reference"
                    args += ["--reference-wav", str(reference)]
                for path, payload in originals.items():
                    path.write_bytes(payload)
                (root / protected_name).chmod(0o444)
                stdout, stderr = io.StringIO(), io.StringIO()
                with (patch("mintwakeword.cli.compile_phrase",
                            return_value=(wake, np.zeros(3200, dtype=np.int16))),
                      redirect_stdout(stdout), redirect_stderr(stderr)):
                    self.assertEqual(main(args), 2)
                self.assertFalse(stdout.getvalue())
                self.assertIn("Permission denied", stderr.getvalue())
                for path, payload in originals.items():
                    self.assertEqual(path.read_bytes(), payload)

    def test_subcommands_reject_abbreviated_options(self):
        with tempfile.TemporaryDirectory() as temp:
            package, wav = Path(temp) / "test.wake", Path(temp) / "test.wav"
            for args in (("generate", "test", "--phones", "t eh s t", "-o", package,
                          "--reference-w", wav),
                         ("evaluate", package, "--thresh", "2.5"),
                         ("evaluate", package, "--pos", wav)):
                with self.subTest(command=args[0]):
                    result = cli(*args, check=False)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(f"unrecognized arguments: {args[-2]}", result.stderr)
                    self.assertFalse(result.stdout)

    def test_demo_commands_reject_threshold_overrides(self):
        for args in (("detect", "test.wake", "test.wav"), ("listen", "test.wake")):
            with self.subTest(command=args[0]):
                result = cli(*args, "--threshold", "2.5", check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn("unrecognized arguments: --threshold 2.5", result.stderr)
                self.assertFalse(result.stdout)

    def test_listen_escapes_package_phrase_in_banner(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "test.wake"
            metadata = dict(json.loads(WIRE_META), phrase="café\x1b[2J\x9b2J\nnext")
            package.write_bytes(checksummed(WIRE_HEADER + json.dumps(metadata).encode() + WIRE_PAYLOAD))
            stream = MagicMock()
            stream.__enter__.return_value.read.side_effect = KeyboardInterrupt
            audio = SimpleNamespace(RawInputStream=MagicMock(return_value=stream), PortAudioError=OSError)
            banner = io.StringIO()
            with patch.dict(sys.modules, sounddevice=audio), redirect_stderr(banner):
                self.assertEqual(main(["listen", str(package)]), 0)
            self.assertEqual(banner.getvalue(), "Listening for 'café\\x1b[2J\\x9b2J\\nnext' (Ctrl-C to stop)\n")

    def test_pronunciation_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.wake"
            for phones in ("HH EY1 N OW1 V AH0", "HH EY N OW V AX"):
                result = cli("generate", "Hey Nova", "--phones", phones, "-o", path, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn("phones", result.stderr)
                self.assertFalse(path.exists())

    def test_auto_rejects_unsupported_text_before_flite(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            output = Path(temp) / "bad.wake"
            for phrase in ("", "   ", "Hey Nóva", "Hey 2", "Hey, Nova", "Hey\tNova",
                           "Hey Nova\n", "-voice", "https://example.com", "A" * 201):
                stderr = io.StringIO()
                with (self.subTest(phrase=phrase), redirect_stderr(stderr),
                      patch("mintwakeword.generate.subprocess.run") as run):
                    self.assertEqual(main(["generate", "-o", str(output), "--", phrase]), 2)
                    self.assertIn("ASCII letters and spaces", stderr.getvalue())
                    self.assertIn("--phones", stderr.getvalue())
                    run.assert_not_called()
                    self.assertFalse(output.exists())

    def test_auto_rejects_bad_flite_pronunciations_without_touching_outputs(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp).resolve()
            flite, output, reference, rendered = (root / p for p in
                                                  ("flite", "bad.wake", "old.wav", "rendered"))
            flite.write_text('#!/bin/sh\ncase "$1" in\n'
                             '--version) echo "version: flite-2.2"; exit 1 ;;\n'
                             '-lv) echo "Voices available: kal16"; exit 0 ;;\nesac\n'
                             'if [ "$2 $3 $4 $5 $6 $7" = "kal16 -ps -t Hey Nova -o none" ]; then\n'
                             '  printf "%s\\n" "$SEGMENTS"; exit "$LOOKUP_STATUS"\n'
                             'fi\n: > "$RENDERED"\nexit 1\n')
            flite.chmod(0o755)
            reference.write_bytes(b"keep reference")
            cases = [(text, "0", "did not return one pronunciation") for text in (
                "", "pau pau", "pau hh pau", "hh ey", "pau hh ey", "pau hh ey pau n ow pau",
                "pau hh ey pau\npau n ow pau", "pau hh ey1 pau", "pau hh é pau",
                "pau " + "hh " * 41 + "pau",
            )]
            cases.append(("pau hh ey n ow v ax pau", "1", "pronunciation lookup failed"))
            for text, status, message in cases:
                stdout, stderr = io.StringIO(), io.StringIO()
                with (self.subTest(text=text, status=status), redirect_stdout(stdout),
                      redirect_stderr(stderr), patch.dict(os.environ, PATH=str(root), SEGMENTS=text,
                                                         LOOKUP_STATUS=status, RENDERED=str(rendered))):
                    self.assertEqual(main(["generate", "Hey Nova", "-o", str(output),
                                           "--reference-wav", str(reference)]), 2)
                self.assertIn(message, stderr.getvalue())
                self.assertIn("--phones", stderr.getvalue())
                self.assertFalse(stdout.getvalue())
                self.assertFalse(rendered.exists())
                self.assertFalse(output.exists())
                self.assertEqual(reference.read_bytes(), b"keep reference")

    def test_auto_reports_missing_flite(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            output = Path(temp) / "bad.wake"
            stderr = io.StringIO()
            with patch.dict(os.environ, PATH=temp), redirect_stderr(stderr):
                self.assertEqual(main(["generate", "Hey Nova", "-o", str(output)]), 2)
            self.assertIn("requires Flite 2.2 on PATH", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_missing_pinned_voice_stops_before_synthesis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            flite, output, marker = (root / p for p in ("flite", "bad.wake", "synthesized"))
            flite.write_text('#!/bin/sh\ncase "$1" in\n'
                             '--version) echo "version: flite-2.2" ;;\n'
                             '-lv) echo "Voices available: $FLITE_VOICES" ;;\n'
                             '*) : > "$FLITE_SYNTHESIS_MARKER" ;;\nesac\n')
            flite.chmod(0o755)
            for choices, voice, options in (("kal16 awb_time", "awb", ("--voice", "awb")),
                                             ("awb kal160", "kal16", ())):
                with patch.dict(os.environ, {"PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                                             "FLITE_VOICES": choices,
                                             "FLITE_SYNTHESIS_MARKER": str(marker)}):
                    result = cli("generate", "Hey Nova", "--phones", "hh ey n ow v ax",
                                 "-o", output, *options, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertIn(f"Flite voice '{voice}' is not available", result.stderr)
                self.assertFalse(output.exists())
                self.assertFalse(marker.exists())


def v1_reference_template(pcm):
    windows = np.array([pcm[i:i + 400] for i in range(0, len(pcm) - 399, 160)]) / 32768
    power = np.abs(np.fft.rfft(windows * np.hamming(400), n=512)) ** 2 / 512
    bins = 2595 * np.log10(1 + np.fft.rfftfreq(512, 1 / 16000) / 700)
    edges = np.linspace(*(2595 * np.log10(1 + np.array([50, 7600]) / 700)), 28)
    triangles = np.array([np.interp(bins, edges[i:i + 3], [0, 1, 0], left=0, right=0)
                          for i in range(26)])
    mel_power = (power[:, None, :] * triangles).sum(axis=-1)
    bands = np.log(np.maximum(mel_power, 1e-12))
    angles = np.pi * np.outer(np.arange(26) + 0.5, np.arange(1, 13)) / 26
    cepstra = (bands[:, :, None] * np.cos(angles)).sum(axis=1) * np.sqrt(2 / 26)
    return np.clip(np.rint(8 * (cepstra - cepstra.mean(axis=0))), -127, 127).astype(np.int8)


@unittest.skipUnless(shutil.which("flite"), "requires Flite 2.2")
class EndToEnd(unittest.TestCase):
    def test_generate_automatic_pronunciation_and_replay(self):
        examples = (("Hey Nova", "hh ey n ow v ax"),
                    ("Hey Mycroft", "hh ey m ih k r ax f t"),
                    ("Hey Copernicus", "hh ey k ax p er n ax k ax s"))
        with tempfile.TemporaryDirectory(dir=".") as temp:
            package, manual, reference = (Path(temp) / p for p in ("auto.wake", "manual.wake", "ref.wav"))
            for phrase, phones in examples:
                with self.subTest(phrase=phrase):
                    generated = cli("generate", phrase, "-o", package, "--reference-wav", reference)
                    cli("generate", phrase, "--phones", phones, "-o", manual)
                    payload = package.read_bytes()
                    self.assertEqual(payload[:5], b"MWAK\x01")
                    self.assertEqual(payload, manual.read_bytes())
                    self.assertEqual(json.loads(generated.stdout), {
                        "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload),
                    })
                    wake = Wake.load(package)
                    self.assertEqual(wake.metadata["phrase"], phrase)
                    self.assertEqual(wake.metadata["phones"], phones)
                    self.assertEqual(wake.threshold, 2.0)
                    python = json.loads(cli("detect", package, reference).stdout)
                    self.assertTrue(python["events"])
                    if rust := os.environ.get("MINTWAKEWORD_RUST_BIN"):
                        proc = subprocess.run([rust, str(package), str(reference)], capture_output=True,
                                              text=True, check=True)
                        native = json.loads(proc.stdout)
                        self.assertEqual(native["duration_s"], python["duration_s"])
                        self.assertAlmostEqual(native["best_distance"], python["best_distance"], places=7)
                        self.assertEqual(len(native["events"]), len(python["events"]))
                        for a, b in zip(native["events"], python["events"], strict=True):
                            for field in ("start_s", "end_s", "emitted_s", "distance"):
                                self.assertAlmostEqual(a[field], b[field], places=7)

    def test_generate_explicit_phones_accept_non_ascii_label(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            package = Path(temp) / "manual.wake"
            cli("generate", "\tHey No\u0301va 2!\n", "--phones", "hh ey n ow v ax", "-o", package)
            wake = Wake.load(package)
            self.assertEqual(wake.metadata["phrase"], "Hey Nóva 2!")
            self.assertEqual(wake.metadata["phones"], "hh ey n ow v ax")

    def test_generate_uses_requested_pronunciation(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            path = Path(temp)
            templates = []
            for i, phones in enumerate(("hh ey n ow v ax", "v y uw g l ae s")):
                with self.subTest(phones=phones):
                    package, single = path / f"{i}.wake", path / f"{i}-single.wake"
                    demo, reference = path / f"{i}.wav", path / f"{i}-flite.wav"
                    options = ("generate", "Hey Nova", "--phones", phones)
                    cli(*options, "-o", package, "--reference-wav", demo)
                    cli(*options, "-o", single)
                    subprocess.run(["flite", "-voice", "kal16", "-p", phones, "-o", str(reference)],
                                   capture_output=True, timeout=10, check=True)
                    with wave.open(str(demo), "rb") as wav:
                        actual = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
                    with wave.open(str(reference), "rb") as wav:
                        raw = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
                    start = int(np.argmax(abs(raw.astype(np.int32))) - np.argmax(abs(actual.astype(np.int32))))
                    self.assertGreaterEqual(start, 0)
                    crop = raw[start:start + len(actual)]
                    np.testing.assert_array_equal(actual, crop)
                    expected = v1_reference_template(crop)
                    for artifact in (package, single):
                        np.testing.assert_array_equal(Wake.load(artifact).template, expected,
                                                      err_msg=artifact.name)
                    self.assertEqual(package.read_bytes(), single.read_bytes())
                    templates.append(expected)
            if len(templates) == 2:
                self.assertFalse(np.array_equal(*templates))

    def test_generate_replay_and_evaluate(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            path = Path(temp)
            one, two, demo = (path / name for name in ("hey_nova.wake", "two.wake", "reference.wav"))
            options = ("generate", "Hey Nova", "--phones", "hh ey n ow v ax")
            report = json.loads(cli(*options, "-o", one, "--reference-wav", demo).stdout)
            cli(*options, "-o", two)
            package_bytes = one.read_bytes()
            self.assertEqual(package_bytes, two.read_bytes())
            self.assertEqual(report["sha256"], hashlib.sha256(package_bytes).hexdigest())
            self.assertEqual(report["size_bytes"], len(package_bytes))
            self.assertLess(len(package_bytes), 4096)

            # PCM16 WAV written by the generator is decoded with the standard library.
            with wave.open(str(demo), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
                phrase = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
            self.assertEqual(demo.stat().st_size, 44 + phrase.nbytes)
            pcm = np.concatenate((np.zeros(RATE, dtype=np.int16), phrase // 2,
                                  np.zeros(2*RATE, dtype=np.int16), phrase,
                                  np.zeros(RATE, dtype=np.int16)))
            positive, negative = (path / name for name in ("positive.wav", "negative.wav"))
            with positive.open("wb") as wav:
                write_wav(wav, pcm)
            with negative.open("wb") as wav:
                write_wav(wav, np.zeros(RATE * 2, dtype=np.int16))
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
