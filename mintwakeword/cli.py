"""Compiler, WAV replay, and evaluation commands."""

import argparse
import hashlib
import json
import os
import stat
import sys
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

from .audio import RATE, write_wav
from .detect import Detector, scan_wav_stream
from .generate import DEFAULT_THRESHOLD, VOICE, VOICES, compile_phrase
from .package import Wake


OUTPUT_ALIAS_ERROR = "package and reference WAV outputs must be distinct files"


def _replay(wake, path, threshold, *, seen=None):
    with open(path, "rb") as wav:
        if seen is not None:
            stat = os.fstat(wav.fileno())
            identity = stat.st_dev, stat.st_ino
            if identity in seen:
                raise ValueError("each evaluation WAV must be a distinct file")
            seen.add(identity)
        duration, best, events = scan_wav_stream(wake, wav, threshold)
    return {"duration_s": duration, "best_distance": best,
            "events": [asdict(event) for event in events]}


def _resolve_output(path):
    try:
        return path.resolve()
    except RuntimeError as error:
        raise ValueError(f"cannot resolve path {str(path)!r}: symbolic link loop") from error


def _file_identity(path):
    path = _resolve_output(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        return path
    return info.st_dev, info.st_ino


def _check_output_pair(output, reference):
    first, second = _file_identity(output), _file_identity(reference)
    if first == second:
        raise ValueError(OUTPUT_ALIAS_ERROR)
    if isinstance(first, Path) and isinstance(second, Path):
        output.touch(exist_ok=False)
        try:
            if reference.exists():
                raise ValueError(OUTPUT_ALIAS_ERROR)
        finally:
            output.unlink()


def _open_existing_output(path, flags):
    return os.open(path, (flags & ~(os.O_TRUNC | os.O_CREAT)) | os.O_NONBLOCK)


def _write_pair(output, reference, encoded, pcm):
    with TemporaryDirectory() as directory:
        package_stage = Path(directory) / "package.wake"
        reference_stage = Path(directory) / "reference.wav"
        package_stage.write_bytes(encoded)
        write_wav(reference_stage, pcm)
        payloads = (package_stage.read_bytes(), reference_stage.read_bytes())

    output, reference = _resolve_output(output), _resolve_output(reference)
    _check_output_pair(output, reference)
    with ExitStack() as stack:
        handles = {}
        for path in (output, reference):
            try:
                handle = stack.enter_context(open(path, "wb", opener=_open_existing_output))
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError(f"output must be a regular file: {str(path)!r}")
            handles[path] = handle
        for path in (output, reference):
            if path not in handles:
                handles[path] = stack.enter_context(open(path, "xb"))
        package, wav = handles[output], handles[reference]
        if os.path.samestat(os.fstat(package.fileno()), os.fstat(wav.fileno())):
            raise ValueError(OUTPUT_ALIAS_ERROR)
        for handle, data in zip((package, wav), payloads, strict=True):
            handle.write(data)
            handle.truncate()


def _listen(wake, threshold):
    try:
        import sounddevice
    except (ImportError, OSError) as error:
        raise ValueError("microphone mode needs the mic extra and PortAudio") from error
    detector = Detector(wake, threshold)
    try:
        with sounddevice.RawInputStream(samplerate=RATE, channels=1,
                                        dtype="int16") as stream:
            print(f"Listening for {wake.metadata['phrase']!r} (Ctrl-C to stop)", file=sys.stderr)
            while True:
                data, overflow = stream.read(800)
                if overflow:
                    raise ValueError("microphone input overflow; audio was dropped")
                pcm = data
                if sys.byteorder != "little":
                    raw = memoryview(data).cast("B")
                    swapped = bytearray(len(data))
                    swapped[::2] = raw[1::2].tobytes()
                    swapped[1::2] = raw[::2].tobytes()
                    pcm = swapped
                for event in detector.feed(pcm):
                    print(json.dumps(asdict(event)), flush=True)
    except sounddevice.PortAudioError as error:
        raise ValueError(f"microphone error: {error}") from error
    except KeyboardInterrupt:
        return 0


def _evaluate(args, wake):
    if not args.positive or not args.negative:
        raise ValueError("evaluate requires at least one --positive and one --negative WAV")
    seen = set()
    positives = [_replay(wake, path, args.threshold, seen=seen) for path in args.positive]
    negatives = [_replay(wake, path, args.threshold, seen=seen) for path in args.negative]
    if any(r["duration_s"] <= 0 for r in positives + negatives):
        raise ValueError("evaluation clips must not be empty")
    misses = sum(not r["events"] for r in positives)
    false_clips = sum(bool(r["events"]) for r in negatives)
    wakes = sum(len(r["events"]) for r in negatives)
    return {"positive_clips": len(positives), "missed_positive_clips": misses,
            "false_reject_fraction": misses / len(positives), "negative_clips": len(negatives),
            "false_accept_fraction": false_clips / len(negatives), "false_wakes": wakes,
            "negative_hours": sum(r["duration_s"] for r in negatives) / 3600}


def main(argv=None):
    exact_parser = partial(argparse.ArgumentParser, allow_abbrev=False)
    parser = exact_parser(prog="mintwakeword")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=exact_parser)
    generate = commands.add_parser("generate", help="synthesize explicit phones and compile a .wake file")
    generate.add_argument("phrase")
    generate.add_argument("--phones", required=True)
    generate.add_argument("-o", dest="output", required=True, type=Path)
    generate.add_argument("--reference-wav", type=Path)
    generate.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    generate.add_argument("--voice", choices=VOICES, default=VOICE)
    detect = commands.add_parser("detect", help="replay a WAV and report timestamped wake events")
    detect.add_argument("package", type=Path)
    detect.add_argument("wav", type=Path)
    detect.add_argument("--threshold", type=float)
    listen = commands.add_parser("listen", help="listen live on a 16 kHz-capable microphone")
    listen.add_argument("package", type=Path)
    listen.add_argument("--threshold", type=float)
    evaluate = commands.add_parser("evaluate", help="score labeled positive and negative WAVs")
    evaluate.add_argument("package", type=Path)
    evaluate.add_argument("--positive", type=Path, action="append", default=[])
    evaluate.add_argument("--negative", type=Path, action="append", default=[])
    evaluate.add_argument("--threshold", type=float)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            if args.reference_wav and _file_identity(args.output) == _file_identity(args.reference_wav):
                raise ValueError(OUTPUT_ALIAS_ERROR)
            wake, pcm = compile_phrase(args.phrase, args.phones, args.threshold, args.voice)
            encoded = wake.encode()
            if args.reference_wav is None:
                args.output.write_bytes(encoded)
            else:
                _write_pair(args.output, args.reference_wav, encoded, pcm)
            report = {"size_bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}
        else:
            wake = Wake.load(args.package)
            if args.command == "listen":
                return _listen(wake, args.threshold)
            report = (_replay(wake, args.wav, args.threshold) if args.command == "detect"
                      else _evaluate(args, wake))
            report["threshold"] = wake.threshold if args.threshold is None else args.threshold
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, SubprocessError) as error:
        print(f"mintwakeword: {error}", file=sys.stderr)
        return 2
