"""Offline compiler, the only module that needs Flite."""

import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

from .audio import HOP, features, quantize, read_pcm, wav_samples
from .package import MAX_FRAMES, MIN_FRAMES, Wake, check_threshold

PHONES = frozenset("aa ae ah ao aw ax ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p r s sh t th uh uw v w y z zh".split())
VOICE = "kal16"
VOICES = (VOICE, "awb")
DEFAULT_THRESHOLD = 2.0  # Experimental; not calibrated on human recordings.
TEXT_PHRASE = re.compile(r"[A-Za-z]+(?: +[A-Za-z]+)*")
AUTO_PHONES_ERROR = "Flite did not return one pronunciation with 2–40 supported phones; supply --phones explicitly"


def _valid_phones(tokens):
    return 2 <= len(tokens) <= 40 and set(tokens) <= PHONES


def _explicit_phones(phones):
    tokens = phones.split()
    if not _valid_phones(tokens):
        raise ValueError("expected 2–40 Flite US English phones (e.g. hh ey n ow v ax); no stress digits or IPA")
    return tokens


def _segment_phones(output):
    # Reject multiple utterances and interior pauses instead of joining or dropping them.
    lines = output.splitlines()
    if len(lines) == 1:
        segments = lines[0].split()
        tokens = segments[1:-1]
        if segments[:1] == segments[-1:] == ["pau"] and _valid_phones(tokens):
            return tokens
    raise ValueError(AUTO_PHONES_ERROR)


def _pronunciation_input(phrase, phones):
    if phones is None:
        phrase = phrase.strip(" ")
        if len(phrase) > 200 or not TEXT_PHRASE.fullmatch(phrase):
            raise ValueError("automatic pronunciation requires 1–200 ASCII letters and spaces; "
                             "supply --phones explicitly for other phrase labels")
        tokens = None
    else:
        phrase = unicodedata.normalize("NFC", phrase.strip())
        if not phrase or len(phrase.encode()) > 200 or any(not c.isprintable() for c in phrase):
            raise ValueError("phrase must be printable, nonempty and at most 200 UTF-8 bytes")
        tokens = _explicit_phones(phones)
    return phrase, tokens


def _derive_phones(flite, voice, phrase):
    try:
        proc = subprocess.run([flite, "-voice", voice, "-ps", "-t", phrase, "-o", "none"],
                              capture_output=True, encoding="ascii", errors="replace",
                              timeout=10, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Flite pronunciation lookup failed: {error}; supply --phones explicitly") from error
    return _segment_phones(proc.stdout)


def compile_phrase(phrase, phones=None, threshold=DEFAULT_THRESHOLD, voice=VOICE):
    """Compile text with a Flite pronunciation, or use caller-supplied phones verbatim in order."""
    phrase, tokens = _pronunciation_input(phrase, phones)
    threshold = check_threshold(threshold)
    if voice not in VOICES:
        raise ValueError("unsupported Flite voice")
    flite = shutil.which("flite")
    if flite is None:
        raise ValueError("generation requires Flite 2.2 on PATH")
    version = subprocess.run([flite, "--version"], capture_output=True, text=True, timeout=5)
    if not re.search(r"\bversion:\s+flite-2\.2(?:[-\s]|$)", version.stdout):
        raise ValueError("generation requires Flite 2.2")
    voices = subprocess.run([flite, "-lv"], capture_output=True, text=True, timeout=5, check=True)
    if not any(line.startswith("Voices available:") and voice in line.partition(":")[2].split()
               for line in voices.stdout.splitlines()):
        raise ValueError(f"Flite voice {voice!r} is not available")
    if tokens is None:
        tokens = _derive_phones(flite, voice, phrase)
    sequence = " ".join(tokens)
    with tempfile.TemporaryDirectory(prefix="mintwakeword-") as temp:
        filename = Path(temp) / "reference.wav"
        proc = subprocess.run([flite, "-voice", voice, "-ps", "-p", sequence, "-o", str(filename)],
                              capture_output=True, text=True, timeout=10, check=True)
        if [p for p in proc.stdout.split() if p != "pau"] != tokens:
            raise ValueError("Flite did not render the requested phones")
        with filename.open("rb") as reference:
            pcm = np.frombuffer(read_pcm(reference, wav_samples(reference)), dtype="<i2")
    return _compile_pcm(phrase, sequence, threshold, voice, pcm)


def _compile_pcm(phrase, sequence, threshold, voice, pcm):
    # Trim only edge silence and keep frame phase on the normal hop grid.
    peak = np.max(np.abs(pcm.astype(np.int32)), initial=0)
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > max(32, peak // 500))
    if not len(active):
        raise ValueError("synthesized pronunciation is silent")
    start = max(0, (active[0] // HOP - 1) * HOP)
    end = min(len(pcm), (active[-1] // HOP + 2) * HOP)
    pcm = pcm[start:end]
    frames, _ = features(pcm)
    if not MIN_FRAMES <= len(frames) <= MAX_FRAMES:
        raise ValueError("synthesized phrase is too short or too long (20–300 feature frames required)")
    data = {"phrase": phrase, "phones": sequence, "locale": "en-US",
            "generator": f"mintwakeword/0.1.0 flite/2.2 {voice} numpy/{np.__version__}"}
    return Wake(data, quantize(frames), threshold), pcm
