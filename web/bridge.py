"""Browser adapter for the existing compiler and detector."""

from dataclasses import asdict
import json

import numpy as np

from mintwakeword.audio import read_pcm, wav_samples, write_wav
from mintwakeword.detect import scan_wav_stream
from mintwakeword.generate import DEFAULT_THRESHOLD, VOICE, _compile_pcm, _pronunciation_input, _segment_phones
from mintwakeword.package import Wake


def validate(phrase, phones):
    try:
        label, tokens = _pronunciation_input(phrase, phones if phones.strip() else None)
    except ValueError as error:
        raise ValueError(str(error).replace("--phones", "the Flite phones field")) from None
    return json.dumps([label, " ".join(tokens) if tokens is not None else None])


def validate_segments(segments):
    try:
        return " ".join(_segment_phones(segments))
    except ValueError as error:
        raise ValueError(str(error).replace("--phones", "the Flite phones field")) from None


def generate(label, phones):
    with open("render.wav", "rb") as source:
        pcm = np.frombuffer(read_pcm(source, wav_samples(source)), dtype="<i2")
    wake, pcm = _compile_pcm(label, phones, DEFAULT_THRESHOLD, VOICE, pcm)
    with open("generated.wake", "wb") as package:
        package.write(wake.encode())
    with open("generated.wav", "wb") as reference:
        write_wav(reference, np.pad(pcm, (3200, 7200)))


def replay():
    wake = Wake.load("test.wake")
    with open("test.wav", "rb") as audio:
        duration, best, events = scan_wav_stream(wake, audio)
    return json.dumps(dict(duration_s=duration, best_distance=best, threshold=wake.threshold,
                           events=[asdict(event) for event in events]))
