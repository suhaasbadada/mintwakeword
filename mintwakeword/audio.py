"""Shared frontend and lossless WAV I/O."""

import os
import struct
import wave

import numpy as np

RATE = 16000
WAV_FORMAT_ERROR = f"expected mono 16-bit PCM WAV at {RATE} Hz"
FRAME = 400
HOP = 160
DIMS = 12
FFT = 512
WINDOW = np.hamming(FRAME)


def _banks():
    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)
    edges = np.linspace(mel(50), mel(7600), 28)
    freqs = mel(np.arange(FFT // 2 + 1) * RATE / FFT)[:, None]
    return np.maximum(0, np.minimum((freqs - edges[:-2]) / np.diff(edges)[:-1],
                                    (edges[2:] - freqs) / np.diff(edges)[1:]))


BANK = _banks()
DCT = np.sqrt(2 / 26) * np.cos(np.pi / 26 * (np.arange(26)[:, None] + 0.5)
                               * np.arange(1, DIMS + 1))


def features(pcm):
    if len(pcm) < FRAME:
        return np.empty((0, DIMS)), np.empty(0)
    frames = np.lib.stride_tricks.sliding_window_view(pcm, FRAME)[::HOP]
    samples = frames.astype(np.float64) / 32768
    power = np.abs(np.fft.rfft(samples * WINDOW, n=FFT)) ** 2 / FFT
    # Explicit contractions also avoid platform BLAS changing the reduction
    # strategy based on how many frames happen to be processed together.
    log_mel = np.log(np.maximum(np.einsum("ij,jk->ik", power, BANK), 1e-12))
    return np.einsum("ij,jk->ik", log_mel, DCT), np.mean(samples ** 2, axis=1)


def quantize(frames):
    """Candidate-local mean subtraction, then symmetric int8 quantization."""
    centered = frames - frames.mean(axis=-2, keepdims=True)
    return np.clip(np.rint(centered * 8), -127, 127).astype(np.int8)


def wav_samples(source):
    header = source.read(12)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError("expected RIFF/WAVE header")
    riff_end = 8 + int.from_bytes(header[4:8], "little")
    valid_format = False
    while source.tell() + 8 <= riff_end:
        chunk = source.read(8)
        if len(chunk) != 8:
            raise ValueError("truncated WAV chunk header")
        tag, size = chunk[:4], int.from_bytes(chunk[4:], "little")
        end = source.tell() + size
        if tag == b"fmt ":
            if size < 16 or end > riff_end or len(fmt := source.read(16)) != 16:
                raise ValueError("truncated WAV format chunk")
            codec, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt)
            if (codec, channels, rate, align, bits) != (1, 1, RATE, 2, 16):
                raise ValueError(WAV_FORMAT_ERROR)
            valid_format = True
        elif tag == b"data":
            if not valid_format:
                raise ValueError(WAV_FORMAT_ERROR)
            if size % 2:
                raise ValueError("WAV data must contain whole 16-bit samples")
            if end > riff_end:
                raise ValueError("truncated WAV data")
            return size // 2
        source.seek(end + size % 2)
    raise ValueError("fmt chunk and/or data chunk missing")


def read_pcm(source, samples):
    pcm = source.read(samples * 2)
    if len(pcm) != samples * 2:
        raise ValueError("truncated WAV data")
    return pcm


def write_wav(destination, pcm):
    if isinstance(destination, os.PathLike):
        destination = os.fspath(destination)
    with wave.open(destination, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
