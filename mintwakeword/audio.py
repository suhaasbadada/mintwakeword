"""Shared frontend and lossless WAV I/O."""

import wave

import numpy as np

RATE = 16000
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


def check_wav(wav, rates=(RATE,)):
    if (wav.getnchannels() != 1 or wav.getsampwidth() != 2
            or wav.getframerate() not in rates or wav.getcomptype() != "NONE"):
        raise ValueError(f"expected mono 16-bit PCM WAV at {' or '.join(map(str, rates))} Hz")


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
