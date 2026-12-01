"""Bounded-window streaming detector: lower distances are better."""

from dataclasses import dataclass

import numpy as np

from .audio import DIMS, FRAME, HOP, RATE, features, quantize, read_pcm, wav_samples
from .package import Wake, check_template, check_threshold

BLOCK = 16  # Feature hops; independent of the caller's PCM chunk sizes.
SCAN_HOPS = 2
COOLDOWN = 150
INF = 1 << 30


def dtw(template, windows):
    """Symmetric step weights (2 diagonal, 1 axial); normalized by M+N."""
    t = template.astype(np.int32)
    w = windows.astype(np.int32)
    m, n = len(t), w.shape[1]
    # B × M × N squared Euclidean costs without a B × M × N × D temporary.
    cost = ((t*t).sum(axis=1, dtype=np.int32)[None, :, None]
            + (w*w).sum(axis=2, dtype=np.int32)[:, None, :] - 2 * (t @ w.transpose(0, 2, 1)))
    old = np.full((len(w), m + 1), INF, np.int32)
    prev = old.copy()
    prev[:, 1] = 2 * cost[:, 0, 0]
    diagonal_band = max(3, (n + 5) // 6)
    for k in range(1, m+n-1):
        i = np.arange(max(0, k-n+1), min(m-1, k)+1)
        j = k - i
        valid = np.abs(j * (m-1) - i * (n-1)) <= diagonal_band * (m-1)
        i, j = i[valid], j[valid]
        local = cost[:, i, j]
        axial = np.minimum(prev[:, i], prev[:, i+1])
        cur = np.full_like(prev, INF)
        cur[:, i+1] = np.minimum(np.minimum(axial + local, old[:, i] + 2 * local), INF)
        old, prev = prev, cur
    return prev[:, m] / ((m+n) * DIMS * 64)


@dataclass(frozen=True)
class Event:
    start_s: float
    end_s: float
    emitted_s: float
    distance: float


class Detector:
    """Push mono 16 kHz little-endian PCM16 bytes, call finish once per stream."""

    def __init__(self, wake: Wake, threshold=None):
        stored_threshold = check_threshold(wake.threshold)
        self.threshold = stored_threshold if threshold is None else check_threshold(threshold)
        self._template = check_template(wake.template).copy()
        m = len(self._template)
        self._lengths = tuple((m*r + 50)//100 for r in (70, 85, 100, 115, 130, 145))
        self._pending = bytearray()
        self._history = np.empty((0, DIMS))
        self._energy = np.empty(0)
        self._frames = 0
        self._next_trigger = 0
        self._closed = False
        self.best_distance = None

    def feed(self, pcm: bytes):
        """Process one batch at a time without copying the whole input buffer."""
        if self._closed:
            raise ValueError("detector is finished")
        if len(pcm) % 2:
            raise ValueError("PCM chunks must contain whole 16-bit samples")
        pcm = memoryview(pcm)
        need = (FRAME + (BLOCK - 1) * HOP) * 2
        events = []
        offset = 0
        while offset < len(pcm):
            end = min(len(pcm), offset + need - len(self._pending))
            self._pending.extend(pcm[offset:end])
            if len(self._pending) == need:
                events.extend(self._consume(bytes(self._pending)))
                del self._pending[:BLOCK * HOP * 2]
            offset = end
        return events

    def finish(self):
        if self._closed:
            raise ValueError("detector is finished")
        self._closed = True
        events = self._consume(bytes(self._pending))
        self._pending.clear()
        return events

    def _consume(self, pcm):
        f, energy = features(np.frombuffer(pcm, dtype="<i2"))
        if not len(f):
            return []
        history = np.concatenate((self._history, f))
        powers = np.concatenate((self._energy, energy))
        base = self._frames - len(self._history)
        tail = len(history) - 1
        ends = np.arange(len(self._history), len(history))
        ends = ends[(ends + base) % SCAN_HOPS == 0]
        scores = np.full(len(ends), np.inf)
        lengths = np.zeros(len(ends), dtype=int)
        for n in self._lengths:
            ix = np.flatnonzero(ends >= n-1)
            starts = ends[ix] - n+1
            indices = starts[:, None] + np.arange(n)
            # Keep interior quiet phones; reject windows with too little signal.
            live = (powers[indices] >= 1e-6).mean(axis=1) >= 0.4
            if not np.any(live):
                continue
            ix = ix[live]
            score = dtw(self._template, quantize(history[indices[live]]))
            better = score < scores[ix]
            scores[ix[better]] = score[better]
            lengths[ix[better]] = n
        emitted = ((base + tail) * HOP + FRAME) / RATE
        events = []
        for end, score, length in zip(ends + base, scores, lengths):
            if np.isfinite(score) and (self.best_distance is None or score < self.best_distance):
                self.best_distance = float(score)
            if score <= self.threshold and end >= self._next_trigger:
                events.append(Event((int(end) - int(length) + 1) * HOP / RATE,
                                    (int(end) * HOP + FRAME) / RATE, emitted, float(score)))
                self._next_trigger = end + max(COOLDOWN, self._lengths[-1])
        self._frames += len(f)
        self._history = history[-self._lengths[-1]+1:]
        self._energy = powers[-self._lengths[-1]+1:]
        return events


def scan_wav(wake, path, threshold=None):
    with open(path, "rb") as wav:
        return scan_wav_stream(wake, wav, threshold)


def scan_wav_stream(wake, wav, threshold=None):
    detector = Detector(wake, threshold)
    events = []
    remaining = wav_samples(wav)
    seconds = remaining / RATE
    while remaining:
        n = min(remaining, 4096)
        events.extend(detector.feed(read_pcm(wav, n)))
        remaining -= n
    events.extend(detector.finish())
    return seconds, detector.best_distance, events
