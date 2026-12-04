"""Research reference: match offline ASR on fixed-hop causal audio windows."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from experiments.asr_replay import contains_phrase, transcribe, words
from mintwakeword.audio import RATE, read_pcm, wav_samples
from mintwakeword.benchmark import run as benchmark


def replay(path, detect, *, window_ms=2000, hop_ms=400, energy_dbfs=None, hold_ms=400):
    if not 200 <= hop_ms <= window_ms <= 8000:
        raise ValueError('use 200 <= hop-ms <= window-ms <= 8000')
    window, hop = RATE * window_ms // 1000, RATE * hop_ms // 1000
    if energy_dbfs is not None and not (
        math.isfinite(energy_dbfs) and -100 <= energy_dbfs <= 0
        and 20 <= hold_ms <= window_ms and hold_ms % 20 == 0
    ):
        raise ValueError('energy gate requires −100 to 0 dBFS and a hold of 20–window-ms in 20 ms steps')
    min_energy = None if energy_dbfs is None else 10 ** (energy_dbfs / 10)
    frame = RATE // 50
    hold = frame * (hold_ms // 20)
    tail = np.empty(0, dtype=np.float32)
    events = []
    windows = skipped = delivered = 0
    decode_seconds = 0.0
    last_hit = None
    with path.open('rb') as wav:
        count = wav_samples(wav)
        if not count:
            raise ValueError('empty recording')
        # No special EOF decode: it would give pre-cut clips an oracle boundary.
        while delivered + hop <= count:
            samples = np.frombuffer(read_pcm(wav, hop), dtype='<i2').astype(np.float32) / 32768
            tail = np.concatenate((tail, samples))[-window:]
            delivered += hop
            if min_energy is not None:
                recent = tail[-min(hold, len(tail) // frame * frame):].reshape(-1, frame)
                if not np.any(np.mean(recent * recent, axis=1) >= min_energy):
                    skipped += 1
                    continue
            start = time.perf_counter()
            hit = detect(tail)
            decode_seconds += time.perf_counter() - start
            windows += 1
            # Consecutive overlapping matches are one event. This can merge rapid repeats.
            # A skipped check isn't a negative decode. Keep the latch until
            # a decoded negative or until the last positive window is gone.
            if hit and (last_hit is None or (delivered - last_hit > hop and delivered - last_hit >= window)):
                events.append(delivered / RATE)
            last_hit = delivered if hit else None
    return count / RATE, events, windows, skipped, decode_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('model', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--phrase', required=True)
    parser.add_argument('--split', required=True, choices=('dev', 'test'))
    parser.add_argument('--window-ms', type=int, default=2000)
    parser.add_argument('--hop-ms', type=int, default=400)
    parser.add_argument('--energy-dbfs', type=float, help='enable a fixed RMS energy gate (not a trained VAD)')
    parser.add_argument('--hold-ms', type=int, default=400, help='look back this far for an energetic 20 ms frame')
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    phrase = words(args.phrase)
    if not phrase or not all((args.model / name).is_file() for name in ('model.bin', 'tokenizer.json')):
        parser.error('supply an English phrase and a local model with a tokenizer')
    if not 200 <= args.hop_ms <= args.window_ms <= 8000:
        parser.error('use 200 <= hop-ms <= window-ms <= 8000')

    from faster_whisper import WhisperModel

    model = WhisperModel(str(args.model), device='cpu', compute_type='int8', cpu_threads=4,
                         local_files_only=True)
    stats = dict(windows=0, skipped_windows=0, decode_wall_s=0.0, audio_s=0.0)

    def run_recording(path):
        duration, events, windows, skipped, seconds = replay(
            path, lambda samples: contains_phrase(transcribe(model, samples), phrase),
            window_ms=args.window_ms, hop_ms=args.hop_ms, energy_dbfs=args.energy_dbfs, hold_ms=args.hold_ms,
        )
        stats['windows'] += windows
        stats['skipped_windows'] += skipped
        stats['decode_wall_s'] += seconds
        stats['audio_s'] += duration
        return duration, events

    try:
        report = benchmark(args.manifest, args.split, run_recording, details=args.details)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report.update(detector='asr-window-reference', phrase=' '.join(phrase),
                  window_ms=args.window_ms, hop_ms=args.hop_ms, work=stats,
                  energy_dbfs=args.energy_dbfs, hold_ms=args.hold_ms if args.energy_dbfs is not None else None,
                  event_clock='audio delivery only; excludes decode time and backlog')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
