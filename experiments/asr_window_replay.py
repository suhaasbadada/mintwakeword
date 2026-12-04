"""Research reference: match offline ASR on fixed-hop causal audio windows."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.asr_replay import contains_phrase, transcribe, words
from mintwakeword.audio import RATE, read_pcm, wav_samples
from mintwakeword.benchmark import run as benchmark


def replay(path, detect, *, window_ms=2000, hop_ms=400):
    if not 200 <= hop_ms <= window_ms <= 8000:
        raise ValueError('use 200 <= hop-ms <= window-ms <= 8000')
    window, hop = RATE * window_ms // 1000, RATE * hop_ms // 1000
    tail = np.empty(0, dtype=np.float32)
    events = []
    windows = delivered = 0
    decode_seconds = 0.0
    previous_hit = False
    with path.open('rb') as wav:
        count = wav_samples(wav)
        if not count:
            raise ValueError('empty recording')
        # No special EOF decode: it would give pre-cut clips an oracle boundary.
        while delivered + hop <= count:
            samples = np.frombuffer(read_pcm(wav, hop), dtype='<i2').astype(np.float32) / 32768
            tail = np.concatenate((tail, samples))[-window:]
            delivered += hop
            start = time.perf_counter()
            hit = detect(tail)
            decode_seconds += time.perf_counter() - start
            windows += 1
            # Consecutive overlapping matches are one event. This can merge rapid repeats.
            if hit and not previous_hit:
                events.append(delivered / RATE)
            previous_hit = hit
    return count / RATE, events, windows, decode_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('model', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--phrase', required=True)
    parser.add_argument('--split', required=True, choices=('dev', 'test'))
    parser.add_argument('--window-ms', type=int, default=2000)
    parser.add_argument('--hop-ms', type=int, default=400)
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
    stats = dict(windows=0, decode_wall_s=0.0, audio_s=0.0)

    def run_recording(path):
        duration, events, windows, seconds = replay(
            path, lambda samples: contains_phrase(transcribe(model, samples), phrase),
            window_ms=args.window_ms, hop_ms=args.hop_ms,
        )
        stats['windows'] += windows
        stats['decode_wall_s'] += seconds
        stats['audio_s'] += duration
        return duration, events

    try:
        report = benchmark(args.manifest, args.split, run_recording, details=args.details)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    report.update(detector='asr-window-reference', phrase=' '.join(phrase),
                  window_ms=args.window_ms, hop_ms=args.hop_ms, work=stats,
                  event_clock='audio delivery only; excludes decode time and backlog')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
