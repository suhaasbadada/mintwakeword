"""Compare two wake detectors on identical annotated development streams."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

from mintwakeword.audio import RATE, wav_samples
from mintwakeword.benchmark import _manifest, _summary


def matches(ends, events, early=.2, late=1.):
    remaining = deque(enumerate(ends))
    result = {}
    for event in sorted(events):
        while remaining and remaining[0][1] + late < event:
            remaining.popleft()
        if remaining and remaining[0][1] - early <= event:
            i, end = remaining.popleft()
            result[i] = event - end
    return result


def read_trace(replay, path, duration):
    start = perf_counter()
    result = replay(path)
    elapsed = perf_counter() - start
    reported = result['duration_s']
    # The Rust CLI reports durations to the nearest millisecond.
    if type(reported) not in (int, float) or not math.isfinite(reported) or abs(reported - duration) > .001:
        raise ValueError('detector duration does not match the input WAV')
    events = [e['emitted_s'] for e in result['events'] if not e.get('in_padding', False)]
    if any(type(t) not in (int, float) or not 0 <= t <= duration + .001 for t in events):
        raise ValueError('detector emission is outside the input audio')
    return events, elapsed


def compare(manifest, baseline, candidate, *, max_seconds=3600):
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('audio budget must be positive and finite')
    inputs = []
    audio_seconds = 0.
    for path, split, kind, _, ends, _ in _manifest(manifest):
        if split != 'dev':
            continue
        with path.open('rb') as wav:
            duration = wav_samples(wav) / RATE
        audio_seconds += duration
        if audio_seconds > max_seconds:
            raise ValueError('development manifest exceeds audio budget')
        inputs.append((path, kind, ends, duration))
    if not inputs:
        raise ValueError('manifest has no development streams')
    reports = {'baseline': [], 'candidate': []}
    seconds = dict.fromkeys(reports, 0.)
    paired = dict(recovered=0, lost=0, shared=0, both_missed=0,
                  added_near_miss_accepts=0, removed_near_miss_accepts=0)
    for path, kind, ends, duration in inputs:
        seen = {}
        for key, replay in [('baseline', baseline), ('candidate', candidate)]:
            events, elapsed = read_trace(replay, path, duration)
            matched = matches(ends, events)
            seconds[key] += elapsed
            reports[key].append((kind, duration, ends, events, list(matched.values())))
            seen[key] = set(matched) if kind == 'positive' else bool(events)
        base, new = seen['baseline'], seen['candidate']
        if kind == 'positive':
            paired['recovered'] += len(new - base)
            paired['lost'] += len(base - new)
            paired['shared'] += len(base & new)
            paired['both_missed'] += len(ends) - len(base | new)
        elif kind == 'near_miss':
            paired['added_near_miss_accepts'] += new and not base
            paired['removed_near_miss_accepts'] += base and not new
    summaries = {key: _summary(rows) for key, rows in reports.items()}
    for metric in ('unmatched_positive_wakes', 'background_false_wakes'):
        paired[metric + '_delta'] = summaries['candidate'][metric] - summaries['baseline'][metric]
    return dict(split='dev', streams=len(inputs), audio_seconds=audio_seconds, paired=paired,
                baseline=summaries['baseline'], candidate=summaries['candidate'],
                replay_wall_seconds=seconds,
                wall_to_audio_ratio={key: elapsed / audio_seconds for key, elapsed in seconds.items()})


def adapter(argv, timeout):
    if not isinstance(argv, list) or not argv or any(not isinstance(a, str) or not a for a in argv):
        raise ValueError('adapter must be a nonempty JSON array of arguments')

    def replay(path):
        result = subprocess.run([*argv, str(path)], check=True, capture_output=True, text=True, timeout=timeout)
        return json.loads(result.stdout)

    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--baseline', type=json.loads, required=True, help='adapter argv as JSON; WAV argument appended')
    parser.add_argument('--candidate', type=json.loads, required=True, help='adapter argv as JSON; WAV argument appended')
    parser.add_argument('--timeout', type=float, default=120., help='wall seconds allowed per adapter per WAV')
    parser.add_argument('--max-audio-seconds', type=float, default=3600.)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('timeout must be positive and finite')
    try:
        result = compare(args.manifest, adapter(args.baseline, args.timeout),
                         adapter(args.candidate, args.timeout), max_seconds=args.max_audio_seconds)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f'paired replay: {exc}\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
