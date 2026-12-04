"""Replay a speaker-disjoint, phrase-annotated benchmark at a fixed threshold."""

import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path

from .audio import RATE, read_pcm, wav_samples
from .detect import scan_wav_stream
from .package import MAX_BYTES, Wake


PILOT_RIVALS = {
    "hey nova": ("hey noah", "hey nora", "hey nola"),
    "hey luna": ("hey luma", "hey luca", "hey lulu"),
    "hey max": ("hey mac", "hey matt", "hey maps"),
    "hey neo": ("hey leo", "hey neil", "hey nia"),
    "hey mycroft": ("hey minecraft", "hey microsoft"),
    "hey copernicus": ("hey copernican", "hey copenhagen"),
}
PILOT_COMMAND = "turn on the lights"


def _prompt(text):
    return " ".join(text.casefold().rstrip(".!?").split())


def match(ends, emissions, early, late):
    """Match the earliest available annotation to each event, at most once."""
    remaining = deque(ends)
    delays = []
    for emitted in sorted(emissions):
        while remaining and remaining[0] + late < emitted:
            remaining.popleft()
        if remaining and remaining[0] - early <= emitted:
            delays.append(emitted - remaining.popleft())
    return delays


def upper_95(count, hours):
    """Conservative one-sided bound under a Poisson counting model."""
    if not hours:
        return None
    limit = -math.log(0.05)
    if not count:
        return limit / hours
    # Invert the Poisson lower-tail Chernoff bound for the expected count.
    lo, hi = float(count), 2 * (count + limit)
    for _ in range(54):
        mid = (lo + hi) / 2
        if (mid - count) - count * math.log(mid / count) < limit:
            lo = mid
        else:
            hi = mid
    return hi / hours


def _digest(wav):
    count = remaining = wav_samples(wav)
    if not count:
        raise ValueError("empty recording")
    digest = hashlib.sha256()
    while remaining:
        n = min(remaining, 65536)
        digest.update(read_pcm(wav, n))
        remaining -= n
    wav.seek(0)
    return count / RATE, digest.digest()


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value.strip()


def _manifest_records(path):
    """Yield validated replay inputs with their original row and audio identity."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty JSON array of recordings")
    speakers, digests = {}, set()
    for index, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            recording = path.parent / _text(row, "wav")
            split, kind = _text(row, "split"), _text(row, "kind")
            if split not in ("dev", "test") or kind not in ("positive", "near_miss", "background"):
                raise ValueError("invalid split or kind")
            accent = "unspecified"
            if "accent" in row:
                accent = _text(row, "accent")
            if kind != "background" or "speaker" in row:
                speaker = _text(row, "speaker")
                if speakers.setdefault(speaker, split) != split:
                    raise ValueError(f"speaker {speaker!r} appears in both splits")
            with recording.open("rb") as wav:
                seconds, digest = _digest(wav)
            if digest in digests:
                raise ValueError("duplicate PCM audio")
            digests.add(digest)
            ends = row.get("ends_s", [])
            if (not isinstance(ends, list) or bool(ends) != (kind == "positive")
                    or any(type(t) not in (int, float) or not 0 < t <= seconds for t in ends)
                    or any(a >= b for a, b in zip(ends, ends[1:]))):
                raise ValueError("positive ends_s must be strictly increasing times inside the recording; negatives have none")
            spoken = _prompt(_text(row, "spoken")) if "spoken" in row else None
            yield (recording, split, kind, accent, ends, spoken), row, seconds, digest
        except (OSError, ValueError) as exc:
            raise ValueError(f"manifest row {index}: {exc}") from exc


def _manifest(path):
    for replay_input, _, _, _ in _manifest_records(path):
        yield replay_input


def _summary(rows):
    target_count = false_wakes = unmatched = near_clips = near_accepts = 0
    seconds = 0.0
    delays = []
    for kind, length, ends, events, matched in rows:
        if kind == "positive":
            target_count += len(ends)
            delays.extend(matched)
            unmatched += len(events) - len(matched)
        elif kind == "near_miss":
            near_clips += 1
            near_accepts += bool(events)
        else:
            seconds += length
            false_wakes += len(events)
    hours = seconds / 3600
    delays.sort()
    misses = target_count - len(delays)
    return dict(targets=target_count, misses=misses,
                miss_rate=misses / target_count if target_count else None,
                unmatched_positive_wakes=unmatched,
                phrase_end_p95_s=delays[math.ceil(0.95 * len(delays)) - 1] if delays else None,
                near_miss_clips=near_clips, near_miss_false_accepts=near_accepts,
                background_hours=hours, background_false_wakes=false_wakes,
                false_wakes_per_hour=false_wakes / hours if hours else None,
                false_wakes_per_hour_upper_95=upper_95(false_wakes, hours))


def pilot_prompts(target):
    target = _prompt(target)
    if target not in PILOT_RIVALS:
        raise ValueError(f"pilot phrase must be one of: {', '.join(PILOT_RIVALS)}")
    rivals = PILOT_RIVALS[target]
    return {"positive": (target, f"{target} {PILOT_COMMAND}"),
            "near_miss": (*rivals, f"{rivals[0]} {PILOT_COMMAND}")}


def _pilot_coverage(rows, target):
    required = pilot_prompts(target)
    for index, (_, _, kind, _, ends, _) in enumerate(rows, 1):
        if kind == "positive" and len(ends) != 1:
            raise ValueError(f"pilot positive split row {index} requires exactly one phrase end in ends_s")
    for kind, listed in required.items():
        expected = set(listed)
        prompts = {spoken for _, _, label, _, _, spoken in rows if label == kind}
        if prompts - expected:
            raise ValueError(f"pilot {kind} rows require a listed spoken prompt")
        if missing := expected - prompts:
            raise ValueError(f"missing pilot {kind} prompts: {', '.join(sorted(missing))}")
    return _prompt(target)


def pilot_gate(report):
    """Check numeric pilot criteria, not corpus provenance or hardware readiness."""
    if report['split'] != 'test' or not report.get('pilot_target'):
        raise ValueError('pilot gate requires the test split and pilot prompt coverage')
    metrics = report['overall']
    checks = {}
    for key, limit, minimum in (
        ('targets', 30, True),
        ('background_hours', 20, True),
        ('miss_rate', .15, False),
        ('false_wakes_per_hour_upper_95', .5, False),
        ('phrase_end_p95_s', .5, False),
    ):
        value = metrics[key]
        passed = value is not None and math.isfinite(value) and (value >= limit if minimum else value <= limit)
        checks[key] = dict(value=value, limit=limit, comparison='>=' if minimum else '<=', passed=passed)
    return dict(passed=all(check['passed'] for check in checks.values()), checks=checks)


def run(manifest, split, replay, *, early=0.2, late=1.0, pilot_target=None, details=False):
    """Replay one split using a callback returning (duration, emitted times)."""
    if split not in ("dev", "test") or not all(math.isfinite(t) and t >= 0 for t in (early, late)):
        raise ValueError("invalid split or matching window")
    inputs = [row for row in _manifest(Path(manifest)) if row[1] == split]
    if not inputs:
        raise ValueError(f"no recordings for split {split!r}")
    if pilot_target is not None:
        pilot_target = _pilot_coverage(inputs, pilot_target)
    rows, groups, prompts = [], defaultdict(list), defaultdict(list)
    recordings = []
    for index, (recording, _, kind, accent, ends, spoken) in enumerate(inputs, 1):
        duration, emissions = replay(recording)
        events = list(emissions)
        row = (kind, duration, ends, events, match(ends, events, early, late))
        rows.append(row)
        groups[accent].append(row)
        if spoken is not None:
            prompts[spoken].append(row)
        if details:
            recordings.append(dict(split_row=index, kind=kind, duration_s=duration,
                                   ends_s=ends, emitted_s=sorted(events), matched_delays_s=row[-1]))
    report = dict(split=split, early_s=early, late_s=late, overall=_summary(rows),
                  by_accent={name: _summary(group) for name, group in groups.items()})
    if prompts:
        report["by_prompt"] = {name: _summary(group) for name, group in prompts.items()}
    if pilot_target is not None:
        report["pilot_target"] = pilot_target
    if details:
        report['recordings'] = recordings
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--pilot", action="store_true", help="require pilot prompts for the package's phrase")
    parser.add_argument('--gate', action='store_true', help='check numeric pilot criteria (requires --split test --pilot)')
    parser.add_argument('--details', action='store_true', help='include wake timings per recording without file paths')
    args = parser.parse_args()
    if args.gate and (not args.pilot or args.split != 'test'):
        parser.error('--gate requires --split test --pilot')
    try:
        with args.package.open("rb") as package:
            package_bytes = package.read(MAX_BYTES + 1)
        wake = Wake._decode(package_bytes)

        def replay(path):
            with path.open("rb") as wav:
                duration, _, events = scan_wav_stream(wake, wav)
            return duration, (event.emitted_s for event in events)

        pilot_target = _text(wake.metadata, "phrase") if args.pilot else None
        report = run(args.manifest, args.split, replay, pilot_target=pilot_target, details=args.details)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"benchmark: {exc}\n")
    report.update(package_sha256=hashlib.sha256(package_bytes).hexdigest(), threshold=wake.threshold)
    if args.gate:
        report['pilot_gate'] = pilot_gate(report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.gate and not report['pilot_gate']['passed']:
        parser.exit(1)


if __name__ == "__main__":
    main()
