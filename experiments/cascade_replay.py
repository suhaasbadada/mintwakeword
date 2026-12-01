"""Test whether phoneme verification makes wider keyword search useful."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from experiments.contrastive_replay import Detector, emissions, scores
from experiments.frozen_replay import open_spotter, replay
from experiments.phoneme_replay import audio
from mintwakeword.audio import RATE


@dataclass(frozen=True)
class Trial:
    phrase: str
    speaker: str
    positive: bool
    narrow: bool
    wide: bool
    phoneme: float | None


def compare(trials, *, calibration=None, independent_phones=False):
    if not trials:
        raise ValueError('no trials')
    if calibration is not None and {r.speaker for r in trials} & {r.speaker for r in calibration}:
        raise ValueError('calibration and evaluation speakers must be disjoint')
    methods = ('narrow', 'wide', 'cascade')
    if independent_phones:
        methods += ('phones_only', 'independent_rescue')
    result = defaultdict(lambda: {m: dict(hits=0, false_accepts=0) for m in methods})
    thresholds = {}
    for row in trials:
        key = row.phrase, row.speaker
        if key not in thresholds:
            negatives = [r.phoneme for r in (trials if calibration is None else calibration)
                         if not r.positive and r.phrase != row.phrase
                         and r.speaker != row.speaker and r.phoneme is not None]
            if not negatives or any(math.isnan(s) for s in negatives):
                raise ValueError(f'{key}: missing or invalid calibration negative scores')
            thresholds[key] = max(negatives)
        if (independent_phones or (row.wide and not row.narrow)) and (
            row.phoneme is None or math.isnan(row.phoneme)
        ):
            raise ValueError(f'{key}: missing or invalid phoneme score')
        phone_hit = row.phoneme is not None and row.phoneme > thresholds[key]
        accepted = row.narrow or (row.wide and phone_hit)
        count = 'hits' if row.positive else 'false_accepts'
        decisions = (row.narrow, row.wide, accepted)
        if independent_phones:
            decisions += (phone_hit, row.narrow or phone_hit)
        for method, hit in zip(methods, decisions, strict=True):
            result[row.phrase][method][count] += int(hit)
    return dict(result)


def candidate_window(samples, event):
    """Use only real audio available by the first candidate's emission."""
    end = min(len(samples), math.floor(event['emitted_s'] * RATE))
    times = event.get('token_times_s', [])
    if (not times or not all(math.isfinite(t) and 0 <= t <= end / RATE for t in times)
            or any(a > b for a, b in zip(times, times[1:]))):
        return samples[:end]
    left = max(0, math.floor((times[0] - .20) * RATE))
    right = min(end, math.ceil((times[-1] + .25) * RATE))
    return samples[left:right] if right - left >= RATE // 5 else samples[:end]


def collect(model, manifest, detector, *, window='clip', score_all=False):
    data = json.loads(manifest.read_text())
    trials = []
    for phrase, spec in data['phrases'].items():
        targets = [detector.tokens(p) for p in spec['phones']]
        rivals = [detector.tokens(p) for p in spec['rivals'].values()]
        if not targets or not rivals or set(targets) & set(rivals):
            raise ValueError('each phrase needs one or more pronunciations and distinct rivals')
        with open_spotter(model, [phrase], beam=4) as narrow, open_spotter(model, [phrase], beam=12) as wide:
            for row in data['clips']:
                if row['phrase'] != phrase:
                    continue
                path = manifest.parent / row['wav']
                score = None
                short = bool(replay(narrow, path)['events'])
                candidates = replay(wide, path, include_timestamps=window == 'candidate')['events']
                broad = bool(candidates)
                # Calibration uses all negative clips. At test time only extra
                # wide-beam candidates would need the second encoder.
                if score_all or not row['positive'] or (broad and not short):
                    samples = audio(path)
                    if window == 'candidate' and broad:
                        samples = candidate_window(samples, candidates[0])
                    score = -math.inf
                    if len(samples) >= RATE // 5:
                        probs, blank = emissions(detector, samples)
                        score = scores(probs, targets, rivals, blank=blank)['contrast'] / len(targets[0])
                trials.append(Trial(phrase, row['speaker'], row['positive'], short, broad, score))
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('model', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--calibration', type=Path, help='separate manifest with disjoint speaker IDs')
    parser.add_argument('--window', choices=('clip', 'candidate'), default='clip')
    parser.add_argument('--independent-phones', action='store_true',
                        help='compare a whole-clip phoneme pass that can accept without a search hit')
    args = parser.parse_args()
    if args.independent_phones and args.window != 'clip':
        parser.error('independent phoneme replay requires whole-clip scoring')
    detector = Detector()
    calibration = collect(args.model, args.calibration, detector, window=args.window) if args.calibration else None
    trials = collect(args.model, args.manifest, detector, window=args.window, score_all=args.independent_phones)
    print(json.dumps(compare(trials, calibration=calibration, independent_phones=args.independent_phones),
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
