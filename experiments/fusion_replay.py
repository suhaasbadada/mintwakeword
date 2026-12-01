"""Evaluate score fusion without calibrating on the test phrase or speaker."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean, pstdev


METHODS = ('phoneme', 'whisper', 'fusion')


@dataclass(frozen=True)
class Trial:
    phrase: str
    speaker: str
    positive: bool
    phoneme: float
    whisper: float


def compare(trials):
    """Hold out each phrase/speaker pair, excluding both groups from calibration."""
    if any(type(r.positive) is not bool or not all(map(math.isfinite, (r.phoneme, r.whisper))) for r in trials):
        raise ValueError('each trial needs a Boolean label and finite model scores')
    by_phrase = {}
    folds = []
    for phrase, speaker in sorted({(r.phrase, r.speaker) for r in trials}):
        dev = [r for r in trials if r.phrase != phrase and r.speaker != speaker]
        test = [r for r in trials if r.phrase == phrase and r.speaker == speaker]
        negatives = [r for r in dev if not r.positive]
        if not negatives or not any(r.positive for r in dev) or len({r.positive for r in test}) != 2:
            raise ValueError(f'{phrase}/{speaker}: calibration and test each need positives and negatives')

        axes = {}
        for method in METHODS[:2]:
            values = [getattr(r, method) for r in negatives]
            axes[method] = (mean(values), max(pstdev(values), 1.0))

        def score(row, method):
            if method != 'fusion':
                return getattr(row, method)
            return mean((getattr(row, axis) - center) / scale for axis, (center, scale) in axes.items())

        thresholds = {m: max(score(r, m) for r in negatives) for m in METHODS}
        folds.append(dict(phrase=phrase, speaker=speaker, thresholds=thresholds))
        results = by_phrase.setdefault(phrase, {m: dict(hits=0, positives=0, false_accepts=0, negatives=0)
                                                for m in METHODS})
        for row in test:
            for method, counts in results.items():
                # Strict > rejects even a repeat of the strongest calibration negative.
                accepted = score(row, method) > thresholds[method]
                counts['positives' if row.positive else 'negatives'] += 1
                counts['hits' if row.positive else 'false_accepts'] += int(accepted)
    if not folds:
        raise ValueError('no trials')
    return dict(phrases=by_phrase, folds=folds)


def score_manifest(manifest, *, secondary='whisper'):
    from experiments.contrastive_replay import Detector, emissions, scores
    from experiments.phoneme_replay import audio
    from experiments.whisper_prefix import PrefixScorer

    data = json.loads(manifest.read_text())
    detector = Detector()
    # Share both acoustic models across all phrases and clips.
    def compile_profiles(encoder):
        profiles = {phrase: ([encoder.tokens(p) for p in spec['phones']],
                             [encoder.tokens(p) for p in spec['rivals'].values()])
                    for phrase, spec in data['phrases'].items()}
        if any(not targets or not rivals or set(targets) & set(rivals) for targets, rivals in profiles.values()):
            raise ValueError('each phrase needs a pronunciation and distinct, nonempty rivals')
        return profiles

    profiles = compile_profiles(detector)
    if secondary == 'english-phones':
        from experiments.english_phoneme import EnglishDetector

        english = EnglishDetector()
        english_profiles = compile_profiles(english)
    elif secondary == 'whisper':
        whisper = PrefixScorer(sorted(data['phrases']))
    elif secondary == 'rate-bank':
        from experiments.rate_bank import RATE_RATIOS, resample_at_rate
    else:
        raise ValueError(f'unknown secondary branch: {secondary}')
    for row in data['clips']:
        phrase = row['phrase']
        samples = audio(manifest.parent / row['wav'])
        logits, blank = emissions(detector, samples)
        targets, rivals = profiles[phrase]
        phones = scores(logits, targets, rivals, blank=blank)['contrast'] / len(targets[0])
        if secondary == 'english-phones':
            other_logits, other_blank = english.emissions(samples)
            targets, rivals = english_profiles[phrase]
            other = scores(other_logits, targets, rivals, blank=other_blank)['contrast'] / len(targets[0])
        elif secondary == 'whisper':
            other = whisper.score(samples, phrases=[phrase])[phrase] / len(whisper.candidates[phrase])
        else:
            other = phones
            for ratio in RATE_RATIOS:
                changed, changed_blank = emissions(detector, resample_at_rate(samples, ratio))
                adjusted = scores(changed, targets, rivals, blank=changed_blank)['contrast'] / len(targets[0])
                other = max(other, adjusted)
        yield Trial(phrase, row['speaker'], row['positive'], clamp(phones), clamp(other))


def clamp(score):
    # Bound the effect of numerically impossible hypotheses on the calibration scale.
    if math.isnan(score):
        raise ValueError('NaN from model')
    return max(-100., min(100., score))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--secondary', choices=('whisper', 'english-phones', 'rate-bank'), default='whisper')
    parser.add_argument('--scores-out', type=Path, help='save per-clip scores without audio')
    args = parser.parse_args()
    trials = list(score_manifest(args.manifest, secondary=args.secondary))
    report = compare(trials)
    if args.secondary != 'whisper':
        for result in [*report['phrases'].values(), *(fold['thresholds'] for fold in report['folds'])]:
            result[args.secondary] = result.pop('whisper')
    print(json.dumps(report, indent=2))
    if args.scores_out:
        with args.scores_out.open('x') as out:
            json.dump([dict(phrase=r.phrase, speaker=r.speaker, positive=r.positive, phoneme=r.phoneme,
                            **{args.secondary: r.whisper}) for r in trials], out, indent=2)


if __name__ == '__main__':
    main()
