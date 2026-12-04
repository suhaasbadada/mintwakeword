"""Compare v1 cepstral mean subtraction with variance normalization in memory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mintwakeword.audio import features, read_pcm, wav_samples
from mintwakeword.detect import Detector
from mintwakeword.generate import compile_phrase
from mintwakeword.package import Wake


def cmvn(frames):
    centered = frames - frames.mean(axis=-2, keepdims=True)
    # Floor the standard deviation to avoid amplifying nearly flat coefficients.
    scale = np.maximum(np.sqrt(np.mean(centered ** 2, axis=-2, keepdims=True)), 0.5)
    return np.clip(np.rint(8 * centered / scale), -127, 127).astype(np.int8)


class VarianceProbe(Detector):
    _quantize = staticmethod(cmvn)


def summarize(positives, controls, budget):
    """Best observed recall at an in-sample clip false-accept budget; ties reject."""
    if not positives or not 0 <= budget < len(controls):
        raise ValueError('need positives and more controls than the false-accept budget')
    boundary = sorted(controls)[budget]
    return dict(boundary_exclusive=boundary if np.isfinite(boundary) else None,
                hits=sum(x < boundary for x in positives), targets=len(positives),
                false_accepts=sum(x < boundary for x in controls), controls=len(controls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phrase', required=True)
    parser.add_argument('--phones', required=True)
    parser.add_argument('--voice', default='kal16', choices=('kal16', 'awb'))
    parser.add_argument('--positive', required=True, nargs='+', type=Path)
    parser.add_argument('--control', required=True, nargs='+', type=Path)
    args = parser.parse_args()
    wake, reference = compile_phrase(args.phrase, args.phones, voice=args.voice)
    variant = Wake(wake.metadata, cmvn(features(reference)[0]), wake.threshold)
    seen = {}
    results = {label: [[], []] for label in ('positive', 'control')}
    for label, paths in (('positive', args.positive), ('control', args.control)):
        for path in sorted(paths):
            with path.open('rb') as wav:
                pcm = read_pcm(wav, wav_samples(wav))
            digest = hashlib.sha256(pcm).digest()
            if digest in seen:
                if seen[digest] != label:
                    parser.error('same PCM appears in both classes')
                continue
            seen[digest] = label
            for scores, detector in zip(results[label], (Detector(wake), VarianceProbe(variant)), strict=True):
                detector.feed(pcm)
                detector.finish()
                scores.append(float('inf') if detector.best_distance is None else detector.best_distance)
    budgets = sorted({0, len(results['control'][0]) // 100})
    print(json.dumps({name: {limit: summarize(results['positive'][i], results['control'][i], limit)
                             for limit in budgets}
                      for i, name in enumerate(('mean_only', 'cmvn'))}, indent=2))


if __name__ == '__main__':
    main()
