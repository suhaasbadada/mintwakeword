"""Compare single-pronunciation, variant-union and rival-aware CTC on the same logits."""

import argparse
from itertools import groupby
import json
import math
from pathlib import Path

from experiments.ctc_score import OccurrenceStream
from experiments.phoneme_replay import audio
from experiments.pronunciation_preview import Detector, RATE


def scores(log_probs, targets, rivals, *, blank, chunk_frames=None):
    def measure(variants):
        stream = OccurrenceStream(variants, vocab_size=log_probs.shape[1], blank=blank)
        if chunk_frames is None or not len(log_probs):
            return stream.feed(log_probs)
        for start in range(0, len(log_probs), chunk_frames):
            result = stream.feed(log_probs[start:start + chunk_frames])
        return result

    canonical = measure((targets[0],))
    union = measure(targets)
    rival = max(measure((r,)) for r in rivals)
    # Rival evidence can veto but never boost otherwise weak target evidence.
    contrast = union - (rival - union) if math.isfinite(union) and rival > union else union
    return dict(canonical=canonical, union=union, rival=rival, contrast=contrast)


def emissions(detector, samples):
    torch, extractor, model = detector.engine
    with torch.inference_mode():
        inputs = extractor(samples, sampling_rate=RATE, return_tensors='pt')
        probs = model(**inputs).logits[0].log_softmax(-1).numpy()
    return probs, model.config.pad_token_id


def greedy_phones(log_probs, blank, labels):
    """Collapse repeats before removing blanks, as in CTC decoding."""
    return [labels[token] for token, _ in groupby(log_probs.argmax(axis=1)) if token != blank]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--target', action='append', required=True, help='Flite phones; first is canonical')
    parser.add_argument('--rival', action='append', required=True, help='Flite phones for a close negative')
    parser.add_argument('--chunk-frames', type=int, help='feed already-computed acoustic frames in chunks')
    parser.add_argument('--greedy', action='store_true', help='include the collapsed top phone path for diagnosis')
    parser.add_argument('wavs', nargs='+', type=Path)
    args = parser.parse_args()
    if args.chunk_frames is not None and args.chunk_frames < 1:
        parser.error('--chunk-frames must be positive')
    detector = Detector()
    try:
        targets, rivals = ([detector.tokens(p) for p in group] for group in (args.target, args.rival))
        if set(targets) & set(rivals):
            raise ValueError('a rival cannot have the same phone sequence as a target')
    except ValueError as exc:
        parser.error(str(exc))
    labels = {token: phone for phone, token in detector.vocabulary.items()} if args.greedy else None
    for path in args.wavs:
        probs, blank = emissions(detector, audio(path))
        result = scores(probs, targets, rivals, blank=blank, chunk_frames=args.chunk_frames)
        row = dict(wav=str(path), **{k: v if math.isfinite(v) else str(v) for k, v in result.items()})
        if labels is not None:
            row['greedy_phones'] = greedy_phones(probs, blank, labels)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
