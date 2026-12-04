"""Compare wake detectors on a single stream of spliced public human clips."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from experiments.asr_replay import contains_phrase, transcribe, words
from experiments.asr_window_replay import replay as asr_replay
from experiments.frozen_replay import open_spotter, replay as kws_replay
from mintwakeword.audio import RATE, read_pcm, wav_samples


def build_stream(path, positives, controls):
    """Interleave both classes; reserve a gap for emissions, not latency labels."""
    if not positives or len(positives) != len(controls):
        raise ValueError('supply equal, nonempty positive and control lists')
    seen, slots = set(), []
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        cursor = RATE + RATE // 7  # Do not align slots to the decoder hop.
        out.writeframesraw(bytes(cursor * 2))
        for pair in zip(sorted(positives), sorted(controls), strict=True):
            for positive, clip in zip((True, False), pair, strict=True):
                with clip.open('rb') as source:
                    n = wav_samples(source)
                    if not 0 < n <= 8 * RATE:
                        raise ValueError('expected a nonempty clip of at most eight seconds')
                    pcm = read_pcm(source, n)
                digest = sha256(pcm).digest()
                if digest in seen:
                    raise ValueError('duplicate source PCM')
                seen.add(digest)
                gap = 2 * RATE + RATE // 7
                slots.append((positive, cursor, cursor + n + gap))
                out.writeframesraw(pcm)
                out.writeframesraw(bytes(gap * 2))
                cursor += n + gap
    return slots


def tally(slots, events):
    samples = [round(t * RATE) for t in events]
    counts = [sum(start <= s < end for s in samples) for _, start, end in slots]
    summary = {
        'hits': sum(positive and n > 0 for (positive, _, _), n in zip(slots, counts, strict=True)),
        'control_accepts': sum(not positive and n > 0 for (positive, _, _), n in zip(slots, counts, strict=True)),
        'extra_events_in_slots': sum(max(0, n - 1) for n in counts),
        'events_outside_slots': len(samples) - sum(counts),
    }
    return summary, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kws-model', type=Path, required=True)
    parser.add_argument('--asr-model', type=Path, required=True)
    parser.add_argument('--phrase', required=True)
    parser.add_argument('--positive', type=Path, nargs='+', required=True)
    parser.add_argument('--control', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    phrase = words(args.phrase)
    if not phrase or not all((args.asr_model / f).is_file() for f in ('model.bin', 'tokenizer.json')):
        parser.error('supply an English phrase and cached ASR model with a tokenizer')

    from faster_whisper import WhisperModel

    with TemporaryDirectory(prefix='mint-spliced-') as scratch:
        path = Path(scratch) / 'stream.wav'
        slots = build_stream(path, args.positive, args.control)
        with open_spotter(args.kws_model, [args.phrase], beam=12, threshold=0.15) as spotter:
            result = kws_replay(spotter, path)
        kws, baseline = tally(slots, [e['emitted_s'] for e in result['events'] if not e['in_padding']])
        model = WhisperModel(str(args.asr_model), device='cpu', compute_type='int8', cpu_threads=4,
                             local_files_only=True)
        report = dict(phrase=args.phrase, duration_s=result['duration_s'], positives=len(args.positive),
                      controls=len(args.control), kws=kws)
        decisions = {}
        for label, cutoff in (('ungated', None), ('energy_gate', -40)):
            _, events, calls, skipped, seconds = asr_replay(
                path, lambda x: contains_phrase(transcribe(model, x), phrase), energy_dbfs=cutoff,
            )
            stats, counts = tally(slots, events)
            decisions[label] = counts
            recovered = sum(pos and not base and bool(n) for (pos, _, _), base, n in
                            zip(slots, baseline, counts, strict=True))
            new_controls = sum(not pos and not base and bool(n) for (pos, _, _), base, n in
                               zip(slots, baseline, counts, strict=True))
            report[label] = dict(stats, calls=calls, skipped=skipped, decode_s=seconds,
                                 kws_misses_recovered=recovered, additional_control_accepts=new_controls)
        report['target_slots_lost_to_gate'] = sum(
            positive and bool(plain) and not gated for (positive, _, _), plain, gated in
            zip(slots, decisions['ungated'], decisions['energy_gate'], strict=True)
        )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
