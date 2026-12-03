"""Offline replay probe for the fixed INT8 Sherpa GigaSpeech KWS model."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from mintwakeword.audio import RATE, read_pcm, wav_samples
from mintwakeword.benchmark import pilot_gate, run as benchmark


CHUNK_MS = 100
TAIL = RATE // 2
DEFAULT_THRESHOLD = 0.25


def replay(spotter, path, *, include_timestamps=False, chunk_ms=CHUNK_MS):
    if not isinstance(chunk_ms, int) or not 10 <= chunk_ms <= 100:
        raise ValueError('use an integer chunk duration of 10–100 ms')
    chunk = RATE * chunk_ms // 1000
    stream = spotter.create_stream()
    events = []
    delivered = 0

    def feed(samples):
        nonlocal delivered
        delivered += len(samples)
        stream.accept_waveform(RATE, samples)
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            if phrase := spotter.get_result(stream):
                events.append(dict(phrase=phrase, emitted_s=delivered / RATE,
                                   in_padding=delivered > count))
                if include_timestamps and len(events) == 1:
                    # Only the first event is used by the clip verifier. Stream
                    # reset may change the timestamp origin for later events.
                    events[0]['token_times_s'] = list(spotter.timestamps(stream))
                spotter.reset_stream(stream)

    with path.open("rb") as wav:
        count = remaining = wav_samples(wav)
        if not count:
            raise ValueError(f"empty recording: {path}")
        while remaining:
            n = min(chunk, remaining)
            feed(np.frombuffer(read_pcm(wav, n), dtype="<i2").astype(np.float32) / 32768)
            remaining -= n
    for offset in range(0, TAIL, chunk):
        feed(np.zeros(min(chunk, TAIL - offset), dtype=np.float32))
    return dict(wav=str(path), duration_s=count / RATE, events=events)


def keyword_lines(tokenizer, phrases, known_tokens, count):
    if not isinstance(count, int) or not 1 <= count <= 8:
        raise ValueError('use 1–8 tokenizations per phrase')
    lines = []
    for phrase in phrases:
        canonical = tokenizer.encode(phrase, out_type=str)

        def valid(parts):
            return bool(parts) and all(p != '<unk>' and p in known_tokens for p in parts)

        if not valid(canonical):
            raise ValueError('a phrase contains tokens the acoustic model cannot recognize')
        candidates = [canonical]
        if count > 1:
            candidates.extend(tokenizer.nbest_encode_as_pieces(phrase, count))
        seen = set()
        for parts in candidates:
            key = tuple(parts)
            if key not in seen and valid(parts):
                lines.append(f"{' '.join(parts)} @{phrase.replace(' ', '_')}\n")
                seen.add(key)
                if len(seen) == count:
                    break
    return lines


@contextmanager
def open_spotter(model, phrases, *, beam=4, boost=1.0, threshold=DEFAULT_THRESHOLD, tokenizations=1):
    if not 0 < threshold <= 1:
        raise ValueError('keyword threshold must be greater than 0 and at most 1')
    import sherpa_onnx
    from sentencepiece import SentencePieceProcessor

    phrases = [' '.join(p.upper().split()) for p in phrases]
    if not phrases or len(set(phrases)) != len(phrases) or any(
        not re.fullmatch(r'[A-Z]+(?: [A-Z]+)*', p) for p in phrases
    ):
        raise ValueError('use distinct phrases containing only English letters and spaces')
    model = Path(model).resolve()
    tokens = model / 'tokens.txt'
    components = {name: model / f'{name}-epoch-12-avg-2-chunk-16-left-64.int8.onnx'
                  for name in ('encoder', 'decoder', 'joiner')}
    bpe = model / 'bpe.model'
    for path in (tokens, bpe, *components.values()):
        if not path.is_file():
            raise ValueError(f'missing model file: {path}')
    tokenizer = SentencePieceProcessor(model_file=str(bpe))
    known_tokens = {line.split()[0] for line in tokens.read_text(encoding='utf-8').splitlines() if line.strip()}
    keywords = keyword_lines(tokenizer, phrases, known_tokens, tokenizations)
    with tempfile.TemporaryDirectory(prefix='mint-frozen-') as temp:
        key_path = Path(temp) / 'keywords.txt'
        key_path.write_text(''.join(keywords), encoding='utf-8')
        yield sherpa_onnx.KeywordSpotter(
            tokens=str(tokens), keywords_file=str(key_path), num_threads=1,
            keywords_threshold=threshold, max_active_paths=beam, keywords_score=boost,
            num_trailing_blanks=1, **{name: str(path) for name, path in components.items()},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", type=Path)
    parser.add_argument("--phrase", action="append", required=True)
    parser.add_argument("--manifest", type=Path, help="annotated benchmark instead of a WAV list")
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--pilot", action="store_true", help="require positives and close negative prompts")
    parser.add_argument('--gate', action='store_true', help='check numeric pilot criteria (requires --split test --pilot)')
    parser.add_argument('--details', action='store_true', help='include per-recording timings (requires --manifest)')
    parser.add_argument("--beam", type=int, default=4, help="maximum active decoder paths")
    parser.add_argument("--boost", type=float, default=1.0, help="keyword search bias")
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD,
                        help='keyword acceptance threshold (default: %(default)s)')
    parser.add_argument('--chunk-ms', type=int, default=CHUNK_MS, help='audio delivery cadence (10–100 ms)')
    parser.add_argument('--tokenizations', type=int, default=1,
                        help='maximum SentencePiece paths per phrase (1–8; default: 1)')
    parser.add_argument("wavs", type=Path, nargs="*")
    args = parser.parse_args()
    if args.details and args.manifest is None:
        parser.error('--details requires --manifest')
    if args.gate and (not args.manifest or not args.pilot or args.split != 'test'):
        parser.error('--gate requires --manifest, --split test and --pilot')
    if not 1 <= args.beam <= 64 or not math.isfinite(args.boost) or not 0 <= args.boost <= 8:
        parser.error("use a beam of 1–64 and a finite keyword boost of 0–8")
    if not 10 <= args.chunk_ms <= 100:
        parser.error('--chunk-ms must be between 10 and 100')
    if args.manifest is not None:
        if args.wavs or not args.split or len(args.phrase) != 1:
            parser.error("manifest replay takes --split, exactly one --phrase, and no WAV arguments")
    elif not args.wavs or args.split or args.pilot:
        parser.error("supply WAV arguments, or use --manifest with --split")
    phrases = [" ".join(p.upper().split()) for p in args.phrase]
    try:
        with open_spotter(args.model, phrases, beam=args.beam, boost=args.boost,
                          threshold=args.threshold, tokenizations=args.tokenizations) as spotter:
            if args.manifest is not None:
                def replay_annotated(path):
                    clip = replay(spotter, path, chunk_ms=args.chunk_ms)
                    return clip['duration_s'], (event['emitted_s'] for event in clip['events'])

                result = benchmark(args.manifest, args.split, replay_annotated,
                                   pilot_target=phrases[0] if args.pilot else None, details=args.details)
                result.update(detector="sherpa-gigaspeech-int8", phrase=phrases[0], threshold=args.threshold,
                              beam=args.beam, boost=args.boost, chunk_s=args.chunk_ms / 1000,
                              padding_s=TAIL / RATE, tokenizations=args.tokenizations)
                if args.gate:
                    result['pilot_gate'] = pilot_gate(result)
                print(json.dumps(result, indent=2, sort_keys=True))
                if args.gate and not result['pilot_gate']['passed']:
                    parser.exit(1)
                return
            for path in args.wavs:
                print(json.dumps(replay(spotter, path, chunk_ms=args.chunk_ms)))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"frozen replay: {exc}\n")


if __name__ == "__main__":
    main()
