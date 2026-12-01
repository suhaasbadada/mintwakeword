"""Offline replay probe for the fixed INT8 Sherpa GigaSpeech KWS model."""

import argparse
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from mintwakeword.audio import RATE, read_pcm, wav_samples


CHUNK = RATE // 10
TAIL = RATE // 2


def replay(spotter, path):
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
                spotter.reset_stream(stream)

    with path.open("rb") as wav:
        count = remaining = wav_samples(wav)
        if not count:
            raise ValueError(f"empty recording: {path}")
        while remaining:
            n = min(CHUNK, remaining)
            feed(np.frombuffer(read_pcm(wav, n), dtype="<i2").astype(np.float32) / 32768)
            remaining -= n
    for _ in range(TAIL // CHUNK):
        feed(np.zeros(CHUNK, dtype=np.float32))
    return dict(wav=str(path), duration_s=count / RATE, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", type=Path)
    parser.add_argument("--phrase", action="append", required=True)
    parser.add_argument("wavs", type=Path, nargs="+")
    args = parser.parse_args()
    phrases = [" ".join(p.upper().split()) for p in args.phrase]
    if len(set(phrases)) != len(phrases) or any(not re.fullmatch(r"[A-Z]+(?: [A-Z]+)*", p) for p in phrases):
        parser.error("use distinct phrases containing only English letters and spaces")

    import sherpa_onnx
    from sentencepiece import SentencePieceProcessor

    model = args.model.resolve()
    tokens = str(model / "tokens.txt")
    components = {name: model / f"{name}-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
                  for name in ("encoder", "decoder", "joiner")}
    bpe = model / "bpe.model"
    for path in (Path(tokens), bpe, *components.values()):
        if not path.is_file():
            parser.error(f"missing model file: {path}")
    tokenizer = SentencePieceProcessor(model_file=str(bpe))
    known_tokens = {line.split()[0] for line in Path(tokens).read_text(encoding="utf-8").splitlines() if line.strip()}
    encoded = tokenizer.encode(phrases, out_type=str)
    if any(not parts or any(p == "<unk>" or p not in known_tokens for p in parts) for parts in encoded):
        parser.error("a phrase contains tokens the acoustic model cannot recognize")
    keywords = [f"{' '.join(parts)} @{phrase.replace(' ', '_')}\n"
                for phrase, parts in zip(phrases, encoded, strict=True)]
    with tempfile.TemporaryDirectory(prefix="mint-frozen-") as temp:
        key_path = Path(temp) / "keywords.txt"
        key_path.write_text("".join(keywords), encoding="utf-8")
        spotter = sherpa_onnx.KeywordSpotter(
            tokens=tokens, keywords_file=str(key_path), num_threads=1,
            keywords_threshold=0.25, max_active_paths=4, keywords_score=1.0,
            num_trailing_blanks=1, **{name: str(path) for name, path in components.items()},
        )
        for path in args.wavs:
            try:
                print(json.dumps(replay(spotter, path)))
            except (OSError, ValueError) as exc:
                parser.exit(2, f"frozen replay: {exc}\n")


if __name__ == "__main__":
    main()
