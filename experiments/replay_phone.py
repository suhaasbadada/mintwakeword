"""Replay the bilingual Sherpa KWS checkpoint against the GigaSpeech baseline."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

from experiments.frozen_replay import open_spotter, replay
from mintwakeword.benchmark import run


@contextmanager
def open_phone_spotter(model, phrase, chunk):
    import sherpa_onnx

    # This is a predeclared homophone probe, not a lexical distinction.
    words = "ONWARD" if phrase == "ONWORD" else phrase
    lexicon = dict(line.split(maxsplit=1) for line in
                   (model / "en.phone").read_text().splitlines() if line.strip())
    pronunciation = " ".join(lexicon[word] for word in words.split())
    suffix = f"epoch-13-avg-2-chunk-{chunk}-left-64"
    components = {
        "encoder": model / f"encoder-{suffix}.int8.onnx",
        "decoder": model / f"decoder-{suffix}.onnx",
        "joiner": model / f"joiner-{suffix}.int8.onnx",
    }
    tokens = model / "tokens.txt"
    inventory = {line.split()[0] for line in tokens.read_text().splitlines() if line.strip()}
    if missing := set(pronunciation.split()) - inventory:
        raise ValueError(f"pronunciation uses unknown phone tokens: {sorted(missing)}")
    with tempfile.TemporaryDirectory(prefix="mint-phone-kws-") as temp:
        keywords = Path(temp) / "keywords.txt"
        keywords.write_text(f"{pronunciation} @{phrase.replace(' ', '_')}\n")
        yield sherpa_onnx.KeywordSpotter(
            tokens=str(tokens), keywords_file=str(keywords), num_threads=1,
            max_active_paths=4, keywords_threshold=0.25, keywords_score=1.0,
            num_trailing_blanks=1,
            **{name: str(path) for name, path in components.items()},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("phrase", choices=("Operator", "Think Engine", "Onword", "Voyager"))
    parser.add_argument("checkpoint", choices=("gigaspeech", "phone8", "phone16"))
    parser.add_argument("--onward-proxy", action="store_true",
                        help="run the GigaSpeech phonetic control on the Onword manifest")
    args = parser.parse_args()
    if args.onward_proxy and (args.phrase != "Onword" or args.checkpoint != "gigaspeech"):
        parser.error("--onward-proxy requires Onword with gigaspeech")
    if args.checkpoint == "gigaspeech":
        detector = open_spotter(args.model, ["Onward" if args.onward_proxy else args.phrase])
    else:
        detector = open_phone_spotter(
            args.model, args.phrase.upper(), 8 if args.checkpoint == "phone8" else 16,
        )

    with detector as spotter:
        def detect(path):
            clip = replay(spotter, path, chunk_ms=20)
            return clip["duration_s"], [event["emitted_s"] for event in clip["events"]]

        result = run(args.manifest, "test", detect, details=True)
    result.update(phrase=args.phrase, checkpoint=args.checkpoint, onward_proxy=args.onward_proxy)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
