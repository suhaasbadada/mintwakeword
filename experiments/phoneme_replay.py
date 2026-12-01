"""Score explicitly bounded phrase clips with a frozen phoneme CTC model."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.ctc_score import occurrence_log_odds, score
from mintwakeword.audio import RATE, read_pcm, wav_samples


MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"


def audio(path):
    with path.open("rb") as wav:
        count = wav_samples(wav)
        if not RATE // 5 <= count <= 8 * RATE:
            raise ValueError(f"expected a bounded clip between 0.2 and 8 seconds: {path}")
        return np.frombuffer(read_pcm(wav, count), dtype="<i2").astype(np.float32) / 32768


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phones", action="append", required=True, metavar="NAME=IPA TOKENS")
    parser.add_argument("--occurrence", action="store_true", help="also score phrase present vs absent")
    parser.add_argument("wavs", type=Path, nargs="+")
    args = parser.parse_args()

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    vocabulary = json.loads(Path(hf_hub_download(MODEL, "vocab.json", revision=REVISION)).read_text())
    blank = vocabulary["<pad>"]
    phrases = {}
    for option in args.phones:
        label, _, sequence = option.partition("=")
        phones = sequence.split()
        if not label or label in phrases or not phones or any(
            p not in vocabulary or p.startswith("<") for p in phones
        ):
            parser.error(f"expected a unique label and supported phones: {option!r}")
        token_ids = tuple(vocabulary[p] for p in phones)
        if token_ids in phrases.values():
            parser.error("candidate pronunciations must be distinct")
        phrases[label] = token_ids
    torch.set_num_threads(4)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, revision=REVISION)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, revision=REVISION, use_safetensors=False).eval()
    if model.config.pad_token_id != blank or set(vocabulary.values()) != set(range(model.config.vocab_size)):
        raise ValueError("model and phone vocabulary disagree")
    for path in args.wavs:
        samples = audio(path)
        started = time.perf_counter()
        with torch.inference_mode():
            inputs = extractor(samples, sampling_rate=RATE, return_tensors="pt")
            probs = model(**inputs).logits[0].log_softmax(-1).numpy()
        scores = {label: score(probs, tokens, blank=blank) for label, tokens in phrases.items()}
        report = dict(wav=str(path), scores={k: v if np.isfinite(v) else None for k, v in scores.items()})
        if args.occurrence:
            odds = {label: occurrence_log_odds(probs, tokens, blank=blank) for label, tokens in phrases.items()}
            report["occurrence_log_odds"] = {k: v if np.isfinite(v) else ("+inf" if v > 0 else "-inf")
                                             for k, v in odds.items()}
        report["seconds"] = time.perf_counter() - started
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
