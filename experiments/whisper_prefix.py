"""Offline contrastive Whisper scores for bounded clips starting with a wake phrase.

Not a streaming detector: this scores proposed prefixes, not occurrences anywhere.
"""

import argparse
import json
from pathlib import Path
import time

from experiments.phoneme_replay import audio
from mintwakeword.audio import RATE

MODEL = 'openai/whisper-base'
REVISION = 'e37978b90ca9030d5170a5c07aadb050351a65bb'


class PrefixScorer:
    def __init__(self, phrases):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(4)
        self.torch = torch
        opts = dict(revision=REVISION, local_files_only=True)
        self.processor = WhisperProcessor.from_pretrained(MODEL, **opts)
        self.model = WhisperForConditionalGeneration.from_pretrained(MODEL, **opts).eval()
        tokenizer = self.processor.tokenizer
        tokenizer.set_prefix_tokens(language='en', task='transcribe', predict_timestamps=False)
        self.prompt = tokenizer.prefix_tokens
        self.candidates = {phrase: tokenizer.encode(phrase, add_special_tokens=False) for phrase in phrases}
        if not self.candidates or any(not tokens for tokens in self.candidates.values()):
            raise ValueError('supply nonempty candidate phrases')
        if max(map(len, self.candidates.values())) > 40:
            raise ValueError('each phrase must be at most 40 tokens')

    def score(self, samples, *, phrases=None):
        with self.torch.inference_mode():
            features = self.processor.feature_extractor(samples, sampling_rate=RATE, return_tensors='pt')
            encoder = self.model.get_encoder()(features.input_features)
            scores = {}
            for phrase in self.candidates if phrases is None else phrases:
                tokens = self.candidates[phrase]
                prefix = self.prompt + tokens[:-1]
                logits = self.model(encoder_outputs=encoder, decoder_input_ids=self.torch.tensor([prefix]),
                                    use_cache=False).logits[0, len(self.prompt) - 1:]
                log_probs = logits.log_softmax(dim=-1)
                scores[phrase] = log_probs.gather(1, self.torch.tensor(tokens)[:, None]).sum().item()
            return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--target', required=True)
    parser.add_argument('--rival', required=True, action='append')
    parser.add_argument('wavs', nargs='+', type=Path)
    args = parser.parse_args()
    phrases = [args.target, *args.rival]
    if len(set(phrases)) != len(phrases):
        parser.error('use distinct phrases')
    scorer = PrefixScorer(phrases)
    for path in args.wavs:
        samples = audio(path)
        started = time.perf_counter()
        scores = scorer.score(samples)
        margin = scores[args.target] - max(scores[rival] for rival in args.rival)
        print(json.dumps(dict(wav=str(path), scores=scores, target_margin=margin,
                              seconds=time.perf_counter() - started)), flush=True)


if __name__ == '__main__':
    main()
