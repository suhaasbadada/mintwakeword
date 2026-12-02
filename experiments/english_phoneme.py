"""Pinned English phone encoder for comparing acoustic front ends offline."""

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from experiments.pronunciation_preview import Detector, FLITE, RATE

MODEL = 'MultiBridge/wav2vec-LnNor-IPA-ft'
REVISION = '29e0d39eb0d5b672c2e8d46cc78a95501946bf7c'
ALIASES = {'ɑː': 'ɑ', 'iː': 'i', 'uː': 'u', 'ɚ': 'ɝ', 'tʃ': 't͡ʃ', 'dʒ': 'd͡ʒ'}


def ignore_separator(probs, *, blank, separator):
    """Treat an explicitly emitted word separator as a non-phone CTC frame."""
    result = probs.copy()
    # Roundoff on log-softmax can put the sum microscopically above log(1).
    result[:, blank] = np.minimum(0, np.logaddexp(probs[:, blank], probs[:, separator]))
    result[:, separator] = -np.inf
    return result


class EnglishDetector(Detector):
    @cached_property
    def vocabulary(self):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(MODEL, 'vocab.json', revision=REVISION, local_files_only=True)
        return json.loads(Path(path).read_text())

    @cached_property
    def engine(self):
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        import torch

        torch.set_num_threads(4)
        opts = dict(revision=REVISION, local_files_only=True)
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, **opts)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL, use_safetensors=True, **opts).eval()
        # The checkpoint has two extra output IDs beyond vocab.json. The
        # occurrence scorer naturally treats unmapped IDs as competing filler.
        ids = set(self.vocabulary.values())
        if (model.config.pad_token_id != self.vocabulary['[PAD]'] or len(ids) != len(self.vocabulary)
                or not ids.issubset(range(model.config.vocab_size))):
            raise ValueError('English phone model and vocabulary disagree')
        return torch, extractor, model

    def tokens(self, phones):
        parts = phones.lower().split()
        if not 1 <= len(parts) <= 32 or any(p not in FLITE for p in parts):
            raise ValueError('expected 1–32 supported Flite phones')
        return tuple(self.vocabulary[ALIASES.get(FLITE[p], FLITE[p])] for p in parts)

    def emissions(self, samples):
        torch, extractor, model = self.engine
        with torch.inference_mode():
            inputs = extractor(samples, sampling_rate=RATE, return_tensors='pt')
            probs = model(**inputs).logits[0].log_softmax(-1).numpy()
        blank = model.config.pad_token_id
        return ignore_separator(probs, blank=blank, separator=self.vocabulary[' ']), blank
