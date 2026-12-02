"""Serve a loopback-only preview with experimental phoneme mic testing."""

import argparse
import json
from functools import cached_property, partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from threading import Lock

import numpy as np

from experiments.ctc_score import any_occurrence_log_odds
from experiments.phoneme_replay import MODEL, REVISION


FLITE = dict(zip(
    'aa ae ah ao aw ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p r s sh t th uh uw v w y z zh ax'.split(),
    'ɑː æ ʌ ɔ aʊ aɪ b tʃ d ð ɛ ɚ eɪ f ɡ h ɪ iː dʒ k l m n ŋ oʊ ɔɪ p ɹ s ʃ t θ ʊ uː v w j z ʒ ə'.split(),
))
RATE = 16000
# An experimental operating point, not calibrated for real speech or deployment.
PREVIEW_CUTOFF = -8.0


class Detector:
    @cached_property
    def vocabulary(self):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(MODEL, 'vocab.json', revision=REVISION, local_files_only=True)
        return json.loads(Path(path).read_text())

    @cached_property
    def engine(self):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        torch.set_num_threads(4)
        opts = dict(revision=REVISION, local_files_only=True)
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, **opts)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL, use_safetensors=False, **opts).eval()
        return torch, extractor, model

    def tokens(self, phones):
        parts = phones.lower().split()
        if not 1 <= len(parts) <= 32:
            raise ValueError('Enter 1–32 Flite phones, separated by spaces.')
        for part in parts:
            if part not in FLITE:
                raise ValueError(f'Unknown Flite phone: {part}. Example: hh ey n iy ow')
        return tuple(self.vocabulary[FLITE[phone]] for phone in parts)

    def variants(self, phones):
        parts = phones.split('|')
        if len(parts) > 4 or any(not part.strip() for part in parts):
            raise ValueError('Enter one to four pronunciations separated by |.')
        return tuple(dict.fromkeys(self.tokens(part) for part in parts))

    def detect(self, variants, pcm):
        if len(pcm) % 2 or len(pcm) > 8 * RATE:
            raise ValueError('Expected up to four seconds of 16 kHz PCM audio.')
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        if len(samples) < RATE // 5 or np.max(np.abs(samples)) < 0.015:
            return False
        torch, extractor, model = self.engine
        with torch.inference_mode():
            inputs = extractor(samples, sampling_rate=RATE, return_tensors='pt')
            probs = model(**inputs).logits[0].log_softmax(-1).numpy()
        return any_occurrence_log_odds(probs, variants, blank=model.config.pad_token_id) >= PREVIEW_CUTOFF


class Handler(SimpleHTTPRequestHandler):
    detector = Detector()
    model_lock = Lock()

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        port = self.server.server_port
        host = self.headers.get('Host')
        if host not in {f'127.0.0.1:{port}', f'localhost:{port}'} or self.headers.get('Origin') != f'http://{host}':
            return self.reply(403, {'error': 'Use the local MintWakeWord preview.'})
        if self.path not in {'/api/phoneme/prepare', '/api/phoneme/test'}:
            return self.reply(404, {'error': 'Unknown pronunciation endpoint.'})
        if self.headers.get('Content-Type') != 'application/octet-stream':
            return self.reply(415, {'error': 'Expected 16 kHz PCM audio.'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            phones = self.headers.get('X-Flite-Phones', '')
            if len(phones) > 128 or not 0 <= length <= 8 * RATE:
                raise ValueError('Pronunciation or recording is too long.')
            variants = self.detector.variants(phones)
            if self.path.endswith('/prepare'):
                if length:
                    raise ValueError('Preparation takes no audio.')
                with self.model_lock:
                    _ = self.detector.engine
                return self.reply(200, {'ready': True})
            self.connection.settimeout(5)
            pcm = self.rfile.read(length)
            if len(pcm) != length:
                raise ValueError('Incomplete recording.')
            with self.model_lock:
                detected = self.detector.detect(variants, pcm)
            return self.reply(200, {'detected': bool(detected)})
        except ValueError as error:
            self.reply(400, {'error': str(error)})
        except Exception as error:
            self.log_error('Phoneme detector: %s', type(error).__name__)
            self.reply(503, {'error': 'The local phoneme model is unavailable. Check the preview setup.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8843)
    args = parser.parse_args()
    public = Path(__file__).resolve().parents[1] / 'public'
    with ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=public)) as server:
        server.serve_forever()
