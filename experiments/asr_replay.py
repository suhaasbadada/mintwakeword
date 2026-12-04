"""Offline full-clip ASR reference, not a streaming wake detector."""

import argparse
import json
from pathlib import Path
import re
import time

from experiments.phoneme_replay import audio


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace('’', "'"))


def contains_phrase(transcript, phrase):
    spoken = words(transcript)
    return bool(phrase) and any(spoken[i:i + len(phrase)] == phrase
                                for i in range(len(spoken) - len(phrase) + 1))


def transcribe(model, samples):
    segments, _ = model.transcribe(samples, language='en', beam_size=1, temperature=0,
                                   without_timestamps=True, vad_filter=False,
                                   condition_on_previous_text=False)
    return ' '.join(segment.text for segment in segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('model', type=Path, help='path to an already-downloaded CTranslate2 model')
    parser.add_argument('--phrase', required=True)
    parser.add_argument('wavs', nargs='+', type=Path)
    args = parser.parse_args()
    phrase = words(args.phrase)
    if not phrase or not (args.model / 'model.bin').is_file() or not (args.model / 'tokenizer.json').is_file():
        parser.error('supply a nonempty English phrase and a local model directory with a tokenizer')

    from faster_whisper import WhisperModel

    model = WhisperModel(str(args.model), device='cpu', compute_type='int8', cpu_threads=4,
                         local_files_only=True)
    for path in args.wavs:
        samples = audio(path)
        start = time.perf_counter()
        transcript = transcribe(model, samples)
        print(json.dumps(dict(wav=str(path), detected=contains_phrase(transcript, phrase),
                              seconds=time.perf_counter() - start)), flush=True)


if __name__ == '__main__':
    main()
