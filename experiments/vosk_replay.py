"""Compare a fixed local streaming Vosk ASR trigger against frozen Sherpa."""

import argparse
import json
from pathlib import Path
import re

from experiments.frozen_replay import open_spotter, replay as sherpa_replay
from experiments.paired_causal import compare
from mintwakeword.audio import RATE, read_pcm, wav_samples


CHUNK_MS = 100


def target_words(model, phrase):
    words = tuple(phrase.lower().split())
    if not words or any(not re.fullmatch(r'[a-z]+', word) for word in words):
        raise ValueError('use a phrase containing only English letters and spaces')
    missing = [word for word in words if model.vosk_model_find_word(word) < 0]
    if missing:
        raise ValueError('phrase outside Vosk vocabulary: ' + ', '.join(missing))
    return words


def replay(recognizer, words, path):
    """Emit exact contiguous words, stable across two polls or endpoint-finalized."""
    events = []
    previous = ()
    emitted = set()
    with path.open('rb') as wav:
        count = remaining = wav_samples(wav)
        while remaining:
            n = min(remaining, RATE * CHUNK_MS // 1000)
            final = recognizer.AcceptWaveform(read_pcm(wav, n))
            remaining -= n
            if final:
                current = tuple(json.loads(recognizer.Result())['text'].split())
            else:
                current = tuple(json.loads(recognizer.PartialResult())['partial'].split())
            for start in range(len(current) - len(words) + 1):
                end = start + len(words)
                if (start not in emitted and current[start:end] == words
                        and (final or previous[start:end] == words)):
                    events.append({'emitted_s': (count - remaining) / RATE})
                    emitted.add(start)
            if final:
                # Vosk starts a new decoder segment itself after an endpoint.
                previous = ()
                emitted.clear()
            else:
                previous = current
    # No synthetic silence or FinalResult(): it would create flush-only events.
    return {'duration_s': count / RATE, 'events': events}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('sherpa_model', type=Path)
    parser.add_argument('vosk_model', type=Path)
    parser.add_argument('phrase')
    args = parser.parse_args()
    from vosk import KaldiRecognizer, Model, SetLogLevel

    if not (args.vosk_model / 'am' / 'final.mdl').is_file():
        parser.error('supply an extracted local Vosk model directory')
    SetLogLevel(-1)
    try:
        model = Model(model_path=str(args.vosk_model))
        words = target_words(model, args.phrase)
        phrase = ' '.join(words)
        with open_spotter(args.sherpa_model, [phrase], beam=4, threshold=.25) as spotter:
            report = compare(args.manifest, lambda wav: sherpa_replay(spotter, wav, chunk_ms=CHUNK_MS),
                             lambda wav: replay(KaldiRecognizer(model, RATE), words, wav))
    except (OSError, ValueError) as error:
        parser.exit(2, f'Vosk replay: {error}\n')
    report['candidate_settings'] = dict(phrase=phrase, delivery_ms=CHUNK_MS, stable_partial_polls=2,
                                        language_model='bundled unrestricted', endpoint_results=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
