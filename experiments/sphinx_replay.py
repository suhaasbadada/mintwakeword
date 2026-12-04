"""Matched development-only replay of independent PocketSphinx keyword search."""
import argparse
import json
import math
from pathlib import Path

from experiments.frozen_replay import open_spotter, replay as sherpa_replay
from experiments.paired_causal import compare
from mintwakeword.audio import RATE, read_pcm, wav_samples


def replay(decoder, path):
    """Poll at 100 ms PCM delivery boundaries; never emit a flush-only hit."""
    events = []
    with path.open('rb') as wav:
        count = remaining = wav_samples(wav)
        decoder.start_utt()
        try:
            while remaining:
                n = min(remaining, RATE // 10)
                decoder.process_raw(read_pcm(wav, n), False, False)
                remaining -= n
                if decoder.hyp() is not None:
                    events.append({'emitted_s': (count - remaining) / RATE})
                    decoder.end_utt()
                    decoder.start_utt()
        finally:
            decoder.end_utt()
    return {'duration_s': count / RATE, 'events': events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('sherpa_model', type=Path)
    parser.add_argument('phrase')
    parser.add_argument('--threshold', type=float, default=1e-20)
    args = parser.parse_args()
    from pocketsphinx import Decoder

    phrase = ' '.join(args.phrase.lower().split())
    if not math.isfinite(args.threshold) or not 0 < args.threshold < 1:
        parser.error('threshold must be between zero and one')
    decoder = Decoder(lm=None, loglevel='ERROR', samprate=RATE, kws_threshold=args.threshold, kws_delay=10)
    unsupported = [word for word in phrase.split() if decoder.lookup_word(word) is None]
    if not phrase or unsupported:
        parser.error('phrase outside bundled pronunciation dictionary: ' + ', '.join(unsupported))
    decoder.add_keyphrase('wake', phrase)
    decoder.activate_search('wake')
    with open_spotter(args.sherpa_model, [phrase], beam=4, threshold=.25) as spotter:
        result = compare(args.manifest, lambda wav: sherpa_replay(spotter, wav), lambda wav: replay(decoder, wav))
    result['candidate_settings'] = {'phrase': phrase, 'kws_threshold': args.threshold, 'kws_delay': 10, 'delivery_ms': 100}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
