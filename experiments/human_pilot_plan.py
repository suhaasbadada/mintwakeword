"""Generate private recording sheets and manifest templates for the evaluation pilot."""

import argparse
import json
from pathlib import Path
import random
import re

from mintwakeword.benchmark import pilot_prompts


TARGETS = ('hey neo', 'hey mycroft', 'hey copernicus', 'hey nova')


def write_plan(output, *, dev, test, takes):
    ids = [*dev, *test]
    if not dev or not test or any(not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,31}', s) for s in ids):
        raise ValueError('each split needs pseudonymous IDs (lowercase letters, numbers, hyphens, underscores)')
    if len(set(ids)) != len(ids):
        raise ValueError('speaker IDs must be unique across both splits')
    if not 1 <= takes <= 20:
        raise ValueError('takes must be between 1 and 20')

    output.mkdir(mode=0o700)
    (output / 'audio').mkdir()
    manifests = {target: [] for target in TARGETS}
    for split, speakers in (('dev', dev), ('test', test)):
        for speaker in speakers:
            prompts = [(target, kind, text) for target in TARGETS
                       for kind, texts in pilot_prompts(target).items() for text in texts for _ in range(takes)]
            random.Random(f'mintwakeword-pilot-v1:{speaker}').shuffle(prompts)
            folder = output / 'audio' / speaker
            folder.mkdir()
            sheet = ['Record each line as its own WAV. Speak naturally, without pausing before the command.',
                     'Use mono 16 kHz PCM16. Keep these files private. Enable no wake detector while recording.', '']
            for i, (target, kind, spoken) in enumerate(prompts, 1):
                wav = f'audio/{speaker}/{i:03}.wav'
                sheet.append(f'{wav}\t{spoken}')
                row = dict(wav=wav, split=split, kind=kind, speaker=speaker, spoken=spoken)
                if kind == 'positive':
                    # Deliberately invalid until a reviewer annotates the end.
                    row['ends_s'] = []
                manifests[target].append(row)
            (output / f'{speaker}-prompts.txt').write_text('\n'.join(sheet) + '\n', encoding='utf-8')

    for target, rows in manifests.items():
        path = output / f'{target.replace(" ", "-")}.json'
        path.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    return 2 * takes * len(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('output', type=Path, help='new local directory outside the repository')
    parser.add_argument('--dev-speaker', action='append', default=[])
    parser.add_argument('--test-speaker', action='append', default=[])
    parser.add_argument('--takes', type=int, default=3, help='takes per prompt per speaker')
    args = parser.parse_args()
    try:
        positives = write_plan(args.output, dev=args.dev_speaker, test=args.test_speaker, takes=args.takes)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Planned {positives} test positives per target. Audio, phrase-end annotations and background rows are not included.')


if __name__ == '__main__':
    main()
