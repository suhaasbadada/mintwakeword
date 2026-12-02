"""Prepare chapter streams from an extracted LibriSpeech split for background replay."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import wave

from experiments.librispeech_smoke import check_transcripts
from mintwakeword.audio import RATE


def chapter_inputs(root):
    for path in sorted(root.glob('*/*/*.trans.txt')):
        speaker, chapter = path.parent.parent.name, path.parent.name
        prefix = f'{speaker}-{chapter}'
        if not re.fullmatch(r'[0-9]+-[0-9]+', prefix) or path.name != f'{prefix}.trans.txt':
            raise ValueError(f'invalid chapter transcript name: {path}')
        rows = {}
        for line in path.read_text(encoding='utf-8').splitlines():
            ident, _, text = line.partition(' ')
            if not re.fullmatch(re.escape(prefix) + r'-[0-9]{4}', ident) or not text.strip() or ident in rows:
                raise ValueError(f'invalid or duplicate utterance in {path}')
            rows[ident] = text
        if not rows or set(rows) != {p.stem for p in path.parent.glob('*.flac')}:
            raise ValueError(f'audio and transcript IDs differ in {path.parent}')
        ordered = sorted(rows)
        check_transcripts(rows[ident] for ident in ordered)
        yield speaker, chapter, [path.parent / f'{ident}.flac' for ident in ordered]


def first_chapters(chapters, speaker_limit):
    """Select one chapter per speaker, in numeric speaker and chapter order."""
    selected = {}
    for row in sorted(chapters, key=lambda row: (int(row[0]), int(row[1]))):
        selected.setdefault(row[0], row)
    if not 1 <= speaker_limit <= len(selected):
        raise ValueError('speaker limit must be positive and no greater than the number of speakers')
    return list(selected.values())[:speaker_limit]


def prepare(root, output, *, first_speakers=None):
    chapters = list(chapter_inputs(root))
    if not chapters:
        raise ValueError('no LibriSpeech chapters found; pass the extracted split directory')
    if first_speakers is not None:
        chapters = first_chapters(chapters, first_speakers)

    import soundfile

    output.mkdir()
    manifest = []
    for speaker, chapter, paths in chapters:
        name = f'chapter-{speaker}-{chapter}.wav'
        with wave.open(str(output / name), 'wb') as wav:
            wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            for path in paths:
                with closing(soundfile.SoundFile(path)) as source:
                    if (source.samplerate, source.channels, source.subtype) != (RATE, 1, 'PCM_16') or not len(source):
                        raise ValueError(f'expected nonempty mono 16 kHz PCM16: {path}')
                    wav.writeframesraw(source.read(dtype='int16').astype('<i2', copy=False).tobytes())
        manifest.append(dict(wav=name, split='test', kind='background', speaker=f'librispeech-{speaker}'))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('source', type=Path, help='extracted LibriSpeech split directory')
    parser.add_argument('output', type=Path, help='new directory outside the repository')
    parser.add_argument('--first-speakers', type=int, help='use the first numbered chapter of each of the first N speakers')
    args = parser.parse_args()
    prepare(args.source, args.output, first_speakers=args.first_speakers)


if __name__ == '__main__':
    main()
