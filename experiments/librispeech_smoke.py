"""Build a background-only smoke manifest from a pinned public LibriSpeech sample."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import wave

from mintwakeword.audio import RATE


SHA256 = '4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603'
TARGETS = ('HEY NEO', 'HEY MYCROFT', 'HEY COPERNICUS', 'HEY NOVA')


def check_transcripts(texts):
    # Check across utterance joins as well as inside individual utterances.
    words = ' ' + ' '.join(re.findall(r'[A-Z]+', ' '.join(texts).upper())) + ' '
    for target in TARGETS:
        if f' {target} ' in words:
            raise ValueError(f'background transcript contains {target}')


def prepare(source, output):
    with source.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != SHA256:
            raise ValueError('unexpected Parquet checksum; use the pinned sample')

    import pyarrow.parquet as parquet

    chapters = defaultdict(list)
    columns = ['speaker_id', 'chapter_id', 'id', 'text', 'audio']
    for row in parquet.read_table(source, columns=columns).to_pylist():
        chapters[row['speaker_id'], row['chapter_id']].append(row)
    for rows in chapters.values():
        rows.sort(key=lambda row: row['id'])
        check_transcripts(row['text'] for row in rows)

    output.mkdir()
    manifest = []
    for (speaker, chapter), rows in sorted(chapters.items()):
        name = f'chapter-{speaker}-{chapter}.wav'
        with wave.open(str(output / name), 'wb') as wav:
            wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            for row in rows:
                # Raw PCM avoids header duration metadata and introduces no padding.
                pcm = subprocess.run(
                    ['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'flac', '-i', 'pipe:0',
                     '-ac', '1', '-ar', str(RATE), '-f', 's16le', 'pipe:1'],
                    input=row['audio']['bytes'], capture_output=True, check=True,
                ).stdout
                if not pcm or len(pcm) % 2:
                    raise ValueError(f"invalid PCM for {row['id']}")
                wav.writeframesraw(pcm)
        manifest.append(dict(wav=name, split='test', kind='background', speaker=f'librispeech-{speaker}'))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, help='new directory outside the repository')
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == '__main__':
    main()
