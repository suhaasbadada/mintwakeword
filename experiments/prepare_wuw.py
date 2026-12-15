"""Build local, contextual WUW Corpus II replays; never export source speech."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen
import wave

REV = 'edd16fe0e8c861daef05e6778016764e20b3d628'
BASE = f'https://raw.githubusercontent.com/wake-up-word/wuw-corpus-ii/{REV}/'
INDEX_SHA256 = '8369e449cbc165d15a9b14a12fd340417d7364d3839257f3987f5669791b304e'
TARGETS = {'006': ('operator', r'\boperator\b'),
           '007': ('think-engine', r'\bthink\s*engine\b'),
           '008': ('onword', r'\bonword\b'),
           '010': ('voyager', r'\bvoyager\b')}
COUNT = 32


def fetch(path):
    with urlopen(BASE + path, timeout=20) as response:
        return response.read()


def select(entries, utterance, pattern):
    selected = []
    for row in sorted(entries, key=lambda r: r['sessionNumber']):
        if row['utteranceNumber'] != utterance:
            continue
        if not 1.25 <= row['startTime'] < row['endTime']:
            continue  # retain real speech leading up to the target
        text = row['transcription'].lower().replace('_', ' ')
        if re.search(r'\^|\d|\(\(|\b(?:name|number|address|phone|zero|oh|one|two|three|four|five|six|seven|eight|nine)\b', text):
            continue  # skip transcripts with obvious names or contact details
        if len(re.findall(pattern, text)) != 1:
            continue
        if any(re.search(other, text) for _, other in TARGETS.values() if other != pattern):
            continue
        selected.append(row)
    if len(selected) < COUNT:
        raise ValueError('not enough eligible utterances')
    return selected[:COUNT]


def prepare(row):
    session, utterance = row['sessionNumber'], row['utteranceNumber']
    if not re.fullmatch(r'[0-9]{5}', session) or utterance not in TARGETS:
        raise ValueError('unexpected source filename')
    path = f'calls/{session}/WUWII{session}_{utterance}.ulaw'
    if row['filePath'] != path:
        raise ValueError('unexpected source path')
    source = fetch(path)
    if hashlib.md5(source).hexdigest() != row['checksum']:
        raise ValueError('source checksum mismatch')
    wav_path = Path(f'wuw-clips/{session}-{utterance}.wav')
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-f', 'mulaw', '-ar', '8000', '-ac', '1', '-i', 'pipe:0',
         '-map_metadata', '-1', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav_path)],
        input=source, check=True,
    )
    with wave.open(str(wav_path), 'rb') as wav:
        if wav.getnframes() != len(source) * 2 or row['endTime'] > wav.getnframes() / 16000:
            raise ValueError('annotation outside original audio or resampling changed duration')
    return dict(wav=str(wav_path), split='test', speaker=f'session-{session}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-sessions', action='store_true',
                        help='exclude every session in the original four-keyword sample')
    args = parser.parse_args()
    raw = fetch('data.json')
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError('source index checksum mismatch')
    entries = json.loads(raw)['entries']
    groups = {key: select(entries, key, pattern) for key, (_, pattern) in TARGETS.items()}
    if args.new_sessions:
        used = {row['sessionNumber'] for group in groups.values() for row in group}
        entries = [row for row in entries if row['sessionNumber'] not in used]
        groups = {key: select(entries, key, pattern) for key, (_, pattern) in TARGETS.items()}
    rows = [row for group in groups.values() for row in group]
    Path('wuw-clips').mkdir()
    with ThreadPoolExecutor(max_workers=10) as pool:
        clips = list(pool.map(prepare, rows))
    background_path = Path('background/manifest.json')
    background = json.loads(background_path.read_text())
    for row in background:
        row['wav'] = str(background_path.parent / row['wav'])
    for utterance, (slug, _) in TARGETS.items():
        manifest = [dict(clip, kind='positive', ends_s=[row['endTime']])
                    if row['utteranceNumber'] == utterance
                    else dict(clip, kind='near_miss')
                    for row, clip in zip(rows, clips, strict=True)]
        Path(f'{slug}.json').write_text(json.dumps(manifest + background))


if __name__ == '__main__':
    main()
