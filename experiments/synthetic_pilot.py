"""Generate the reproducible macOS synthetic wake-word replay manifest."""

import argparse
import json
from pathlib import Path
import subprocess


PROFILES = {
    'Hey Neo': (['hh ey n iy ow'], {'Hey Leo': 'hh ey l iy ow', 'Hey Neil': 'hh ey n iy l',
                                   'Hey Nia': 'hh ey n iy ax'}),
    'Hey Mycroft': (['hh ey m ay k r ao f t', 'hh ey m ay k r aa f t'],
                    {'Hey Minecraft': 'hh ey m ay n k r ae f t', 'Hey Microsoft': 'hh ey m ay k r ax s ao f t'}),
    'Hey Copernicus': (['hh ey k ow p er n iy k ax s', 'hh ey k ax p er n ih k ax s',
                         'hh ey k ax p er n iy k ax s'],
                        {'Hey Copenhagen': 'hh ey k ow p ax n hh ey g ax n',
                         'Hey Copernican': 'hh ey k ax p er n ih k ax n'}),
    'Hey Nova': (['hh ey n ow v ax'], {'Hey Noah': 'hh ey n ow ax', 'Hey Nora': 'hh ey n ao r ax'}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('output', type=Path, help='new output directory; existing directories are not overwritten')
    parser.add_argument('--voice', action='append', help='override default voices; repeat to add voices')
    parser.add_argument('--isolated', action='store_true', help='omit command suffixes')
    args = parser.parse_args()
    voices = args.voice or ('Samantha', 'Karen', 'Daniel')
    if len(set(voices)) != len(voices):
        parser.error('voices must be distinct')
    args.output.mkdir()
    clips, files = [], {}
    for phrase, (_, rivals) in PROFILES.items():
        for voice in voices:
            for text in (phrase, *rivals, 'Please open the window'):
                for suffix in (('',) if args.isolated else ('', ' turn on the lights')):
                    key = voice, text + suffix
                    if key not in files:
                        aiff = args.output / f'{len(files):03}.aiff'
                        wav = aiff.with_suffix('.wav')
                        subprocess.run(['say', '-v', voice, '-r', '155', '-o', str(aiff), key[1]], check=True)
                        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', str(aiff),
                                        '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav)], check=True)
                        aiff.unlink()
                        files[key] = wav.name
                    clips.append(dict(phrase=phrase, speaker=voice, positive=text == phrase, wav=files[key]))
    manifest = dict(phrases={p: dict(phones=phones, rivals=rivals) for p, (phones, rivals) in PROFILES.items()},
                    clips=clips)
    with (args.output / 'manifest.json').open('x') as out:
        json.dump(manifest, out, indent=2)


if __name__ == '__main__':
    main()
