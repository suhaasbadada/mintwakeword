"""Audit a local four-phrase pilot panel before optional frozen Sherpa replay."""

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

from experiments.frozen_replay import open_spotter, replay
from experiments.human_pilot_plan import TARGETS
from mintwakeword.benchmark import PILOT_COMMAND, _manifest_records, _pilot_coverage, _text, pilot_gate, run


VERSIONS = {'sherpa-onnx': '1.13.0', 'sherpa-onnx-core': '1.13.0', 'sentencepiece': '0.2.3'}
MODEL_FILES = {
    'bpe.model': 'c8a2a0129c4ab8e463164c142f82d25649661b122c8cd0b7aab5c9e80b90ad24',
    'tokens.txt': 'fd2ded4050a55d2b1578870ba8697d02371980217806b7558bd0a5cc60f3ba53',
    'decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx':
        'e40ff43297abe815e8898494c17e71bba2152d9d40fa3eb803f75d0f7533329a',
    'encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx':
        '1e721676515bcd42a186979733981213c66c80db680e1cc582dfedf3be76e678',
    'joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx':
        'eae9da0c7e1e6c6a3f4cc42d167899c388f6c6701b94cb96320e4f55df79624c',
}
SEARCH = dict(beam=4, boost=1., threshold=.25, tokenizations=1)
CHUNK_MS = 100


def manifest_path(root, target):
    return root / f'{target.replace(" ", "-")}.json'


def audit(root):
    issues, inventory = [], {}
    seen = defaultdict(dict)
    for target in TARGETS:
        path = manifest_path(root, target)
        if not path.is_file():
            issues.append(f'{target}: missing manifest {path.name}')
            continue
        inputs = defaultdict(list)
        summary = inventory[target] = {
            split: dict(background_seconds=0., reviewed_recordings=0) for split in ('dev', 'test')
        }
        try:
            for index, (entry, row, seconds, digest) in enumerate(_manifest_records(path), 1):
                _, split, kind, _, ends, spoken = entry
                inputs[split].append(entry)
                location = f'{target} row {index}'
                command = bool(spoken and spoken.endswith(' ' + PILOT_COMMAND))
                role = {'positive': 'immediate_command' if command else 'intended_invocation',
                        'near_miss': 'close_rival_command' if command else 'close_rival',
                        'background': 'background'}[kind]
                if kind == 'background':
                    summary[split]['background_seconds'] += seconds
                missing = [key for key in ('source_ref', 'rights_ref', 'speaker', 'session')
                           if not isinstance(row.get(key), str) or not row[key].strip()]
                if missing:
                    issues.append(f'{location}: missing metadata: {", ".join(missing)}')
                if row.get('reviewed_as') != role:
                    issues.append(f'{location}: reviewed_as must attest {role}')
                elif not missing:
                    summary[split]['reviewed_recordings'] += 1
                if role == 'immediate_command' and ends[-1] >= seconds:
                    issues.append(f'{location}: phrase end must leave room for the command')
                identities = [('PCM', digest)]
                identities.extend((key, _text(row, key).casefold()) for key in ('speaker', 'session')
                                  if key not in missing)
                for label, value in identities:
                    old_split, old_location = seen[label].setdefault(value, (split, location))
                    if old_split != split:
                        issues.append(f'{location}: {label} overlaps splits with {old_location}')
        except ValueError as error:
            issues.append(f'{target}: {error}')
        for split in summary:
            try:
                _pilot_coverage(inputs[split], target)
            except ValueError as error:
                issues.append(f'{target} {split}: {error}')
            if not summary[split]['background_seconds']:
                issues.append(f'{target} {split}: missing background audio')
    return dict(ready=not issues, issues=issues, inventory=inventory,
                evidence='recordings and reviewer declarations; no independent verification of claims')


def verify_model(model):
    for filename, expected in MODEL_FILES.items():
        with (model / filename).open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != expected:
                raise ValueError(f'frozen Sherpa checksum mismatch: {filename}')
    for package, expected in VERSIONS.items():
        if version(package) != expected:
            raise ValueError(f'frozen Sherpa requires {package}=={expected}')


def replay_panel(root, model, split):
    verify_model(model)
    results = {}
    for target in TARGETS:
        with open_spotter(model, [target], **SEARCH) as spotter:
            def score(wav):
                trace = replay(spotter, wav, chunk_ms=CHUNK_MS)
                return trace['duration_s'], (event['emitted_s'] for event in trace['events']
                                             if not event['in_padding'])

            result = run(manifest_path(root, target), split, score, pilot_target=target)
        if split == 'test':
            result['pilot_gate'] = pilot_gate(result)
        results[target] = result
    return dict(settings={**SEARCH, 'chunk_ms': CHUNK_MS, 'score_padding': False,
                          'model_sha256': MODEL_FILES, 'versions': VERSIONS}, targets=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('root', type=Path, help='private directory containing the four pilot manifests')
    parser.add_argument('--model', type=Path, help='optional extracted pinned INT8 Sherpa model')
    parser.add_argument('--split', choices=('dev', 'test'))
    args = parser.parse_args()
    if bool(args.model) != bool(args.split):
        parser.error('--model and --split must be supplied together')
    report = audit(args.root)
    if report['ready'] and args.model:
        try:
            report['replay'] = replay_panel(args.root, args.model, args.split)
        except (OSError, ValueError, PackageNotFoundError) as error:
            parser.exit(2, f'pilot replay: {error}\n')
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report['ready']:
        parser.exit(2)
    if args.split == 'test' and any(not row['pilot_gate']['passed']
                                    for row in report['replay']['targets'].values()):
        parser.exit(1)


if __name__ == '__main__':
    main()
