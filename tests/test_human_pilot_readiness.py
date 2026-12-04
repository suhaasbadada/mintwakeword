import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

from experiments.human_pilot_plan import TARGETS, write_plan
from experiments.human_pilot_readiness import audit, manifest_path, verify_model
from mintwakeword.benchmark import run


def fixture(root):
    """Generated PCM and dummy review refs, never human evidence."""
    write_plan(root, dev=['dev-a'], test=['test-a'], takes=1)
    clip = 0
    for target in TARGETS:
        path = manifest_path(root, target)
        rows = json.loads(path.read_text())
        for row in rows:
            command = row['spoken'].endswith('turn on the lights')
            if row['kind'] == 'positive':
                row.update(ends_s=[.5], reviewed_as='immediate_command' if command else 'intended_invocation')
            else:
                row['reviewed_as'] = 'close_rival_command' if command else 'close_rival'
        for split in ('dev', 'test'):
            rows.append(dict(wav=f'{split}-background.wav', split=split, kind='background',
                             speaker=f'{split}-reader', reviewed_as='background'))
        for row in rows:
            row.update(source_ref='fixture only', rights_ref='fixture only', session=row['speaker'] + '-session')
            audio = root / row['wav']
            if not audio.exists():
                clip += 1
                with wave.open(str(audio), 'wb') as wav:
                    wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    wav.writeframes(bytes([clip, 0]) * 16000)
        path.write_text(json.dumps(rows))


class HumanPilotReadinessTest(unittest.TestCase):
    def test_planned_panel_is_blocked_until_complete_and_reuses_prompt_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'panel'
            write_plan(root, dev=['dev-a'], test=['test-a'], takes=1)
            proc = subprocess.run([sys.executable, '-m', 'experiments.human_pilot_readiness', str(root),
                                   '--model', str(root / 'missing-model'), '--split', 'test'],
                                  check=False, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            result = json.loads(proc.stdout)
            self.assertFalse(result['ready'])
            self.assertNotIn('replay', result)
            self.assertTrue(any('missing background' in issue for issue in result['issues']))
            self.assertTrue(any('manifest row 1' in issue for issue in result['issues']))

            root = Path(temp) / 'complete'
            fixture(root)
            result = audit(root)
            self.assertTrue(result['ready'], result['issues'])
            self.assertEqual(result['inventory']['hey nova']['test'],
                             {'background_seconds': 1., 'reviewed_recordings': 7})
            path = manifest_path(root, 'hey nova')
            rows = json.loads(path.read_text())
            missed = next(row for row in rows if row['split'] == 'test' and row['reviewed_as'] == 'close_rival_command')
            rows.remove(missed)
            path.write_text(json.dumps(rows))
            result = audit(root)
            self.assertFalse(result['ready'])
            self.assertIn('hey nova test: missing pilot near_miss prompts: hey noah turn on the lights', result['issues'])

    def test_provenance_command_and_cross_manifest_split_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'panel'
            fixture(root)
            path = manifest_path(root, 'hey nova')
            rows = json.loads(path.read_text())
            command = next(row for row in rows if row['split'] == 'dev' and row['reviewed_as'] == 'immediate_command')
            command.update(speaker='TEST-A', session='TEST-A-SESSION', ends_s=[1.],
                           reviewed_as='intended_invocation')
            del command['rights_ref']
            path.write_text(json.dumps(rows))

            # The existing per-manifest validation accepts this; the preflight must
            # find the normalized speaker/session elsewhere in the panel.
            self.assertEqual(run(path, 'dev', lambda _: (1., []), pilot_target='hey nova')['overall']['targets'], 2)
            result = audit(root)
            self.assertFalse(result['ready'])
            for problem in ('missing metadata: rights_ref', 'reviewed_as must attest immediate_command',
                            'phrase end must leave room for the command', 'speaker overlaps splits',
                            'session overlaps splits'):
                with self.subTest(problem=problem):
                    self.assertTrue(any(problem in issue for issue in result['issues']))

    def test_rejects_an_unpinned_checkpoint_before_loading_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'bpe.model').write_bytes(b'not the pinned model')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch: bpe.model'):
                verify_model(root)

    def test_rejects_relabelled_audio_across_manifests_and_extra_phrase_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'panel'
            fixture(root)
            other = json.loads(manifest_path(root, 'hey neo').read_text())
            source = next(row for row in other if row['split'] == 'dev' and row['kind'] == 'positive')
            path = manifest_path(root, 'hey mycroft')
            rows = json.loads(path.read_text())
            row = next(row for row in rows if row['split'] == 'test' and row['kind'] == 'positive')
            (root / row['wav']).write_bytes((root / source['wav']).read_bytes())
            row['ends_s'] = [.25, .5]
            path.write_text(json.dumps(rows))

            result = audit(root)
            self.assertFalse(result['ready'])
            self.assertTrue(any('PCM overlaps splits' in issue for issue in result['issues']))
            self.assertTrue(any('requires exactly one phrase end' in issue for issue in result['issues']))
