import json
from pathlib import Path
import tempfile
import unittest
import wave

from experiments.human_pilot_plan import write_plan
from mintwakeword.benchmark import run


class HumanPilotPlanTest(unittest.TestCase):
    def test_generated_manifests_match_benchmark_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'pilot'
            self.assertEqual(write_plan(root, dev=['dev-a'], test=['test-a'], takes=2), 4)
            path = root / 'hey-mycroft.json'
            rows = json.loads(path.read_text())
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({row['wav'] for row in rows}), len(rows))
            for i, row in enumerate(rows):
                with wave.open(str(root / row['wav']), 'wb') as wav:
                    wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    wav.writeframes(bytes([i, 0]) * 16000)
                self.assertIn(row['wav'] + '\t' + row['spoken'],
                              (root / f"{row['speaker']}-prompts.txt").read_text())
            with self.assertRaisesRegex(ValueError, 'ends_s'):
                run(path, 'test', lambda _: (1, []), pilot_target='hey mycroft')
            for row in rows:
                if row['kind'] == 'positive':
                    row['ends_s'] = [.5]
            path.write_text(json.dumps(rows))
            report = run(path, 'test', lambda _: (1, [.5]), pilot_target='hey mycroft')
            self.assertEqual(report['overall']['targets'], 4)
            self.assertEqual(report['overall']['near_miss_clips'], 6)
            with self.assertRaises(FileExistsError):
                write_plan(root, dev=['dev-a'], test=['test-a'], takes=2)

    def test_invalid_speaker_lists_do_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'pilot'
            for dev, test in [(['same'], ['same']), (['../dev'], ['test']), ([], ['test'])]:
                with self.assertRaises(ValueError):
                    write_plan(root, dev=dev, test=test, takes=1)
                self.assertFalse(root.exists())
