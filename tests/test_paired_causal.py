import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from experiments.paired_causal import compare


class PairedReplayTests(unittest.TestCase):
    def fixture(self, root):
        entries = []
        for i, (kind, ends) in enumerate((('positive', [1., 3., 5., 7.]), ('near_miss', []), ('background', [])), 1):
            name = f'{kind}.wav'
            with wave.open(str(root / name), 'wb') as f:
                f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                f.writeframes(bytes([i, 0]) * 160000)
            entries.append(dict(wav=name, split='dev', kind=kind, speaker=f'speaker {i}', ends_s=ends))
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps(entries))
        return manifest

    @staticmethod
    def mapper(rows):
        return lambda path: {'duration_s': 10, 'events': rows.get(path.stem, [])}

    @staticmethod
    def events(*times):
        return [{'emitted_s': t} for t in times]

    def test_pairs_identity_not_just_total_hits(self):
        with TemporaryDirectory() as path:
            manifest = self.fixture(Path(path))
            base = self.mapper({'positive': self.events(1.1, 3.1), 'background': self.events(2.)})
            new = self.mapper({'positive': [*self.events(1.2, 5.2, 9.), {'emitted_s': 11., 'in_padding': True}],
                               'near_miss': self.events(1.)})
            result = compare(manifest, base, new)
            self.assertEqual(result['paired'], dict(recovered=1, lost=1, shared=1, both_missed=1,
                                                  added_near_miss_accepts=1, removed_near_miss_accepts=0,
                                                  unmatched_positive_wakes_delta=1, background_false_wakes_delta=-1))
            self.assertEqual(result['audio_seconds'], 30)
            self.assertAlmostEqual(result['baseline']['phrase_end_p95_s'], .1)
            self.assertAlmostEqual(result['candidate']['phrase_end_p95_s'], .2)

    def test_fails_closed_on_invalid_trace_and_audio_budget(self):
        with TemporaryDirectory() as path:
            manifest = self.fixture(Path(path))
            base = self.mapper({})
            with self.assertRaisesRegex(ValueError, 'exceeds audio budget'):
                compare(manifest, base, base, max_seconds=29)
            with self.assertRaisesRegex(ValueError, 'duration'):
                compare(manifest, base, lambda _: {'duration_s': 11, 'events': []})
            with self.assertRaisesRegex(ValueError, 'outside'):
                compare(manifest, base, self.mapper({'positive': self.events(10.2)}))
