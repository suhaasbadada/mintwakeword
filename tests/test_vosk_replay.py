import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.vosk_replay import replay, target_words
from mintwakeword.audio import RATE, write_wav


class VoskReplayTest(unittest.TestCase):
    def test_emits_at_second_stable_poll_or_endpoint_and_never_flushes(self):
        observations = [(False, 'test think engine'), (False, 'test think the engine'),
                        (False, 'test think engine'), (False, 'test think engine here'),
                        (True, 'test think engine here'), (True, 'think engine'),
                        (False, 'think engine')]

        class Recognizer:
            def AcceptWaveform(self, data):
                sizes.append(len(data) // 2)
                self.final, self.text = next(chunks)
                return self.final

            def Result(self):
                if not self.final:
                    raise AssertionError('result requested before endpoint')
                return json.dumps({'text': self.text})

            def PartialResult(self):
                if self.final:
                    raise AssertionError('partial requested after endpoint')
                return json.dumps({'partial': self.text})

        chunks = iter(observations)
        sizes = []
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'stream.wav'
            with path.open('wb') as wav:
                write_wav(wav, np.zeros(13 * RATE // 20, dtype='<i2'))
            result = replay(Recognizer(), ('think', 'engine'), path)
        self.assertEqual(sizes, [1600] * 6 + [800])
        self.assertEqual(result, {'duration_s': .65, 'events': [{'emitted_s': .4}, {'emitted_s': .6}]})

    def test_vocabulary_does_not_silently_substitute_unknown_words(self):
        class Model:
            def vosk_model_find_word(self, word):
                return {'think': 1, 'engine': 2}.get(word, -1)

        self.assertEqual(target_words(Model(), 'Think Engine'), ('think', 'engine'))
        with self.assertRaisesRegex(ValueError, 'outside Vosk vocabulary: onword'):
            target_words(Model(), 'Onword')
