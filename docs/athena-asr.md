# Can a stronger speech model recover missed Athena wakes?

This experiment compares two frozen English Whisper models on the same public human clips as the [Athena pronunciation replay](athena-pronunciation.md). Unlike the previous Whisper prefix and candidate-gate experiments, each model hears the entire clip and runs independently of the keyword spotter. There is no prompt, enrollment, cloud inference, or phrase-specific training. A clip is a hit if its transcript contains the complete keyword as a word. The keyword itself is not provided to the decoder.

This is a **bounded-clip reference**, not an upper bound on recognition, a streaming detector, or evidence of an always-on false-wake rate. The clips already isolate the utterance, and the Amelia negatives are only rough controls. Report paired results against the beam-12/cutoff-0.15 keyword baseline so that misses recovered by ASR are distinguishable from hits ASR loses.

## Results

| Detector | Athena hits (472) | Amelia false accepts (223) | Sherpa misses recovered | Sherpa hits lost | Median decode time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sherpa baseline | 339 | 0 | — | — | — |
| Whisper Base | 395 | 0 | 94 | 38 | 236 ms |
| Whisper Small | 385 | 0 | 93 | 47 | 884 ms |
| Sherpa OR Whisper Base | 433 | 0 | 94 | 0 | — |
| Any of the three | 445 | 0 | 106 | 0 | — |

The OR rows combine decisions from separate full-clip passes. They don't measure a proposed streaming trigger or its latency. Running Whisper only after a Sherpa wake cannot recover the 94 misses. A separate low-cost speech trigger would need to find those utterances before Whisper can score them. Base is the better candidate for that follow-up: Small lost ten net hits, took nearly four times as long on this Mac, and has a 484 MB model file versus Base's 145 MB. These are shared model files, not per-phrase package sizes.

The feature extractor emitted NumPy matmul warnings on this Mac. An independent pass with the Faster Whisper 1.2.1 default feature extractor produced finite feature arrays for all 705 inputs despite those warnings. No continuous target-absent exposure, close sound-alike set, speaker-disjoint split, or target-device timing was measured. This is a recall lead, not a release pass.

## Reproduce

Download the public WAVs using the [Athena recipe](experiment-log.md#wider-search-on-public-athena-wakes). Cache the CTranslate2 model files (`model.bin`, `config.json`, `tokenizer.json`, `vocabulary.txt`) from these pinned revisions:

- [`Systran/faster-whisper-base.en` at `3d3d5de`](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c)
- [`Systran/faster-whisper-small.en` at `d1d751a`](https://huggingface.co/Systran/faster-whisper-small.en/tree/d1d751a5f8271d482d14ca55d9e2deeebbae577f)

```sh
for size in base.en small.en; do
  HF_HUB_OFFLINE=1 uv run --locked --offline --with faster-whisper==1.2.1 \
    python -m experiments.asr_replay "$models/$size" --phrase Athena \
    "$scratch"/clips/*.wav > "$scratch/$size.jsonl"
done
```

The `models` directory should contain the pinned downloads as `base.en` and `small.en`. Both run on CPU INT8, with four threads, greedy decoding, no VAD, and no timestamps. Keep the first WAV basename per decoded PCM SHA-256 hash, exactly as in the pronunciation experiment. Align comparisons by basename and count both directions of decision changes. `seconds` measures in-process decoding wall time for a preloaded model, not phrase-end latency. The JSONL contains local paths but not transcripts; keep raw rows from private audio local.

To reproduce the paired keyword-spotter baseline, use the [pinned Sherpa model](evaluation.md#frozen-model-replay-experiment):

```sh
uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
  python -m experiments.frozen_replay "$model" --phrase Athena --beam 12 --threshold 0.15 \
  "$scratch"/clips/*.wav > "$scratch/sherpa.jsonl"
```

```sh
python3 - "$scratch" <<'PY'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
import wave

root = Path(sys.argv[1])
def load(name):
    with (root / f'{name}.jsonl').open() as stream:
        return {Path(r['wav']).name: r for r in map(json.loads, stream)}

baseline, base, small = map(load, ('sherpa', 'base.en', 'small.en'))
assert baseline.keys() == base.keys() == small.keys() and len(baseline) == 705
seen, pairs, base_times, small_times = set(), Counter(), [], []
for name in sorted(baseline):
    with wave.open(str(root / 'clips' / name), 'rb') as wav:
        pcm = sha256(wav.readframes(wav.getnframes())).digest()
    if pcm in seen:
        continue
    seen.add(pcm)
    pairs[name.split('-')[0], bool(baseline[name]['events']), base[name]['detected'],
          small[name]['detected']] += 1
    base_times.append(base[name]['seconds'])
    small_times.append(small[name]['seconds'])
print('label, Sherpa hit, base.en hit, small.en hit: count')
for key, count in sorted(pairs.items()):
    print(key, count)
print('Median seconds:', median(base_times), median(small_times))
PY
```
