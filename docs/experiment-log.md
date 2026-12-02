# MintWakeWord experiment log

This is the index of measured work, including negative results. [Evaluation](evaluation.md) has the detailed protocols, commands, model pins, and release criteria. The [synthetic fixture generator](../experiments/synthetic_pilot.py) records the text, phone variants, voice IDs, and negatives used in the recent replays. It generates audio locally; neither recordings nor model weights are checked in.

## Results at a glance

| Experiment | Method and evidence | Decision |
| --- | --- | --- |
| Deterministic `.wake` v1 | Flite reference, quantized MFCCs, banded DTW; shared Python/Rust format. The development-tuned template hit 12/20 held-out human View Glass examples, with 1/20 unrelated Smart Mirror false accepts. | Keep as compatibility baseline; not an always-on accuracy claim. |
| Frozen GigaSpeech spotter | One model, text tokenization, no phrase-specific training. Same human filename split: 18/20 hits, 0/20 unrelated false accepts. Synthetic pilot also exercised near-misses and commands. | Useful comparator; the human negatives were not sound-alikes. |
| Greedy transcript gate | Require the exact transcript after a Sherpa candidate. Rejected a known synthetic false accept but reduced hits on synthetic targets and the human split. | Rejected. |
| Frozen phoneme CTC | Compare mass of alignments containing the pronunciation against those without it. On View Glass vs. Smart Mirror: 20/20 and 0/20 after calibrating on the development filename split. | Useful research baseline; threshold is not portable evidence. |
| Forced-prefix Whisper | Score proposed utterance starts rather than requiring an exact decoded transcript. With a positive rival margin, Neo hit 6/6 synthetic clips with 0/24 false accepts; Mycroft hit only 1/6; Copernicus hit 6/6 with 2/18 false accepts. | Rejected as a standalone decision rule. |
| Pronunciation union and rival scoring | Keep the same phoneme model and cutoff; count paths matching any allowed variant once and penalize stronger rival evidence. Copernicus improved 0/6 to 3/6; Neo stayed at 3/6 while false accepts dropped from 3/24 to 0/24. | Keep as experimental decoder; misses remain. Chunked and whole-clip scores agreed on 12 synthetic clips. |
| CTC + Whisper score fusion | Exclude the tested phrase and voice from calibration; compare normalized scores on the same 102 synthetic trials. CTC alone: 17/24 hits, 3/78 false accepts. Fusion: 16/24, 2/78. | No overall recall gain; not shipped. |
| English phoneme checkpoint | Same decoder and replay, alternate pinned MultiBridge encoder. Alternate: 8/24 hits, 10/78 false accepts. Two-encoder fusion: 14/24, 8/78. | Rejected on this corpus. |
| Rate perturbation | Original clip plus 0.9× and 1.1× resampling, which changes pitch and duration together. | No change in decision counts on the four-phrase corpus. |
| Wider keyword search | At threshold 0.25 and boost 1.0, increasing active paths from 4 to 12 yielded 13/24 → 19/24 hits and 2/78 → 3/78 false accepts. With 12 paths and boost 1.5 or 2.0: 18/24 and 14/24 hits, 4/78 and 3/78 false accepts, respectively. | Wider search finds viable paths but adds false accepts; boosting did not help overall. |
| Verify only extra search hits | Preserve default decisions and verify additional wider-search candidates with the phoneme decoder. Development: 13/24 → 18/24 hits at 2/78 false accepts. Separate synthetic voices: 6/12 → 7/12 hits and 1/39 → 2/39 false accepts. | Promising development result did not transfer at the same false-accept count. Not shipped. |
| Candidate-time verification | Rescore the first wide-search candidate using timestamped context capped at emission. Compared with whole-clip verification: 18/24 → 17/24 hits at 2/78 false accepts on development; 7/12 hits and 2/39 false accepts unchanged on separate voices. | No accuracy improvement. Retain a verifier mode that cannot see future speech. |
| Independent phoneme rescue | Allow phoneme evidence to trigger without a search hit. Compared with the whole-clip cascade: 18/24 → 22/24 hits, 2/78 → 5/78 false accepts on development; 7/12 → 9/12 hits, 2/39 → 4/39 false accepts on separate voices. | Recovers some Mycroft clips both searches miss, but increases false accepts. Not shipped. |
| Public LibriSpeech background | Replay 481 seconds of one human reader against Neo, Mycroft, Copernicus, and Nova at beam widths 4 and 12. All eight configurations observed zero wakes; the per-configuration upper bound is 22.42/hour. | Reproducible real-speech smoke check only. No recall measurement or evidence for a release threshold. |
| Eight-reader LibriSpeech background | Replay the first numbered chapter of each of eight dev-clean readers against the same phrases and beam widths. Zero observed wakes in 31.87 minutes per configuration; 95% upper bound 5.64/hour. | Larger smoke check, not a release pass. The full split timed out; do not pool overlapping clips with the earlier sample. |
| Full LibriSpeech dev-clean, Copernicus | Separate runs at beam widths 4 and 12 completed the same 97 chapter streams from 40 readers. Each observed zero false wakes over 5.388 hours; 95% upper bound 0.556/hour. | Below the exposure minimum, above the false-wake bound, and no recall measurement. No live change. |
| [Human Hey Computer replay](#human-hey-computer-replay) | Public-domain `Hey Computer` and `Computer` recordings: both beam widths hit 10/10 targets and accepted 0/10 prefix omissions. Both observed zero wakes on the same 31.87 minutes of LibriSpeech. | No gain from wider search on these clips. Single-contributor smoke test for a different phrase, not pilot or release evidence. |
| [Finer audio delivery on human wakes](#finer-audio-delivery-on-human-wakes) | With beam 4 unchanged, 20 ms instead of 100 ms blocks emitted 40–60 ms earlier on each of the same 10 human target clips. Neither cadence missed a target, accepted a prefix omission, or woke on the matched background. | Replay delivery improvement only. No measured recall gain or end-to-end latency claim; leave live settings unchanged. |
| [Wider search on public Athena wakes](#wider-search-on-public-athena-wakes) | Beam 12 raised observed clip hits from 244/472 to 307/472. Both beams accepted 0/223 Amelia clips and observed zero wakes on the matched 31.87 minutes of LibriSpeech. | A human recall gain on this single-word corpus, but recall remains low and the controls are too narrow for a release decision. |
| [Lower acceptance threshold on public Athena wakes](#lower-acceptance-threshold-on-public-athena-wakes) | With beam 12 unchanged, lowering the threshold from 0.25 to 0.15 recovered 32 human clips without losing a hit. Neither threshold accepted Amelia or woke on the matched background. | Exploratory reuse of the Athena corpus, not a held-out result. No change to defaults. |

### Local preview engineering checks

- Multiword mic tests now wait for about 900 ms of quiet instead of 500 ms before ending capture. Stop-on-hit, Finish, and the four-second cap are unchanged. In Chromium with the standard synthetic Karen “Hey Nova” clip and 640 ms of silence inserted at 290 ms, the old rule clipped the phrase and missed; the new rule detected it. A different splice at 210 ms still missed despite longer capture, and the unmodified Karen “Hey Noah” negative still did not trigger. This is a local-preview capture fix, not a change to the model or a human recall result.

These are historical smoke checks, not measurements of human accuracy and not changes to GitHub Pages in the research branch:

- Exact Flite phones originally selected the template matcher. One user-reported Neo attempt missed there and matched on shared-model replay of the same capture. The current experimental local-only phones path uses phoneme CTC instead, and it still misses some clips.
- With pronunciation blank, preset and custom text use the same shared detector. Replaying synthetic Nova, Neo, Mycroft, Pixel, and Zebra on a fresh worker and after switching phrases produced identical outcomes per clip: Nova and Neo hits, the others misses.
- Copernicus originally matched 0/3 synthetic voices with the submitted phone sequence. A closer alternate matched 1/3. Combining two variants recovered one synthetic clip but did not fix the reported user miss. A later paired replay found 1/3 hits on each detector, on the same voice.
- Chromium smoke checks covered save/delete, pronunciation validation, model routing, stop-on-hit, speech-end/Finish handling, waveform cleanup, and local-only processing. Finish previously dropped the worklet's partial tail; one regression check verified that a 640-sample tail was preserved and the mic track ended. Those checks validate the test flow, not acoustic quality.

## Human Hey Computer replay

Test whether the wider beam helps intended wakes on a new human phrase without making a similar phrase trigger. Use only the 10 English `Hey Computer` clips and 10 English `Computer` clips named in the [contributor's public-domain grant](https://github.com/MycroftAI/Precise-Community-Data/blob/4854e39b7f8c0e14d387d4e135aa10486f5158bf/licenses/license-20190813-el-tocino.txt). The upstream folders label the utterances; `Computer` is a prefix-omission control, not a comprehensive sound-alike set. All 20 WAVs are 16 kHz mono PCM with distinct PCM hashes. The grant identifies one contributor, not a speaker roster or speaker/session split. No clips were used to tune the model, phrase, or operating points for this comparison.

Both runs use the [pinned INT8 GigaSpeech model](evaluation.md#frozen-model-replay-experiment), keyword boost 1.0, threshold 0.25, one trailing blank, 100 ms chunks, and a 500 ms silence tail. The only variable is beam width (4 vs. 12). Clip hits count any emission from the fresh stream. For continuous replay, use the [same eight LibriSpeech dev-clean chapters](evaluation.md#eight-reader-librispeech-replay) for both beams. Measurements below are offline Python replay on Apple silicon, not the browser or physical microphone path.

| Beam | Target hits | Prefix-omission false accepts | Background false wakes | One-sided 95% background upper bound |
| --- | ---: | ---: | ---: | ---: |
| 4 | 10/10 | 0/10 | 0 in 1,911.990 s | 5.64/hour |
| 12 | 10/10 | 0/10 | 0 in 1,911.990 s | 5.64/hour |

Both beams emitted the same single event on each target clip: three at 1.5 s and seven at 1.8 s from clip start, all before the end of the 2 s files. The clips lack verified phrase-end timestamps, so these are emission offsets, **not phrase-end delays**. Do not use the end of each file as the end of speech. The earlier LibriSpeech experiments reuse this background; do not sum exposure across beams or reports. The observed hit rate is specific to these recordings. No wider-beam improvement, representative speaker coverage, real-world false-wake bound, or release timing pass is established. No runtime settings changed.

To reproduce from the repository root, point `model` at the extracted, checksum-verified GigaSpeech model and `libri` at the `LibriSpeech/dev-clean` directory prepared in the linked evaluation protocol:

```sh
set -eu
scratch=$(mktemp -d)
rev=4854e39b7f8c0e14d387d4e135aa10486f5158bf
base="https://raw.githubusercontent.com/MycroftAI/Precise-Community-Data/$rev"
mkdir "$scratch/clips"
curl -fsSL "$base/licenses/license-20190813-el-tocino.txt" -o "$scratch/license.txt"
grep -E '^(heycomputer|computer)/en/[-a-z0-9]+\.wav$' "$scratch/license.txt" > "$scratch/paths.txt"
test "$(grep -c '^heycomputer/en/' "$scratch/paths.txt")" -eq 10
test "$(grep -c '^computer/en/' "$scratch/paths.txt")" -eq 10
while IFS= read -r path; do
  curl -fsSL "$base/$path" -o "$scratch/clips/${path##*/}"
done < "$scratch/paths.txt"
uv run --locked --with soundfile==0.13.1 python -m experiments.librispeech_background \
  "$libri" "$scratch/background" --first-speakers 8
for beam in 4 12; do
  uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase 'Hey Computer' --beam "$beam" \
    "$scratch"/clips/*.wav > "$scratch/clips-$beam.jsonl"
  jq -s 'group_by(.wav | split("/") | last | split("-") | first)[] |
    {group: (.[0].wav | split("/") | last | split("-") | first), clips: length,
     accepted: (map(select(.events | length > 0)) | length),
     offsets_s: (map(.events[].emitted_s) | sort)}' "$scratch/clips-$beam.jsonl"
  uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase 'Hey Computer' --beam "$beam" \
    --manifest "$scratch/background/manifest.json" --split test
done
```

## Finer audio delivery on human wakes

Audio delivered in 100 ms blocks can make a decoded event appear later than necessary. On the same licensed human clips and same eight LibriSpeech chapter streams as the [Hey Computer replay](#human-hey-computer-replay), vary only delivery cadence (100 vs. 20 ms). Use beam 4, boost 1.0, threshold 0.25 and a fixed 500 ms silence tail. Keep the phrase and files identical on both sides.

| Chunk | Target hits | Prefix-omission false accepts | Background false wakes | First event offsets from clip start |
| --- | ---: | ---: | ---: | --- |
| 100 ms | 10/10 | 0/10 | 0 in 1,911.990 s | 1.50 s (3), 1.80 s (7) |
| 20 ms | 10/10 | 0/10 | 0 in 1,911.990 s | 1.44 s (3), 1.76 s (7) |

Each target emitted once at both cadences. Pairing by recording, the 20 ms run emitted 60 ms earlier on three clips and 40 ms earlier on seven. Subtracting the same phrase end on both sides would cancel it, so this measures the **change in replay delay**, not absolute phrase-end delay. These timestamps are based on delivered audio, not elapsed time on the target runtime. The background upper bound remains 5.64/hour per configuration; the reused exposure cannot be pooled, and `Computer` only tests prefix omission. This does not establish a release pass or justify changing the browser cadence without on-device timing.

After preparing `model` and `$scratch/{clips,background}` with the preceding recipe, replay offline using the same dependencies:

```sh
for ms in 100 20; do
  uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase 'Hey Computer' --chunk-ms "$ms" \
    "$scratch"/clips/*.wav > "$scratch/cadence-$ms.jsonl"
  uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase 'Hey Computer' --chunk-ms "$ms" \
    --manifest "$scratch/background/manifest.json" --split test
done
jq -s 'group_by(.wav) | map(select(length == 2 and all(.[]; (.events | length) == 1)) |
  (.[1].events[0].emitted_s - .[0].events[0].emitted_s) * 1000 | round) |
  group_by(.) | map({delta_ms: .[0], clips: length})' \
  "$scratch/cadence-100.jsonl" "$scratch/cadence-20.jsonl"
```

## Wider search on public Athena wakes

Does the wider beam recover human wakes on a corpus where the baseline misses, unlike the earlier `Hey Computer` replay? Compare beam 4 to beam 12 on `Athena` without changing the [pinned INT8 GigaSpeech model](evaluation.md#frozen-model-replay-experiment), threshold (0.25), boost (1.0), trailing blanks (one), chunk size (100 ms), or silence tail (500 ms). Neither set of clips was used to tune the operating points for this comparison.

Use the English WAVs named in the [Athena grant](https://github.com/MycroftAI/Precise-Community-Data/blob/4854e39b7f8c0e14d387d4e135aa10486f5158bf/licenses/license-20190801-el-tocino.txt) and [Amelia grant](https://github.com/MycroftAI/Precise-Community-Data/blob/4854e39b7f8c0e14d387d4e135aa10486f5158bf/licenses/license-20191118-amelia.txt), both public-domain dedications. All 705 inputs are 16 kHz mono 16-bit PCM. Collapse ten exact PCM duplicate pairs in Athena; there are no exact duplicates within Amelia or across labels. `Amelia` is a rough phonetic control: it shares an initial unstressed vowel in common pronunciations, a stressed /i/ and a final unstressed vowel, but differs in consonants and syllable structure. It does not stand in for a set of close substitutions. The [Amelia submission](https://github.com/MycroftAI/Precise-Community-Data/commit/68cd7e89f8fe3bab8edd63ff898de263c580bd92) describes eight speakers, but neither set provides clip-level speaker/session assignments. The Athena target clips and Amelia negatives come from different collections, so phrase and recording conditions may be confounded.

| Beam | Athena clip hits | Amelia false accepts | Background false wakes | One-sided 95% background upper bound |
| --- | ---: | ---: | ---: | ---: |
| 4 | 244/472 (51.7%) | 0/223 | 0 in 1,911.990 s | 5.64/hour |
| 12 | 307/472 (65.0%) | 0/223 | 0 in 1,911.990 s | 5.64/hour |

On Apple silicon in offline Python replay, beam 12 recovered 65 clips beam 4 missed, lost two hits, and left 163 clips missed by both. On the 242 shared hits, the first event's audio offset was unchanged on 240 clips and 300 or 400 ms earlier on one clip each. That is a paired offset difference, not absolute phrase-end latency: there are no verified phrase-end timestamps, and decode wall time was not measured. Background is the same eight LibriSpeech chapters as in the earlier tests; do not pool exposure. This is a real improvement on one non-pilot phrase, not a release gate pass or a reason to change the live beam. The comparison does not establish speaker-disjoint recall, adequate false-wake exposure, or browser timing.

From the repository root, set `model` and `libri` as in the [Hey Computer recipe](#human-hey-computer-replay), then run:

```sh
set -eu
scratch=$(mktemp -d)
rev=4854e39b7f8c0e14d387d4e135aa10486f5158bf
base="https://raw.githubusercontent.com/MycroftAI/Precise-Community-Data/$rev"
mkdir "$scratch/clips"
curl -fsSL "$base/licenses/license-20190801-el-tocino.txt" -o "$scratch/athena.txt"
curl -fsSL "$base/licenses/license-20191118-amelia.txt" -o "$scratch/amelia.txt"
grep -E '^athena-en-[0-9a-f-]+\.wav$' "$scratch/athena.txt" | sed 's@^@athena/en/@' > "$scratch/paths.txt"
grep -E '^amelia/en/amelia-[0-9a-f-]+\.wav$' "$scratch/amelia.txt" >> "$scratch/paths.txt"
test "$(grep -c '^athena/' "$scratch/paths.txt")" -eq 482
test "$(grep -c '^amelia/' "$scratch/paths.txt")" -eq 223
export scratch base
xargs -P 8 -n 1 sh -ec 'curl --retry 2 -fsSL "$base/$1" -o "$scratch/clips/${1##*/}"' _ < "$scratch/paths.txt"
uv run --locked --with soundfile==0.13.1 python -m experiments.librispeech_background \
  "$libri" "$scratch/background" --first-speakers 8
for beam in 4 12; do
  uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase Athena --beam "$beam" \
    "$scratch"/clips/*.wav > "$scratch/beam-$beam.jsonl"
  uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase Athena --beam "$beam" \
    --manifest "$scratch/background/manifest.json" --split test
done
python3 - "$scratch" <<'PY'
from collections import Counter
from pathlib import Path
import hashlib, json, sys, wave

root = Path(sys.argv[1])
events = {}
for beam in (4, 12):
    with (root / f'beam-{beam}.jsonl').open() as lines:
        events[beam] = {Path(r['wav']).name: r['events'] for r in map(json.loads, lines)}
seen = {}
counts = Counter()
deltas_ms = Counter()
for path in sorted((root / 'clips').glob('*.wav')):
    label = path.name.split('-')[0]
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        digest = hashlib.sha256(wav.readframes(wav.getnframes())).digest()
    if digest in seen:
        assert seen[digest] == label, 'same PCM under two labels'
        continue
    seen[digest] = label
    a, b = (events[beam][path.name] for beam in (4, 12))
    counts[label, bool(a), bool(b)] += 1
    if label == 'athena' and a and b:
        deltas_ms[round(1000 * (b[0]['emitted_s'] - a[0]['emitted_s']))] += 1
print('label, beam 4 hit, beam 12 hit:', sorted(counts.items()))
print('shared-hit delta (ms) and clip count:', sorted(deltas_ms.items()))
PY
```

## Lower acceptance threshold on public Athena wakes

Test whether wider search leaves usable human wake candidates below the existing acceptance threshold. Compare 0.25 with 0.15 at beam 12, with the model, boost (1.0), one trailing blank, 100 ms chunk size, and 500 ms silence tail unchanged. The inputs and exact-PCM deduplication are the same as in the [Athena beam experiment](#wider-search-on-public-athena-wakes); neither clips nor exposure are new. These are exploratory offline Python replays on Apple silicon.

| Threshold | Athena clip hits | Amelia false accepts | Background false wakes | One-sided 95% background upper bound |
| --- | ---: | ---: | ---: | ---: |
| 0.25 | 307/472 (65.0%) | 0/223 | 0 in 1,911.990 s | 5.64/hour |
| 0.15 | 339/472 (71.8%) | 0/223 | 0 in 1,911.990 s | 5.64/hour |

The lower threshold recovered 32 clips and lost none; 133 still missed. The first delivered-audio offset was identical on all 307 shared hits. That comparison excludes the newly recovered clips, and there are no verified phrase-end annotations or measurements of runtime delay. Amelia is only a rough phonetic control. This small, reused background sample cannot rule out an increase in false-wake rate. Do not lower the live threshold on this evidence; test on independent intended wakes, closer negatives, and substantially more continuous speech first.

After preparing `model`, `scratch/clips` and `scratch/background` as in the [Athena recipe](#wider-search-on-public-athena-wakes), run:

```sh
set -eu
for threshold in 0.25 0.15; do
  uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase Athena --beam 12 --threshold "$threshold" \
    "$scratch"/clips/*.wav > "$scratch/clips-$threshold.jsonl"
  uv run --locked --offline --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase Athena --beam 12 --threshold "$threshold" \
    --manifest "$scratch/background/manifest.json" --split test
done
python3 - "$scratch" <<'PY'
from collections import Counter
from pathlib import Path
import hashlib, json, sys, wave

root = Path(sys.argv[1])
events = []
for threshold in ('0.25', '0.15'):
    with (root / f'clips-{threshold}.jsonl').open() as lines:
        events.append({Path(r['wav']): r['events'] for r in map(json.loads, lines)})
assert events[0].keys() == events[1].keys() and len(events[0]) == 705
seen = {}
counts = Counter()
offsets_ms = Counter()
for path in sorted(events[0]):
    label = path.name.split('-')[0]
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        digest = hashlib.sha256(wav.readframes(wav.getnframes())).digest()
    if digest in seen:
        assert seen[digest] == label, 'same PCM under two labels'
        continue
    seen[digest] = label
    a, b = (e[path] for e in events)
    counts[label, bool(a), bool(b)] += 1
    if label == 'athena' and a and b:
        offsets_ms[round(1000 * (b[0]['emitted_s'] - a[0]['emitted_s']))] += 1
print('label, 0.25 hit, 0.15 hit:', sorted(counts.items()))
print('shared-hit delta (ms) and clip count:', sorted(offsets_ms.items()))
PY
```

## How to add an experiment

1. Record the hypothesis, the baseline, and exactly what changes. Pin the model revision, dependencies, decoding settings, and whether scores are from clip replay or continuous audio.
2. Point to the reproducible command and a manifest or fixture generator. Record prompt, split, voice/session policy, and negative exposure. Keep consented recordings and private paths out of Git.
3. Freeze the operating point before independent evaluation. Publish hits, misses, false accepts with denominators, and timing when measured. Separate synthetic, human clip, and continuous-stream evidence; include null results and regressions.
4. State the decision and any known confounds. Commit the record with its harness and tests and push the research branch. Updating this log does not authorize a product merge or deployment.

## Next evaluation milestone

Run the fixed shared-model baseline on consented Neo, Mycroft, Copernicus, and Nova speech, including near misses and continuous background audio. The [numeric pilot gate](evaluation.md#next-accuracy-gate) now reports insufficient evidence separately for each metric. No human pilot has been run for these phrases.

The [pilot planner](evaluation.md#prepare-the-human-pilot) produces private, shuffled prompt sheets and benchmark templates. Tests exercise the generated manifest format and verify that missing annotations and overlapping speaker IDs are rejected. This is evaluation infrastructure, not a detector change or an accuracy result.
