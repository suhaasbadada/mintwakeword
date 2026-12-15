# MintWakeWord: paired human-speech model replay

December 14, 2026. This is evidence from contextual human recordings for three substitute phrases. The comparison uses existing local Sherpa tooling and leaves both the browser product and the compiler preview unchanged.

## Paired result

The 8-frame phone model alone matched 127/192 annotated occurrences of Operator, Think Engine and Voyager. GigaSpeech matched 169/192. Taking the first event from either model, with a 600 ms per-phrase cooldown, matched **175/192**. There were six recovered misses and zero lost hits.

| Phrase | First batch, baseline → combined | Second batch, baseline → combined | Baseline hits advanced |
| --- | ---: | ---: | ---: |
| Operator | 30/32 → 31/32 | 30/32 → 31/32 | 34/60 |
| Think Engine | 27/32 → 28/32 | 28/32 → 28/32 | 22/55 |
| Voyager | 25/32 → 27/32 | 29/32 → 30/32 | 26/54 |

The earlier shared hits advanced by a median of 160 ms, 87 were unchanged, and none moved later. Pooled hit-conditioned p95 moved from 666 to 626 ms on the delivered-audio clock. Cross-keyword accepts stayed at 3/576 phrase-clip checks; that denominator reuses clips for different keywords. The combination inherited one unmatched Operator event from the baseline. Neither model fired for any of these three phrases over the same 1,911.990 seconds of LibriSpeech chapter audio. The one-sided 95% upper bound is 5.64 false wakes/hour per phrase on this run; the same audio cannot be counted multiple times.

The separate Onword homophone test used matched pronunciations. On the second batch, the GigaSpeech `Onward` proxy hit 26/32 and accepted 4/4 ordinary `onward` clips. Both phone checkpoints hit 11/32 and accepted 1/4. This is a recall/false-accept tradeoff, not a basis for automatically generating an alias.

The work measures model complementarity. It does not isolate pronunciation tokens from differences in training, acoustic weights or encoder cadence. The telephone recordings are sentence mentions and may repeat speakers across calls. Cross-keyword controls do not measure close sound-alike rejection. The extra acoustic weights were 5,447,115 bytes versus 5,248,524 bytes for the baseline; browser cost was not measured.

Keep the dual-model result as a research comparator. Promotion requires an independently collected panel for the intended product phrases, close sound-alikes, longer continuous negatives, and measurement of browser CPU and real microphone-to-event latency.

## Reproduce

- Base harness: MintWakeWord research tree `29b250538bd8c68d9bd92815fd78f7efc9cfadb9`, identical to the local `efe2387` tree. Python 3.12, `sherpa-onnx==1.13.0`, `sentencepiece==0.2.3`, FFmpeg 8.0 and `soundfile==0.13.1` for chapter preparation.
- [GigaSpeech archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2), SHA-256 `f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a`. Use the three INT8 epoch-12, chunk-16 graphs.
- [Phone-model archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2), SHA-256 `68447f4fbc67e70eee3a93961f36e81e98f47aef73ce7e7ca00885c6cd3616a6` (matches GitHub release digest). Use the epoch-13 INT8 encoder and joiner, FP32 decoder, all from the matching chunk checkpoint, and the supplied English phone dictionary. Chunk 8 is the early-path candidate; chunk 16 is an exploratory comparison.
- [WUW Corpus II](https://github.com/wake-up-word/wuw-corpus-ii/tree/edd16fe0e8c861daef05e6778016764e20b3d628), CC BY-SA 4.0, credit Veton Këpuska, *Wake-Up-Word Speech Recognition* (2011), DOI `10.5772/16242`. The second selection excludes all first-batch call IDs; a decoded-PCM SHA-256 check found 256 unique recordings across the two batches. Call IDs do not identify speakers.
- [LibriSpeech dev-clean](https://www.openslr.org/12), publisher MD5 `42e2234ba48799c1f50f24a7926300a1`. Use `experiments.librispeech_background … --first-speakers 8` for chapter manifests. For the Onword controls, use the four untrimmed passages with transcript whole-word `ONWARD`, `ON WORD` or `ONWARDS` (all four were `ONWARD`); append them as `near_miss` rows with their LibriSpeech reader IDs to the second batch's 32 Onword positives.
- Fixed settings: beam 4, keyword score 1.0, threshold 0.25, one trailing blank, 20 ms audio delivery, 500 ms EOF pad, one fresh stream per clip or chapter. Match within −200 to +1,000 ms from the annotated end. No per-phrase tuning.

From the research tree, set `gigaspeech` and `phone` to the absolute paths of the extracted model directories. Use the pinned Python environment. Preparation downloads only the pinned corpus index and selected speech. Keep the scratch directories private. Replay runs offline. The manifest split named `test` is a harness convention, not an independent test set.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
scratch=$(mktemp -d)
for batch in first second; do
  out="$scratch/$batch"
  mkdir -p "$out/background"
  printf '[]\n' > "$out/background/manifest.json"
  if [ "$batch" = first ]; then
    (cd "$out" && python -m experiments.prepare_wuw)
  else
    (cd "$out" && python -m experiments.prepare_wuw --new-sessions)
  fi
  for phrase in Operator 'Think Engine' Voyager; do
    slug=$(printf '%s' "$phrase" | tr '[:upper:] ' '[:lower:]-')
    python -m experiments.replay_phone "$gigaspeech" "$out/$slug.json" "$phrase" gigaspeech > "$out/$slug-base.json"
    python -m experiments.replay_phone "$phone" "$out/$slug.json" "$phrase" phone8 > "$out/$slug-phone.json"
    python -m experiments.compare_phone "$out/$slug-base.json" "$out/$slug-phone.json"
  done
done
```

The comparison merges independent event timestamps in chronological order and suppresses further events less than 600 ms after the last accepted event. It does not look at labels to decide when to emit. Matching and latency calculation happen afterward. The result is a replay of the decision rule, not a browser timing measurement. `--onward-proxy` runs the GigaSpeech spelling `Onward` against the Onword manifest when testing like-for-like homophones.
