# Vosk versus frozen Sherpa on WUW development streams

Vosk is a different trigger: it uses Kaldi streaming word recognition with the bundled acoustic model and language graph, not Sherpa's transducer keyword beam or PocketSphinx keyword search. The candidate is [Vosk Small US English 0.15](https://alphacephei.com/vosk/models), Apache-2.0, 41,205,931 bytes downloaded and 70,898,967 bytes extracted. This is compact for general ASR, not a microcontroller-sized model. Use the [official archive](https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip), SHA-256 `30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498`. The experiment uses Apache-2.0 `vosk==0.3.44` (the macOS universal2 wheel), `sherpa-onnx==1.13.0`, `sherpa-onnx-core==1.13.0`, and `sentencepiece==0.2.3` with Python 3.12 and NumPy 2.2.6.

Feed both lanes in 100 ms chunks. Open one recognizer stream per WAV; none of the fixture's internal joins reset it. Vosk uses its unrestricted language graph and native endpointing. It emits on the second consecutive partial containing the exact contiguous phrase at the same token position or on an endpoint result, deduplicated by position within a native segment. It never flushes at EOF. Word-position stability is a heuristic: partial revisions can change earlier tokens, and a stable partial can still be wrong. An out-of-vocabulary word is rejected, not silently replaced. Sherpa uses the [pinned GigaSpeech INT8 checkpoint](evaluation.md#frozen-model-replay-experiment), beam 4, boost 1, threshold 0.25, one tokenization, and one trailing blank. Its standard 500 ms tail is retained but padding-only events cannot score. These settings are fixed across phrases; no threshold sweep or phrase-specific tuning.

Use the existing `ff3fabe` fixture: eight continuous WUW streams (assembled from CC BY-SA 4.0 WUW Corpus II, Veton Këpuska, DOI `10.5772/16242`), totaling 177.873 s and eight target annotations per phrase; and the same eight LibriSpeech dev-clean chapters (1,911.990 s) for each phrase. The scoring window is −200/+1,000 ms around the annotated end. Emission delay measures delivered audio, not microphone or device latency. Replay wall time includes per-stream setup, decoding and I/O but excludes model load; models reside in the same process. Do not pool the reused background duration. These are development results on assembled telephone speech, not evidence for the product release gate.

## Results

Each arrow is Sherpa → Vosk. Replay ran on Apple M5 with networking denied.

| Target | Hits / 8 | Recovered / lost | Background false wakes | Unmatched wakes on positive streams | Phrase-end p95 (ms) | Replay wall time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Operator | 8 → 8 | 0 / 0 | 0 → 0 | 0 → 1 | 758 → 544 | 17.0 → 41.5 |
| Think Engine | 7 → 6 | 0 / 1 | 0 → 0 | 0 → 0 | 715 → 649 | 17.3 → 42.5 |
| Voyager | 6 → 6 | 1 / 1 | 0 → 0 | 0 → 1 | 693 → 393 | 18.1 → 46.0 |
| Onword | 0 → unsupported | — | — | — | — | — |

Onword is absent from the Vosk vocabulary (exit 2); only its Sherpa positive streams were checked. Across the 24 supported targets, 19 hits were shared and two targets were missed by both. Vosk recovered Voyager on `stream-05` but lost Voyager on `stream-06` and Think Engine on `stream-04`. On shared hits, median delivery was 300 ms earlier for Operator and Voyager and unchanged for Think Engine. Per-lane p95 compares each lane's own hit set. No close sound-alike clips were scored, and even zero background events leaves a one-sided 95% upper bound of 5.64 wakes/hour per phrase. Vosk took 2.4–2.5× as much replay wall time: 1.99–2.20% of audio duration compared with Sherpa's 0.81–0.86%. This is a host compute proxy, not device power or always-on battery usage.

**Decision:** Do not port Vosk or change detector defaults. It traded away more targets than it recovered, added unmatched positive-stream events, and cannot represent arbitrary typed names. Retain Sherpa as the research baseline; prioritize a consented intended-invocation and close-rival pilot with frozen settings before choosing a runtime to ship.

## Reproduce

To reproduce, point `FIXTURE` at the existing `ff3fabe` development manifests and `SHERPA` at the checksum-verified extracted [Sherpa archive](evaluation.md#frozen-model-replay-experiment). Run from the repo root. Setup may download packages; replay requires only local files.

```sh
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip \
  -o vosk-model-small-en-us-0.15.zip
echo '30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498  vosk-model-small-en-us-0.15.zip' \
  | shasum -a 256 -c -
unzip vosk-model-small-en-us-0.15.zip
uv sync --locked
uv pip install vosk==0.3.44 sherpa-onnx==1.13.0 sherpa-onnx-core==1.13.0 sentencepiece==0.2.3
for phrase in Operator 'Think Engine' Voyager; do
  slug=$(printf '%s' "$phrase" | tr '[:upper:] ' '[:lower:]-')
  uv run --offline --no-sync python -m experiments.vosk_replay \
    "$FIXTURE/$slug.json" "$SHERPA" vosk-model-small-en-us-0.15 "$phrase"
done
```
