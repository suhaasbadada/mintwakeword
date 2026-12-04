# Offline human-pilot preflight

The public-corpus audits did not establish a complete, independently licensed panel for Hey Neo, Hey Mycroft, Hey Copernicus, and Hey Nova. Contextual WUW mentions, isolated words without session labels, and synthesized speech do not substitute for licensed intended invocations, immediate-command examples, or the specified close rivals. A valid preflight is a structural check on a local panel, not evidence that a suitable panel exists.

Use a private directory with the four manifests named as in `experiments.human_pilot_plan` (`hey-neo.json`, `hey-mycroft.json`, `hey-copernicus.json`, `hey-nova.json`). Use the [existing pilot prompt list](evaluation.md#human-pilot-normal-wake-phrases-and-close-negatives) and benchmark WAV format. Keep manifests, recordings, evidence references, and diagnostic logs out of Git.

Before including an input, a reviewer independently checks the source and its terms for the exact recording, the speech role, and the speaker/session mapping. In addition to the benchmark fields, each row needs:

| Field | What to record locally |
| --- | --- |
| `source_ref` | A stable source identifier that resolves to the recording (pin the release/revision and identify the exact clip). |
| `rights_ref` | A reference to the license or consent record authorizing this evaluation of that clip. A tool, website, or model license does not cover audio by itself. |
| `speaker`, `session` | Stable pseudonyms, consistent across all four manifests and sources. Different filenames or call IDs do not establish different speakers. For this preflight, use background recordings with a known single speaker and session. |
| `reviewed_as` | `intended_invocation` (wake alone), `immediate_command` (wake followed immediately by the specified command), `close_rival`, `close_rival_command`, or `background`. Match the actual reviewed audio, not just the filename or prompt. |

Positive clips must have exactly one `ends_s` timestamp marking the end of the wake phrase, not the end of the command. At least one valid background stream per split is needed for preflight. An independently reviewed background recording may be reused across targets **within** one split; do not combine its duration across targets. The check catches reused declared speaker/session IDs (case-insensitive across the panel) and exact decoded audio across splits. It cannot verify a license or annotation, identify a speaker under different aliases, detect overlapping excerpts, or establish whether an utterance really was intended. Exclude unverifiable inputs rather than filling required fields with guesses.

```sh
uv run --offline --no-sync python -m experiments.human_pilot_readiness "$PANEL"
```

The command is read-only. It returns JSON and exits `2` for missing or invalid inputs (including unreviewed provenance, missing prompt classes, or split leakage), or `0` if structurally ready. The benchmark parser reports the first invalid row per manifest; fix it and rerun to surface subsequent row errors. No detector or optional model library loads during audit-only use.

To run the fixed research baseline after preflight, use the [pinned GigaSpeech INT8 model](evaluation.md#frozen-model-replay-experiment), `sherpa-onnx==1.13.0`, `sherpa-onnx-core==1.13.0`, and `sentencepiece==0.2.3` installed locally:

```sh
uv run --offline --no-sync python -m experiments.human_pilot_readiness \
  "$PANEL" --model "$SHERPA" --split dev
```

Replay checks all five model file SHA-256 hashes and library versions before loading. It pins beam 4, boost 1, threshold 0.25, one tokenization, one trailing blank, and 100 ms delivery. Padding-only hits do not count. The numeric pilot gate runs with `--split test` and returns `1` if any target fails, separately from input errors (`2`). A ready preflight does not imply sufficient test evidence, acceptable accuracy, microphone latency, or hardware readiness. Use only verified independent human audio for results that inform the product. Generated PCM fixtures exercise the harness only.
