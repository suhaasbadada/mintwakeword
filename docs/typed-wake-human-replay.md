# Typed `.wake` v1 on human development audio

Question: does the offline typed-phrase compiler make the legacy synthesized-template detector a release candidate? **No.** The compiler changes how the pronunciation is chosen, not how the detector separates human wakes from other speech.

## Matched replay

On `4517c3d` plus the typed compiler diff, generated `.wake` v1 with Flite 2.2 `kal16` and no explicit phones. Replayed the existing WUW development fixture (`ff3fabe`), eight annotated contextual human wakes per phrase and 1,911.990 seconds of shared LibriSpeech negative exposure. Each manifest was scored by `mintwakeword.benchmark.run` over the release build of the Rust replay binary, using its emitted timestamps, default matching window (−0.2/+1.0 s), and `dev` split. Detector state carries across utterance joins within each WAV. The old shared-model baseline on this same development fixture hit 21/32; that is context, not a newly rerun comparison.

| Phrase | 2.0: hits / background false wakes | 2.5: hits / background false wakes | 3.0: hits / background false wakes |
| --- | ---: | ---: | ---: |
| Operator | 0/8 · 0 | 0/8 · 0 | 0/8 · 0 |
| Think Engine | 0/8 · 0 | 0/8 · 0 | 0/8 · 0 |
| Onword | 0/8 · 5 | 3/8 · 313 | 5/8 · 798 |
| Voyager | 0/8 · 0 | 2/8 · 4 | 3/8 · 60 |

Onword also emitted 1/19/54 unmatched events on wake-containing streams at the three settings. All phrase-specific false-wake counts reuse the same audio; do not sum the exposure. This is exploratory, microphone behavior is unverified, and these reports cannot satisfy the human release gate. Logs and generated packages are local under `mint-human.T1q1zWHC` in the OpenCode temporary artifact directory; no recordings were added to the repository.

## Decision

Keep typed `.wake` v1 generation for compatibility and experimentation. Do not change the default threshold or promote the v1 detector. Stop this v1 threshold sweep: added sensitivity bought too little recall for the increase in false wakes. For the next development-only experiment, evaluate one independently triggered compact shared-model candidate, against the same causal baseline and timestamped streams; compare incremental matches with unmatched events and decode cost before choosing a portable implementation. Require independent human evidence before release.

### Comparison harness

Run `uv run --offline --locked python -m experiments.paired_causal MANIFEST --baseline '["/path/to/adapter", "arg"]' --candidate '["/path/to/adapter", "arg"]'`. Each local adapter gets a WAV path as its last argument and returns one JSON object with `duration_s` and `events` containing `emitted_s`. Flag EOF-only events `in_padding: true` so they cannot score. Each adapter must process the recording causally; the harness does not certify how it produced the trace. Replay wall time includes process startup and is not microphone latency. The development runner checks PCM duration, uses the same validated streams in both lanes, and reports target-level recoveries and losses, near-miss changes, and false-wake deltas. It does not score the test split.

Verified the harness on `operator.json` with the same Rust v1 adapter in both lanes: 16 streams, eight annotated targets, 2,089.863 seconds total audio, identical summaries and no artificial paired gains or losses. This is a reproducibility control using existing development audio. No distinct eligible compact candidate was verified in the local cache, so no new model accuracy result is claimed. Next: pin a compact, independently triggered model and its license, use the locked shared-model baseline rather than v1, and run the matched comparison before investing in a port.
