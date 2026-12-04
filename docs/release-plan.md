# MintWakeWord release plan

**Deliverable:** type a custom phrase, compile a small portable package, and detect it offline in a supported runtime. A fixed shared model is allowed; user recordings, enrollment, and per-phrase training are not. The browser demo and the legacy `.wake` v1 runtime do not establish this end-to-end result.

1. **Lock a multi-phrase development benchmark.** Keep Athena as a diagnostic, not a release proxy. Include short, long, and confusable phrases; use public human examples where licensed and document unavailable targets instead of substituting synthetic positives. Separate speakers and sessions wherever metadata permits. Keep close negatives, command contexts, and continuous background distinct. Freeze settings on development and reserve independent evidence for the go/no-go decision.
2. **Test whether the full-clip gain survives causal replay.** First use a simple fixed-hop, trailing-window Whisper Base reference with no access to future samples or pre-cut targets. Compare against the fixed streaming baseline on the same input, recording which baseline misses are recovered, extra wakes, actual decode work and lag. This reference separates the windowing/recognition question from the choice of speech trigger. Then test a lightweight independent candidate generator; one triggered only by a baseline hit cannot recover its misses. If the added stage cannot show incremental recall at a comparable false-wake rate, or misses the latency/compute budget, don't promote it. Keep the large ASR model a research reference unless measured otherwise.
3. **Choose the smallest candidate that holds up across phrases.** Compare a fixed compact acoustic encoder and bounded pronunciation variants against the streaming reference. Change one part at a time. Measure package bytes separately from shared weights, along with peak memory, sustained compute and audio overruns. Preserve `.wake` v1 compatibility; don't promise a new artifact format before choosing the runtime.
4. **Verify and release per supported runtime.** With locked settings, require ≤15% misses, ≥20 hours of unique target-absent audio with a one-sided 95% upper bound ≤0.5 false wakes/hour, and p95 phrase-end latency ≤500 ms on the claimed runtime. Apply the [pilot protocol](evaluation.md#next-accuracy-gate), inspect sound-alikes and accent groups separately, and test the actual offline text-to-wake workflow. ESP32 is a later device target, not a prerequisite for other runtimes.

Scheduled work should take the first unblocked item, push verified code and reproducible evidence, and record a null result rather than repeatedly tuning Athena. The [full-clip result](athena-asr.md) establishes a recall lead, not a streaming or hardware pass.

## First experiment: no pre-cut target boundaries

Use a continuous development manifest with independently annotated phrase ends, including wakes immediately followed by speech. First run the keyword baseline and the fixed-hop reference against the same manifest:

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline --with faster-whisper==1.2.1 \
  python -m experiments.asr_window_replay "$whisper_base_dir" "$manifest" \
  --phrase Athena --split dev --window-ms 2000 --hop-ms 400 --details
```

The reference uses only samples delivered so far, doesn't decode at EOF, and suppresses consecutive positive windows. Suppression can merge rapid repeat wakes, so inspect the paired event rows. Replay offsets exclude inference and queue delay; separately measure wall-clock phrase-end latency on the chosen runtime. Log verifier calls/hour and decode time to screen out impractical settings. If all 472 Athena examples can be used in an annotated stream and the baseline retains 339, the combination needs 63 net recoveries to reach 402 hits (the 85% floor). If input or baseline results change, recompute from the paired replay instead. Drop this configuration if it cannot deliver enough recoveries within the false-wake and latency budgets. Do not select settings on held-out data.

For the next diverse human clip panel, audit the audio terms in the [pinned Picovoice benchmark](https://github.com/Picovoice/wake-word-benchmark/tree/84919190fb1891bf0936dcb577d9268e467f876f/audio); start with Jarvis and Snowboy if the terms permit. Keep the existing public *Hey Computer* versus *Computer* prefix-omission control, and mark earlier View Glass/Smart Mirror development audio as reused. Deduplicate decoded PCM across sources and report unknown speaker provenance. For continuous conversation, consider the [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) under its terms; count one channel per meeting rather than treating the same meeting from multiple microphones as independent exposure.
