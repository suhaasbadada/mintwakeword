# Two-phrase spliced human replay

Unlike isolated-clip replay, the detector processes one uninterrupted stream per phrase: target and control clips alternate, with over two seconds of zeros between them. Scoring slots include each clip and its following gap. They measure detections, not phrase-end latency. These are real human utterances in an artificial stream; this is not continuous conversation, a held-out speaker test, or a false-wakes-per-hour measurement.

For each phrase use the first three WAVs by filename from each class in the public-domain [Athena/Amelia](experiment-log.md#wider-search-on-public-athena-wakes) and [Hey Computer/Computer](experiment-log.md#human-hey-computer-replay) recipes. With both pinned models cached (see [model notes](athena-asr.md)), run the following once per phrase, passing the sorted target and control lists (shell arrays below):

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline --with faster-whisper==1.2.1 \
  --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
  python -m experiments.spliced_wake_replay --phrase "$phrase" \
  --kws-model "$kws" --asr-model "$whisper_base_dir" \
  --positive "${positives[@]}" --control "${controls[@]}"
```

Sherpa used beam 12 and threshold 0.15. Whisper Base used 2 s trailing windows and 400 ms hops, either ungated or with the −40 dBFS energy gate and 400 ms lookback. No model saw the scoring slots.

| Phrase | Sherpa hits / control accepts | Ungated Whisper | Gated Whisper | Whisper calls ungated → gated |
| --- | --- | --- | --- | --- |
| Athena | 0/3 · 0/3 | 3/3 · 0/3 | 2/3 · 0/3 | 62 → 20 |
| Hey Computer | 3/3 · 1/3 | 3/3 · 0/3 | 3/3 · 0/3 | 64 → 36 |

The gate dropped one target that ungated Whisper detected. Whisper did not add a control accept on these clips, but a union with Sherpa would retain Sherpa's prefix-omission error. The artificial gaps help the gate skip windows; the call reduction does not predict real workloads. Do not promote this gate: compare an independent speech detector or a longer lookback on more human wakes, and test on conversational audio before inferring any real-world gain.
