# Template variance normalization: negative result on Athena

The v1 frontend already drops c0 and subtracts each coefficient's mean in both the template and each candidate window. This ablation adds standard-deviation scaling, using a floor of 0.5 per coefficient and keeping the existing scale of 8 before rounding to int8. It uses the same Flite `kal16` reference PCM, streaming candidate windows, banded DTW, and energy filter. The experimental template stays in memory; no `.wake` bytes or live defaults change.

Generate the public-domain WAVs as described in the [Athena recipe](experiment-log.md#wider-search-on-public-athena-wakes), then run with Flite 2.2 on PATH:

```sh
uv run --locked python -m experiments.cmvn_replay --phrase Athena --phones 'ax th iy n ax' \
  --positive "$scratch"/clips/athena-*.wav --control "$scratch"/clips/amelia-*.wav
```

The probe deduplicates exact PCM and compares each clip's lowest distance. For each frontend, the first and third lowest control scores set strict boundaries, yielding at most zero or two control accepts. The score scales differ, so the same numeric threshold would not be a fair comparison.

| Accepted Amelia clips (of 223) | v1 mean only: Athena hits (of 472) | Mean + variance: Athena hits (of 472) |
| --- | ---: | ---: |
| 0 | 251 | 114 |
| 2 | 300 | 200 |

These are in-sample operating points on bounded clips, not ship thresholds. Amelia is a rough phonetic control from a separate collection. Speaker independence, shorter near-misses, the always-on false-wake rate, and device latency were not measured. This result is a reason not to port this CMVN setting, not evidence against all normalization or against embeddings.

Keep follow-ups separate: try a small bank of existing Flite voices as one detector and compare at a matched false-accept budget; test open-ended alignment on wakes embedded in continuous audio (it cannot recover samples never captured). Frozen embedding templates are a different backend: verify model license and total frontend/runtime footprint, not just a single model file. Synthetic confusables can be compiler warnings or development inputs, but cannot certify a threshold for always-on use.
