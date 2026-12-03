# Athena: broaden pronunciations, not the alphabet

Adding symbols to a lookup table cannot make a frozen acoustic model emit new phones. Adding a second sequence made of phones the model already knows is a different intervention, and not the same as [alternate text tokenizations](keyword-tokenizations.md). This probe compares the canonical `/ə θ iː n ə/` with the union of that pronunciation and `/ʌ θ iː n ə/`, varying only the unstressed onset vowel. Both scores use the same frozen Wav2Vec2 logits and the existing experimental preview cutoff (−8 log odds), with no rival penalty applied to either decision. This tests a narrow mapping hypothesis, not arbitrary edit distance or blanket accent coverage.

## Reproduce

Prepare `scratch/clips` using the [Athena and Amelia public-domain recording recipe](experiment-log.md#wider-search-on-public-athena-wakes). With the [pinned model already cached](evaluation.md#offline-contrastive-verifier-probe), run:

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline --with torch==2.8.0 --with transformers==4.57.6 \
  python -m experiments.contrastive_replay --greedy \
  --target 'ax th iy n ax' --target 'ah th iy n ax' --rival 'ax m iy l y ax' \
  "$scratch"/clips/*.wav > "$scratch/phones.jsonl"
```

Sort by WAV basename and retain the first row for each SHA-256 of the decoded PCM bytes (not the WAV header). Compare `canonical >= -8` and `union >= -8` in each retained row, using `float()` to handle serialized infinities. `greedy_phones` is the most likely label per frame with repeated labels collapsed before blank removal. A missing sequence in this path is not evidence that no posterior mass supports the sequence. The optional field is for local diagnostics; the CLI writes local paths and inferred phone sequences, so don't publish raw rows from private audio.

## Results

| Deduplicated human clips | Canonical | With alternate onset | Paired changes |
| --- | ---: | ---: | --- |
| Athena intended wakes | 280/472 (59.3%) | 299/472 (63.3%) | 19 recovered, none lost |
| Amelia rough controls (false accepts) | 0/223 | 0/223 | None |

The alternate onset recovered a real subset without moving the cutoff, but 173 intended clips still missed. Against the earlier beam-12 shared-model decisions at threshold 0.25, seven of the 19 newly recovered clips also missed in the shared model. This is a comparison of independent bounded-clip scores, not a deployed cascade.

Only 6 of the 173 remaining misses had the exact `/θ iː n/` substring on the greedy path. Common paths included `/ɐ s i n ɐ/`, `/a s i n a/` and `/ɐ f i n ɐ/`. These are encoder outputs, not human phonetic annotations. They show why swapping the first vowel alone is insufficient, not that the speakers actually replaced those consonants. Even 157 of the 280 canonical hits lacked the exact core on the greedy path; scoring alternative alignments matters.

`/ɐ/` and `/i/` are already in the pinned model's vocabulary but are not the canonical Flite mappings for `ax` and `iy`. Prefer testing a bounded, model-specific mapping for those symbols on separate speakers over accepting arbitrary consonant substitutions, which can turn other names into the wake phrase. A research alternative is a shared streaming audio/text matcher, such as [Kim & Hwang's W-CTC open-vocabulary approach](https://doi.org/10.21437/Interspeech.2025-193), if reusable weights and offline compute fit; this replay did not test that system.

This is exploratory: speakers aren't identifiable across clips, Amelia is only a rough control, and there was no continuous background replay, phrase-end latency measurement, or portable-runtime validation. Do not change live settings based on this result.
