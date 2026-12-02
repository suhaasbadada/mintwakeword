# Alternate keyword tokenizations

`experiments.frozen_replay --tokenizations N` asks SentencePiece for up to eight ranked segmentations of the same phrase. It retains the canonical sequence, skips invalid or duplicate alternatives, and assigns every retained sequence the same wake label in a single Sherpa search. No model weights, training, enrollment, or live settings change. The default is one sequence. Alternatives compete within the same finite beam; they do not guarantee a superset of the default detections.

## Paired replay

Compare `--tokenizations 1` and `--tokenizations 4` with the pinned GigaSpeech model, beam 12, threshold 0.25, boost 1.0, one trailing blank, 100 ms audio delivery, and 500 ms end padding. Prepare the clips using the [public Athena protocol](experiment-log.md#wider-search-on-public-athena-wakes), including exact PCM deduplication, or the [synthetic fixture generator](../experiments/synthetic_pilot.py). For the synthetic set, run each phrase separately against the clips assigned to that phrase in its manifest. For example:

```sh
for paths in 1 4; do
  uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase Athena --beam 12 \
    --threshold 0.25 --tokenizations "$paths" "$scratch"/clips/*.wav \
    > "$scratch/tokenizations-$paths.jsonl"
done
```

| Input | One path: hits / false accepts | Up to four paths: hits / false accepts |
| --- | --- | --- |
| Human Athena vs. Amelia | 307/472 · 0/223 | 307/472 · 0/223 |
| Synthetic Neo, Mycroft, Copernicus, Nova | 19/24 · 3/78 | 19/24 · 2/78 |

All Athena/Amelia clip decisions were identical. The only change on the synthetic set was rejection of one Neo negative, with no change in intended-wake decisions. This does not validate improved false-wake performance: no continuous background was replayed for this change and Amelia is only a rough phonetic control. Keep the option for research, not as a live detector change.
