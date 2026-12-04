# Evaluation

See the [experiment log](experiment-log.md) for an index of results and decisions, including unsuccessful approaches.

## What we verified

The `Hey Nova` example generated a 770-byte package (SHA-256 `2b2a338e460b601b9c9551959ab22a5d9a7101677bd20f22cdbbdd27b703d890`) on Apple Silicon with Homebrew Flite 2.2 `kal16` and NumPy 2.2.6. Its synthesized reference scored 0 at the best alignment. The automated smoke test puts two instances into a longer WAV, reduces the amplitude of one, asserts event timing and silence rejection, and compares output with and without alternate PCM chunk boundaries. This does not measure human recognition.

In separate target-absent playback at the default `Hey Nova` threshold of **2.0**, Python and Rust each emitted **two false wakes on synthesized `Hey Noah` and two on synthesized `Hey Nora`**. This is an observed failure on synthetic audio, not a false-wake rate or a substitute for the planned study with human speakers.

## Historical sanity check: unrelated phrases only

Development-only check using the first 12 files by name from each of `audio/view glass` (target) and `audio/smart mirror` (non-target) in the [Picovoice wake-word benchmark](https://github.com/Picovoice/wake-word-benchmark). Each was converted with `ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le`; none of these recordings are bundled. With `v y uw g l ae s`, `kal16`, and threshold **2.0**, the baseline missed **12/12** target files and triggered on **0/12** non-target files. Target best distances: 2.781–6.108; non-target: 5.010–6.421. This small, clip-based check is not evidence of an always-on false-wakes/hour rate.

On the same development clips, generating the reference with `--voice awb` (requires that voice in your Flite build) and using a retrospectively selected `--threshold 3.5` would catch 11/12 target clips and trigger on 0/12 non-target clips. With that setting held fixed, a second set (filenames 13–32 in each directory, pinned to [8491919](https://github.com/Picovoice/wake-word-benchmark/tree/84919190fb1891bf0936dcb577d9268e467f876f/audio)) yielded **12/20 detections and 1/20 false accepts**. The split is by filename, not verified disjoint by speaker. These are not near-homophones or accent-labeled clips, and this is not a result for `Hey Nova`. The tuned setting still failed the pilot miss-rate bar.

## Labeled replay

```sh
uv run mintwakeword evaluate hey_nova.wake --positive nova.wav --negative speech.wav
```

Repeat either flag to add clips. At least one nonempty WAV is required for each label, and each input must be a distinct file across both labels. Each clip starts with a fresh detector. A positive clip is missed if it produces no wake; a negative clip is falsely accepted if it produces at least one. The report also counts every wake on negative clips and sums their duration as `negative_hours`. These are clip-based results, not an always-on false-wakes/hour measurement.

`evaluate` uses the package's stored threshold by default. Pass `--threshold` to try a different threshold on both sets of clips without changing the package.

## Annotated benchmark

For phrase-level results, create a JSON manifest with relative paths to mono 16 kHz PCM16 WAVs. Use pseudonymous speaker IDs and only include accent labels participants agreed to share. `ends_s` lists the annotated ends of **all** target phrases in a positive recording; omit it for negatives.

```json
[
  {"wav":"dev.wav","split":"dev","kind":"positive","speaker":"p01","ends_s":[1.42]},
  {"wav":"command.wav","split":"test","kind":"positive","speaker":"p02","accent":"Irish English","ends_s":[1.63,4.91]},
  {"wav":"hey-noah.wav","split":"test","kind":"near_miss","speaker":"p02","accent":"Irish English"},
  {"wav":"conversation.wav","split":"test","kind":"background"}
]
```

```sh
uv run --locked python -m mintwakeword.benchmark hey_nova.wake benchmark.json --split test
```

The command validates both splits, rejects speaker ID overlap and exact PCM duplicates, and replays only the selected split. It reports misses, unmatched wakes in positive recordings, near-miss clip false accepts, and background wakes/hour separately, overall and by supplied accent. It matches each event to at most one phrase end, up to 200 ms early or 1 s late. The p95 is signed audio-timeline delay for matched events only, not microphone or wall-clock latency. Background is streamed continuously within each WAV, with detector state reset between recordings. The one-sided 95% upper bound assumes Poisson counts (exact at zero, conservative otherwise). The tool cannot verify that speaker labels are accurate or detect overlap between excerpts from the same source; keep source sessions disjoint yourself.

## Frozen-model replay experiment

The experimental probe in `experiments/frozen_replay.py` uses one shared, frozen English keyword spotter, with no per-phrase training or speech synthesis. The phrase text is tokenized with the model's SentencePiece vocabulary. This is a development tool, **not** a `.wake` format, a runtime replacement, or support for explicit pronunciations.

Use the [upstream GigaSpeech 3.3M keyword model archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2) (SHA-256 `f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a`). No weights or recordings are bundled here. The probe loads the three INT8 components, vocabulary, and tokenizer from the extracted directory.

```sh
uv run --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
  python -m experiments.frozen_replay ./sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01 \
  --phrase 'Hey Plum' --phrase 'Hey Free' hey_plum.wav hey_free.wav
```

Each WAV gets a fresh stream. The probe uses 100 ms chunks, one CPU thread, beam width 4, threshold 0.25, and 500 ms of trailing silence. It marks events emitted after the end of the recording. Its `emitted_s` value is the audio received by the decoder, not a measured physical-microphone latency.

At that fixed setting, both clearer synthetic demo WAVs triggered only their intended keywords. Concatenating Plum → Free → Plum produced all three events in order with no EOF padding needed for any event. On three additional macOS synthetic voices with Plum, Free, and Nova enrolled together, all nine intended utterances triggered their own keywords, but all nine needed trailing silence. Of 15 non-homophone distractors (`Hey Plan`, `Hey Tree`, `Hey Flee`, `Hey Noah`, `Hey Nora`, once per voice), one `Hey Tree` clip triggered `Hey Free`. All three `Hey Plumb` clips triggered `Hey Plum`; the homophones cannot be distinguished reliably from audio alone and are counted separately.

On the same 20 human `View Glass` and 20 human `Smart Mirror` clips described above, with only `View Glass` enrolled, the frozen model detected **18/20** targets and falsely accepted **0/20** negatives. The tuned template baseline detected **12/20** with **1/20** false accepts. This is promising, but the clips are neither speaker-verified nor accent-labeled, and `Smart Mirror` is not a close sound-alike. It does not establish `Hey Plum`, `Hey Free`, or `Hey Nova` recall for human speakers, nor always-on false-wake rates.

**Competing-phrase control:** Adding `Hey Plan`, `Hey Tree`, `Hey Flee`, `Hey Noah`, and `Hey Nora` to the same search and treating their events as non-wakes did not fix the known `Hey Tree` → `Hey Free` error. On the same synthetic set, all 9 targets still fired and 1 of 15 non-homophone negatives still fired as a target.

**Transcript gate (rejected):** A second pass with `faster-whisper` 1.2.1 and frozen `base.en` (CPU INT8, greedy decoding, no prompt, up to two seconds of real audio preceding each candidate's emission) rejected the `Hey Tree` false wake. Requiring the exact phrase as contiguous transcript words also dropped 3 of 9 synthetic targets and 1 of 18 human `View Glass` candidates, reducing overall human target recall from 18/20 to 17/20 with false accepts unchanged at 0/20. Median verifier inference was about 395 ms per candidate on the test Mac, excluding time spent waiting for the first-stage candidate. This was a development replay, not real-time latency validation. Do not ship a hard transcript gate on this evidence; test score-based acoustic separation on independent human near-misses instead.

The experimental CTC scorer (`experiments/ctc_score.py`) sums over all frame alignments for each candidate pronunciation and computes the log-probability gap over the best listed alternative. It operates on a cropped audio window and needs frame probabilities from a separate frozen CTC model; it cannot consume the current Sherpa transducer's output. Its arithmetic is tested against exhaustive alignment enumeration.

`experiments/phoneme_replay.py` connects the scorer to a pinned frozen Wav2Vec2 phoneme model. Run it on short, individually bounded mono PCM16 clips:

```sh
uv run --locked --with torch==2.8.0 --with transformers==4.57.6 \
  python -m experiments.phoneme_replay --occurrence \
  --phones 'free=h eɪ f ɹ iː' --phones 'tree=h eɪ t ɹ iː' \
  --phones 'flee=h eɪ f l iː' hey_free.wav hey_tree.wav hey_flee.wav
```

The first run downloads the shared research model. This probe reports raw alignment scores, not wake events: selecting the top listed phrase does not reject unrelated speech. Its compute time excludes model loading and is not streaming latency.

In a three-way test on the same Daniel, Karen, and Samantha synthetic voices, the intended pronunciation ranked first on all nine `Hey Free`, `Hey Tree`, and `Hey Flee` clips. This includes the Daniel `Hey Tree` clip that the Sherpa probe misidentified as `Hey Free`. Repeating with `HF_HUB_OFFLINE=1` yielded the same scores. The unrelated `Hey Plan` and `Hey Nova` controls also got a top-ranked candidate, illustrating why ranking alone cannot decide when to wake.

**Phrase present vs. absent:** `--occurrence` compares the probability mass of collapsed phone paths containing the entire phrase with that of paths that never contain it. This permits surrounding speech, requires no fixed list of negative phrases, and does not force a winner. The model's log odds are not calibrated confidence. On the 27 synthetic clips, the three `Hey Free` occurrences scored from −9.03 to −6.05; no other clip scored higher than −11.44. On a separate synthetic Daniel command, `Hey Free turn on the light` scored −2.06 versus −9.87 for `Hey Tree turn on the light`; the smaller gap between that negative and the weakest isolated positive shows why isolated-clip separation is not enough.

**Human clip replay:** With only `View Glass` enrolled (`v j uː ɡ l æ s`), we set the log-odds cutoff to the midpoint between the lowest positive and highest negative on the 12+12 development clips (−30.391), then froze it. On files 13–32 per class, the scorer accepted **20/20 `View Glass`** and **0/20 `Smart Mirror`** clips. Median model inference plus scoring was about 313 ms per clip on the test Mac, excluding model loading and input duration. This is phrase-specific calibration on a filename split, not evidence of a universal threshold, an always-on false-wake rate, or performance on human sound-alikes. The shared research model is not a deployment recommendation.

## Human pilot: normal wake phrases and close negatives

`View Glass` versus `Smart Mirror` is a sanity check, not a release benchmark. Use these name-style wake phrases for the pilot:

| Wake phrase | Required near-miss prompts |
| --- | --- |
| Hey Nova | Hey Noah, Hey Nora, Hey Nola |
| Hey Luna | Hey Luma, Hey Luca, Hey Lulu |
| Hey Max | Hey Mac, Hey Matt, Hey Maps |
| Hey Neo | Hey Leo, Hey Neil, Hey Nia |
| Hey Mycroft | Hey Minecraft, Hey Microsoft |
| Hey Copernicus | Hey Copernican, Hey Copenhagen |

For each phrase, record the wake phrase alone and immediately followed by **“turn on the lights”** with no deliberate pause. Also record the first near miss with that same command. For example, record both “Hey Nova turn on the lights” and “Hey Noah turn on the lights.” Mark the end of “Nova,” not the end of the command, in the positive clip’s `ends_s`.

Use one manifest per target, with the prompt in `spoken` for every positive and near-miss row. Keep the speakers and recording sessions disjoint across development and test; use the same prompt set on both splits. The pilot validator checks prompt coverage and reports per-prompt counts so one recurring confusion can't hide in an aggregate. It validates manifest declarations, not the actual words, speaker identity, or whether a recording is human. Audit those separately. One recording per prompt is enough to run the tool, not enough to judge reliability.

```sh
uv run --locked python -m mintwakeword.benchmark hey_nova.wake nova-pilot.json --split test --pilot
```

The shared model can now run the same annotated manifest directly, without generating a template:

```sh
uv run --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
  python -m experiments.frozen_replay /path/to/model --phrase 'Hey Neo' \
  --manifest neo-pilot.json --split test --pilot
```

This uses the same speaker-disjoint manifest checks, near-miss counts, and background-audio exposure estimates as the `.wake` benchmark. The reported latency is decoder emission time relative to an annotation, not wall-clock or microphone latency.

For the four-phrase follow-up to [issue #8](https://github.com/suhaasbadada/mintwakeword/issues/8), use the [offline pilot preflight](human-pilot-readiness.md) to check source and rights references, reviewed speech roles, and speaker/session disjointness across all manifests before a frozen Sherpa replay.

### Synthetic smoke test on the pilot prompts

We replayed the six required prompts per target using macOS voices Daniel, Karen, and Samantha at 155 words/minute, converted to mono 16 kHz PCM16. The frozen Sherpa probe used its unchanged settings above, with only one target enrolled per run:

| Wake phrase | Isolated targets detected | Targets in commands detected | Near-miss clips falsely accepted |
| --- | ---: | ---: | ---: |
| Hey Nova | 3/3 | 3/3 | 0/12 |
| Hey Luna | 2/3 | 2/3 | 1/12 (`Hey Luma`) |
| Hey Max | 3/3 | 3/3 | 1/12 (`Hey Mac`) |

This makes the test more relevant, not more representative of human performance. It exercises the Sherpa research probe, not the default `.wake` detector or the experimental CTC scorer. The human pilot has not run yet.

## Offline contrastive verifier probe

[DS-KWS](https://arxiv.org/abs/2510.10740) separates streaming candidate search from a learned phoneme verifier. [CTC-based Word Spotter](https://arxiv.org/abs/2406.07096) compares a biased match against competing speech instead of accepting it on its own score. Neither paper validates our implementation. As a separate development probe, `experiments/whisper_prefix.py` uses a pinned offline Whisper base model and scores proposed transcript prefixes directly. It reports the target log probability and its margin over explicit rivals, rather than requiring a matching decoded transcript. It assumes the phrase starts the bounded clip; it is not an arbitrary-position detector. Longer tokenizations can incur a penalty. A positive margin alone is not sufficient to wake.

With the pinned Hugging Face snapshot already cached:

```sh
uv run --locked --with torch==2.8.0 --with transformers==4.57.6 \
  python -m experiments.whisper_prefix --target 'Hey Neo' \
  --rival 'Hey Leo' --rival 'Hey Neil' --rival 'Hey Nia' *.wav
```

Development smoke test: synthesize each target and listed rival alone and followed by “turn on the lights” (no inserted pause), using macOS Samantha, Karen, and Daniel at 155 words/minute. Use “Please open the window” with and without the suffix as an unrelated control. Convert to mono PCM16 at 16 kHz. These clips are not human accuracy data.

| Target | Explicit rivals | Targets with margin > 0 | Other clips with margin > 0 |
| --- | --- | ---: | ---: |
| Hey Neo | Leo, Neil, Nia | 6/6 | 0/24 |
| Hey Mycroft | Minecraft, Microsoft | 1/6 | 0/18 |
| Hey Copernicus | Copenhagen, Copernican | 6/6 | 2/18 |
| Hey Nova | Noah, Nora | 6/6 | 0/18 |

Median scoring time was 167–184 ms across the four groups on the development Mac (excludes startup, audio capture, and candidate search). Mycroft had separated target prefix scores on these clips even though most lost to a listed rival; Copernicus had two negative clips outrank the rivals. Do not ship a margin-only gate or tune separate cutoffs on this sample. The browser still uses its existing wake models and thresholds.

## Variant and rival decoder replay

See also the [paired human Athena pronunciation replay](athena-pronunciation.md), including the `--greedy` phone-path diagnostic.
The [Athena Whisper replay](athena-asr.md) compares two offline full-clip recognizers against the same human clips and reports which keyword-spotter misses they recover.

`experiments/contrastive_replay.py` compares three scores on the **same** frozen phoneme logits: a single target pronunciation, the probability of matching **any** compiled variant versus none, and that same variant score penalized when a listed rival has stronger evidence. The variant graph accumulates each CTC path once, even if it matches multiple variants. A rival can reduce a score but cannot raise it. This is a bounded-clip research decoder, not a new `.wake` format or a streaming implementation.

```sh
uv run --locked --with torch==2.8.0 --with transformers==4.57.6 \
  python -m experiments.contrastive_replay \
  --target 'hh ey k ow p er n iy k ax s' \
  --target 'hh ey k ax p er n ih k ax s' \
  --target 'hh ey k ax p er n iy k ax s' \
  --rival 'hh ey k ow p ax n hh ey g ax n' \
  --rival 'hh ey k ax p er n ih k ax n' *.wav
```

Replayed synthetic voices using the prompts and generation settings from the preceding section. The cut point stayed at the local phoneme preview's `-8`; selected pronunciation variants and rivals are development choices, not a blind evaluation. Each cell gives target hits / six and false accepts / negative clips.

| Target | Single pronunciation | Variant union | Variant union + rival penalty |
| --- | --- | --- | --- |
| Hey Neo | 3/6, 3/24 | 3/6, 3/24 | 3/6, 0/24 |
| Hey Mycroft | 6/6, 0/18 | 6/6, 0/18 | 6/6, 0/18 |
| Hey Copernicus | 0/6, 0/18 | 3/6, 0/18 | 3/6, 0/18 |

Mycroft variants differ on `ao`/`aa`; Neo uses `hh ey n iy ow` alone. Neo rivals were `hh ey l iy ow`, `hh ey n iy l`, and `hh ey n iy ax`. Mycroft rivals were `hh ey m ay n k r ae f t` and `hh ey m ay k r ax s ao f t`. A retrospective threshold sweep still cannot perfectly separate Neo or Copernicus from controls: even a cutoff just above the strongest negative would recover only 3/6 and 5/6, respectively. This favors testing a better shared acoustic front end on those misses rather than lowering the cutoff globally. No live thresholds were changed.

The decoder now also accepts contiguous frame chunks (`--chunk-frames 8` in the replay tool). It retains its state across chunk boundaries and aggregates acoustic tokens unused by its pronunciation graph into a single filler column. This is exact for the occurrence statistic and is checked against exhaustive path enumeration. The acoustic front end still computes logits from a whole short clip, and occurrence state must be reset between bounded windows; this is not yet always-on mic inference.

## Held-out score fusion replay

Inspired by [U2-KWS](https://arxiv.org/abs/2312.09760) and [BOSARIS](https://arxiv.org/abs/1304.2865), `experiments/fusion_replay.py` measures whether the existing offline models make complementary mistakes. It compares the rival-penalized CTC score, Whisper's forced-prefix log probability, and an equal-weight average of their standardized scores. Each branch is divided by target token count first. For each test phrase/voice pair, both that phrase **and** that voice are excluded from calibration. Fusion is standardized on calibration negatives only; all three thresholds reject every calibration negative, including ties. That rule does not fix the false-accept rate on unseen audio. The hand-authored pronunciations and prompts were selected in earlier experiments, so the holdout applies to score calibration, not to every development decision.

Run with the pinned phoneme and Whisper snapshots already cached:

```sh
uv run --locked --with torch==2.8.0 --with transformers==4.57.6 \
  python -m experiments.fusion_replay manifest.json --scores-out scores.json
```

The manifest has a `phrases` object keyed by exact target text, each value containing a `phones` list of Flite transcriptions (canonical first) and a `rivals` object mapping rival text to a Flite transcription. `clips` is a list of rows with `phrase`, `speaker`, `positive` (Boolean), and `wav` (path relative to the manifest). Clips are bounded mono 16 kHz PCM16 and positives should begin with the target phrase. Use consistent speaker IDs across phrases.

On the same four synthetic prompt groups and three synthetic voices described above, results were **17/24 hits, 3/78 false accepts** for CTC alone, **6/24, 6/78** for Whisper alone, and **16/24, 2/78** for fusion. The 78 negatives are phrase/clip trials, not necessarily distinct waveforms. Fusion reduced Mycroft false accepts from 3 to 1 with no extra misses, but introduced one Copernicus false accept and lost one Neo hit. It did **not** improve overall recall and was not shipped. This does not validate any model on human speech or continuous background audio.

## Alternative acoustic encoder and rate robustness

Regenerate the four-phrase synthetic corpus with `python -m experiments.synthetic_pilot /path/to/new-directory` on macOS with the specified `say` voices and FFmpeg installed. Use the resulting `manifest.json` with `fusion_replay`.

* `--secondary english-phones` compares the existing front end with [MultiBridge wav2vec-LnNor-IPA-ft](https://huggingface.co/MultiBridge/wav2vec-LnNor-IPA-ft), pinned in `experiments/english_phoneme.py`. Cache `config.json`, `preprocessor_config.json`, `vocab.json`, and `model.safetensors` from that revision first. Both branches use the same rival-penalized occurrence decoder; the English checkpoint uses its own phoneme IDs and explicit word separators are treated as non-phone frames. Its published phone recognition evaluation is not proof of wake-word accuracy.
* `--secondary rate-bank` takes the strongest score from the original and two fixed resampled versions (0.9× and 1.1×), using one acoustic model. Those perturbations change pitch and duration together; they do not test microphone capture or generalize to arbitrary voice differences.

With the same held-out calibration procedure as above, the existing phoneme encoder yielded **17/24 hits, 3/78 false accepts**. The English encoder produced **8/24, 10/78**; combining it with the existing encoder produced **14/24, 8/78**. Rate-bank and rate-bank fusion decisions matched the original counts for all four phrases, with no measured gain. These are synthetic-only results. Neither branch was shipped, and no live thresholds changed.

### Shared-model search width

`frozen_replay` also accepts `--beam` and `--boost`. Defaults remain 4 and 1.0. On the 102-trial synthetic corpus, widening the beam to 12 while keeping the boost and threshold fixed increased hits from **13/24 to 19/24** and false accepts from **2/78 to 3/78**. Copernicus improved from 2/6 to 6/6 with no false accepts in its 18 negative trials. Increasing boost further did not improve overall results.

On a separate isolated-phrase check with synthetic Moira, Rishi, and Tessa voices, widening the beam improved Copernicus from 1/3 to 2/3 with no false accepts for that phrase. Pooled across the four phrases, hits went from 5/12 to 7/12 and false accepts from 1/27 to 3/27. This is evidence that the search sometimes discards viable paths, but a wider beam is not a safe global replacement. Neither check measures human accuracy, false wakes per hour, or browser runtime cost.

### Verify only the extra candidates

`experiments/cascade_replay.py` keeps every default-search decision and checks only additional wide-search hits with the existing phoneme decoder. For each test phrase and voice, calibration excludes negatives scored against that target phrase and negatives from that voice. The cutoff is the highest length-normalized, rival-penalized phoneme score in that calibration set, with ties rejected.

```sh
uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
  --with torch==2.8.0 --with transformers==4.57.6 \
  python -m experiments.cascade_replay /path/to/model /path/to/synthetic/manifest.json
```

On the 102-trial synthetic corpus, the cascade detected **18/24 targets vs. 13/24** for default search, with **2/78 false accepts** for both. Copernicus went from 2/6 to 5/6; Mycroft went from 0/6 to 2/6. Verification rejected the additional wide-search false accept but also rejected one Copernicus hit. It cannot remove false accepts from default search by design. The verifier sees the whole bounded clip, not a candidate-local window, and the width and cascade design were developed using these prompts. This establishes a candidate for independent evaluation, not a release operating point.

In a second check, generate isolated utterances with `synthetic_pilot --isolated --voice Moira --voice Rishi --voice Tessa` and pass the original corpus via `cascade_replay --calibration`. The test kept those three voices out of calibration. The cascade improved hits from **6/12 to 7/12**, but false accepts rose from **1/39 to 2/39**. Copernicus gained one hit with no additional false accepts; Mycroft introduced a false accept without a gain in hits. The narrower improvement did not transfer at the same false-accept count, so do not ship the cascade on this evidence.

### Verification using only audio available at candidate time

`cascade_replay --window candidate` uses the first wide-search event's token timestamps, with 200 ms of left context and 250 ms of right context. The verifier never sees samples beyond the decoder's emission or artificial EOF padding. If timestamps are unavailable, invalid, or leave a window shorter than 200 ms, it uses the real audio prefix available at emission. Calibration negatives without a candidate retain their whole-clip score. This compares two replay policies; it does not isolate the effect of cropping from recalibration.

Repeat the cascade commands above with `--window candidate`, both on the 102-trial development corpus and on the separate three-voice corpus with `--calibration`. Against whole-clip verification, the candidate window went from **18/24 to 17/24 hits**, both with **2/78 false accepts**; the additional miss was Copernicus. On separate voices both verification policies yielded **7/12 hits and 2/39 false accepts**. Cropping did not improve this detector on either synthetic replay, but timestamped verification removes the whole-clip verifier's access to future speech on actual candidates. Keep it as a research path; neither policy is deployed or validated on continuous human audio.

### Phoneme scoring without a search candidate

`cascade_replay --independent-phones` compares the whole-clip cascade against phoneme scoring alone and an independent rescue rule (default search **or** a phoneme score above the same calibration cutoff). It uses the same manifests and commands as the cascade; add `--independent-phones` instead of `--window candidate`. Unlike the cascade, independent rescue requires scoring clips even when neither search fires. It is not an always-on implementation.

| Synthetic corpus | Whole-clip cascade | Independent phonemes | Default search or independent phonemes |
| --- | --- | --- | --- |
| Development | 18/24 hits, 2/78 false accepts | 17/24, 3/78 | 22/24, 5/78 |
| Separate voices | 7/12 hits, 2/39 false accepts | 7/12, 3/39 | 9/12, 4/39 |

The extra hits and false accepts relative to the cascade were all Mycroft. A stronger candidate search does not recover every viable phrase, but unconditional rescue increases false accepts on both sets. Do not ship this rule on this evidence.

## Public LibriSpeech background smoke test

The [LibriSpeech](https://www.openslr.org/12/) read-speech sample below provides real human audio without asking users to record or enroll. This pinned sample contains 73 utterances from **one speaker across three chapters**. The importer checks transcripts for all four target phrases, including across utterance joins, and concatenates utterances in ID order within each chapter without added gaps. This only screens the supplied text; it is not a manual audio audit. Each resulting chapter gets a fresh detector stream. Audio and transcripts are not committed.

```sh
# Use a scratch directory outside the repository; the output subdirectory must not exist.
scratch=$(mktemp -d)
curl -fL 'https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet' \
  -o "$scratch/clean.parquet"
uv run --locked --with pyarrow==21.0.0 python -m experiments.librispeech_smoke \
  "$scratch/clean.parquet" "$scratch/wavs"
for phrase in Neo Mycroft Copernicus Nova; do
  for beam in 4 12; do
    uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
      python -m experiments.frozen_replay /path/to/model --phrase "Hey $phrase" \
      --manifest "$scratch/wavs/manifest.json" --split test --beam "$beam"
  done
done
```

At threshold 0.25, boost 1.0, and both beam widths, all four targets produced **zero observed wakes** on the same **481.035 seconds**. The one-sided 95% upper bound is **22.42 wakes/hour per configuration**. The eight runs reuse the same audio, so do not pool their exposure. This is only a check on clean read speech; it measures neither target recall nor false wakes in realistic continuous background. No detector setting was changed.

### Eight-reader LibriSpeech replay

The [OpenSLR LibriSpeech dev-clean archive](https://www.openslr.org/12/) (CC BY 4.0) contains 40 readers. For a bounded follow-up, select the lowest-numbered chapter for each of the eight lowest-numbered speaker IDs. Run the same frozen replay commands above against the generated manifest. To reproduce:

```sh
scratch=$(mktemp -d)
curl -fL https://www.openslr.org/resources/12/dev-clean.tar.gz -o "$scratch/dev-clean.tar.gz"
printf '%s  %s\n' 76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3 \
  "$scratch/dev-clean.tar.gz" | shasum -a 256 -c && tar -xzf "$scratch/dev-clean.tar.gz" -C "$scratch"
uv run --locked --with soundfile==0.13.1 python -m experiments.librispeech_background \
  "$scratch/LibriSpeech/dev-clean" "$scratch/wavs" --first-speakers 8
```

All four phrases yielded **zero observed wakes** at beam widths 4 and 12, each over the same **1,911.990 seconds** (31.87 minutes, 8 chapter streams). The per-configuration one-sided 95% upper bound is **5.64 wakes/hour**. The first attempt to replay the entire split timed out; it is not included. The subset overlaps the earlier one-reader sample, so do not pool those exposures or multiply exposure by the number of configurations. These are stitched read-speech utterances, not representative always-on background, and contain no target positives. No live settings changed.

### Full dev-clean replay for Hey Copernicus

Copernicus was the clearest case where a wider beam improved synthetic recall. This follow-up compares false wakes on the full dev-clean split at beam widths 4 and 12, leaving the threshold (0.25), boost (1.0), and trailing blanks unchanged. The 97 chapter streams cover 40 readers and 5.388 hours of clean read speech. The earlier eight-reader sample is a subset of this audio and must not be added to its exposure.

Use the checksum-verified archive and preparation command above, omitting `--first-speakers 8` and writing to a new output directory. Then run each beam separately rather than fanning out all phrase/beam combinations at once:

```sh
for beam in 4 12; do
  uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay /path/to/model --phrase 'Hey Copernicus' \
    --manifest "$scratch/wavs/manifest.json" --split test --beam "$beam"
done
```

Both beam widths produced **zero observed false wakes** on the same 5.388 hours. The one-sided 95% upper bound was **0.556 false wakes/hour per configuration**, still above the 0.5/hour pilot criterion. The run also falls short of the 20-hour exposure minimum. Do not combine the two exposures: they reuse the same audio. This clean read-speech replay contained no intended wakes or labeled sound-alikes, so it does not establish recall, equivalence between beam widths, or performance on realistic background audio. No live settings changed.

### Full dev-clean threshold comparison for Athena

The [initial Athena replay](experiment-log.md#lower-acceptance-threshold-on-public-athena-wakes) found that lowering the acceptance threshold from 0.25 to 0.15 recovered 32 intended wakes at beam 12. To check the false-wake tradeoff, replay both thresholds on the same checksum-verified full dev-clean manifest from the Copernicus experiment above, rather than the earlier eight-reader subset. The pinned GigaSpeech model, boost (1.0), one trailing blank, 100 ms audio chunks, and 500 ms end padding are unchanged.

```sh
for threshold in 0.25 0.15; do
  uv run --locked --with sherpa-onnx==1.13.0 --with sentencepiece==0.2.3 \
    python -m experiments.frozen_replay "$model" --phrase Athena --beam 12 \
    --threshold "$threshold" --manifest "$scratch/wavs/manifest.json" --split test
done
```

Each threshold produced **one false wake** in **5.388 hours** of clean read speech across 40 readers: **0.186 observed wakes/hour**, with a one-sided 95% upper bound of **1.066/hour**. These are equal aggregate counts, not proof that the detections were the same event or that the thresholds are equivalent. The exposure is shared, overlaps the earlier subset, and must not be pooled. This run contained no intended Athena wakes or labeled near-misses. The result does not meet the 20-hour exposure or 0.5/hour upper-bound release criteria; keep the lower threshold experimental.

### Compare wake events, not just totals

Add `--details` to either annotated replay command to include individual recordings, their labeled phrase ends, wake emission offsets and matched delays. Align reports using `split_row`, the one-based row number within the selected split; use the exact same manifest and split in both runs. Equal aggregate counts can hide a regression if the new detector wakes on a different recording or misses a target the baseline caught. The detailed entries omit filenames, speaker IDs and transcripts; keep results from private recordings local.

## Next accuracy gate

1. Start with `Hey Neo`, `Hey Mycroft`, `Hey Copernicus`, and `Hey Nova` as a control. Use consented recordings and the near-miss prompts in the pilot table above. Include multiple English accent groups, different devices and distances, and the phrase immediately followed by a command. Use self-described accents where participants choose to provide them; do not infer accent from nationality. Split development and test by speaker and session. These files are evaluation inputs, not prerequisites for compiling a phrase.
2. Establish the fixed shared-model baseline on those recordings before testing changes. Choose candidate settings on development only, then freeze them for independent evaluation. Compare misses and close-negative errors at comparable background false-wake rates.
3. Stream at least 20 hours of unique target-absent recordings through the same detector; record false wakes/hour and uncertainty. Include conversations, media, and silence; report scripted near misses separately. With zero false wakes over H hours, the one-sided 95% Poisson bound is approximately 3/H. For source material see [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) and [CHiME-6](https://openslr.org/150); respect their terms.
4. Proposed pilot gate: ≤15% misses and a 95% upper bound ≤0.5 false wakes/hour at one locked operating point, p95 phrase-end latency ≤500 ms on target hardware. Report counts and uncertainty separately for each claimed accent group; do not hide a failing group in a pooled average or claim support for unsampled accents. If no setting meets both accuracy criteria, compare a small deterministic bank of pronunciation variants with a fixed acoustic-model keyphrase detector on the same split. Recalibrate any template bank as a unit: trying more variants also increases chances for false wakes. Do not train a model per phrase or present synthetic self-matches as human accuracy.

Add `--gate` to either annotated replay command with `--split test --pilot`. It prints a JSON checklist and exits 1 if any numeric check fails. Per target, the replay needs at least 30 positive annotations and 20 hours of background audio, with ≤15% misses, a 95% upper bound of ≤0.5 false wakes/hour, and p95 replay emission delay ≤500 ms. Thirty positives is a smoke-test guard, not a statistical sample-size recommendation. The gate cannot verify consent, human speech, representative coverage, partially duplicated background audio, or target hardware latency. Review near-miss and accent-group results separately and measure latency on the actual device before shipping.

### Prepare the human pilot

From the repository root, create a **new private directory outside the repo** and assign pseudonymous speaker IDs before recording. Use each person in only one split. Repeat the flags for additional speakers:

```sh
uv run --locked python -m experiments.human_pilot_plan ~/mintwakeword-private-pilot \
  --dev-speaker dev-a \
  --test-speaker test-a --test-speaker test-b --test-speaker test-c \
  --test-speaker test-d --test-speaker test-e --takes 3
```

This schedules 30 positive test clips per target; it is an example minimum, not a representative speaker sample. Use each participant's prompt sheet to record separate clips. Obtain consent before recording, add the actual phrase-end timestamp to each positive row's `ends_s` array, and append independently sourced `background` rows with the appropriate split. Keep the audio, speaker mapping, and manifests private. No model runs while collecting these clips, and the planner does not create wake packages, train a detector, or enroll users. Its manifest templates deliberately fail validation until recordings and annotations are present.
