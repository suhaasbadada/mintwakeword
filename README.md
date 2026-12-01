# MintWakeWord

**Pick a phrase. Mint a wake word. Skip the training run.**

MintWakeWord turns a phrase and its pronunciation into a tiny `.wake` file. Load it in Python or Rust to detect the phrase offline. No cloud API, training dataset, or model training for each new phrase.

[Try the preview](#try-the-preview) · [Read the format spec](https://github.com/suhaasbadada/mintwakeword/blob/feat/offline-detector/docs/format.md) · [See the benchmark](https://github.com/suhaasbadada/mintwakeword/blob/feat/offline-detector/docs/evaluation.md) · [Give feedback](https://github.com/suhaasbadada/mintwakeword/issues/new)

```text
"Hey Nova" + hh ey n ow v ax  →  hey_nova.wake  →  offline wake events
```

- **770 bytes** for `hey_nova.wake` in the reference build.
- **Reproducible generation:** same pronunciation and pinned toolchain, same package bytes.
- **One file, two runtimes:** the native Rust detector needs neither Python nor the speech synthesizer.

## Try the preview

The implementation is in [PR #1](https://github.com/suhaasbadada/mintwakeword/pull/1). Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Flite 2.2 (`brew install flite` on macOS; `sudo apt install flite` on Ubuntu 24.04). Use Python 3.11–3.13.

```sh
 git clone --branch feat/offline-detector https://github.com/suhaasbadada/mintwakeword.git
 cd mintwakeword
 uv sync --locked
 uv run mintwakeword generate 'Hey Nova' --phones 'hh ey n ow v ax' \
   -o hey_nova.wake --reference-wav reference.wav
 uv run mintwakeword detect hey_nova.wake reference.wav
```

This self-contained demo replays synthesized audio to verify the generator-to-detector path. To try a real voice, pass your own mono, 16 kHz, 16-bit PCM WAV instead. The [preview guide](https://github.com/suhaasbadada/mintwakeword/tree/feat/offline-detector#try-it) also shows Rust replay and live microphone mode.

## What works today

The preview compiles English phonemes into quantized acoustic templates, matches them with dynamic time warping, and reports timestamped wake events and scores. `.wake` is MintWakeWord’s documented format, not a drop-in model for other engines.

**Experimental, not ready for always-on use.** The tuned prototype spotted 12 of 20 human “View Glass” clips and triggered on 1 of 20 non-target clips. That missed our pilot target, and cross-accent accuracy is not yet verified. The next milestone is to compare a shared offline speech model on held-out speakers, similar-sounding phrases, and continuous background audio while keeping phrase creation deterministic and training-free.

If you try it, [tell us what you found](https://github.com/suhaasbadada/mintwakeword/issues/new): your phrase, device, and whether it missed or woke by mistake. Please don’t post private recordings. Star the repo if you’d like to follow the project.
