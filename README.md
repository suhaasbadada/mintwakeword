# MintWakeWord

**Pick a phrase. Mint a wake word. Skip the training run.**

Generate a tiny `.wake` file from a phrase and explicit pronunciation, then detect it offline without training a model for each phrase. MintWakeWord matches compact MFCC templates with dynamic time warping. A `.wake` is MintWakeWord data, not a TFLite, ONNX, or Porcupine model.

**Status: experimental.** Synthesized replay works, but the held-out human-speech pilot did not meet its miss-rate target, and accuracy across accents is unverified. Do not rely on it for always-on detection yet. See [the evaluation notes](docs/evaluation.md).

## Try it

[Open the browser listener](https://suhaasbadada.github.io/mintwakeword/) to test a phrase once or count repeated detections in a visible tab. Wait for **Ready offline** before disconnecting. The [browser app](web/README.md) uses a shared English speech model, separate from the `.wake` workflow below.

Run these commands from the repository root. Use [`uv`](https://docs.astral.sh/uv/getting-started/installation/) with Python 3.11–3.13 and install Flite 2.2 on `PATH` with `kal16` available (`brew install flite` on macOS, or `sudo apt install flite` on Ubuntu 24.04). For the Rust replay command, use a current stable Rust toolchain. The Rust runtime needs neither Python nor Flite; Flite is only used to generate packages.

```sh
uv sync --locked
uv run mintwakeword generate 'Hey Nova' --phones 'hh ey n ow v ax' \
  -o hey_nova.wake --reference-wav reference.wav
uv run mintwakeword detect hey_nova.wake reference.wav
cargo run --locked --release --manifest-path rust/Cargo.toml -- hey_nova.wake reference.wav
```

Run `generate` twice with the same inputs and toolchain and compare its printed SHA-256. Only the phones are synthesized; the phrase is a label. Use lowercase Flite US English phone names, not raw IPA or stress-marked ARPAbet. See the [evaluation notes](docs/evaluation.md) for the example's size and the tuned pilot setup.

If you request `--reference-wav`, use two distinct regular files for the outputs. Paired generation prepares both outputs in memory and updates existing files in place using their existing write permissions. It does not create files through dangling symlinks. If opening one destination fails after the other was created, an empty file can remain. An interruption or write failure can still leave an unmatched pair.

To try your own recording, convert it to classic mono, 16 kHz PCM16 WAV (not WAV extensible), then pass it to `detect`:

```sh
ffmpeg -i recorded.m4a -ac 1 -ar 16000 -c:a pcm_s16le recorded.wav
uv run mintwakeword detect hey_nova.wake recorded.wav
```

Both replay commands report the recording duration, timestamped wake events, and the best distance (`null` if no candidate was eligible). The best distance can be reported even if there were no wakes.

For live audio, use a system-default microphone with 16 kHz input and grant microphone permission. PortAudio must be available (`libportaudio2` on Debian/Ubuntu).

```sh
uv sync --locked --extra mic
uv run --no-sync mintwakeword listen hey_nova.wake
```

Listen mode emits a JSON line per wake and stops on overflow instead of silently dropping audio. Detection distance is **lower-is-better**, not a probability. Python `detect` and `listen` and Rust replay use the package's stored threshold. Use `generate --threshold` to store a different threshold, or see [labeled replay](docs/evaluation.md#labeled-replay) to try one without regenerating. Higher thresholds increase sensitivity and can increase false wakes. `generate` stores `2.0` by default, a smoke-test setting rather than a recommended operating point for human speech.

## Build and integrate

- Python: `uv run --locked python -W error -m unittest discover -s tests -v`.
- Rust: `cargo test --locked --manifest-path rust/Cargo.toml`.
- Both runtimes accept the same versioned [.wake artifact](docs/format.md). Application code supplies PCM and receives events; synthesis is not part of runtime. Native mobile, browser, and microcontroller bindings are not shipped or verified.

If you try it, [tell us what you found](https://github.com/suhaasbadada/mintwakeword/issues/new): your phrase, device, and whether it missed or woke by mistake. Please don’t post private recordings. Star the repo if you’d like to follow the project.
