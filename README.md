# MintWakeWord

**Pick a phrase. Mint a wake word. Skip the training run.**

Generate a tiny `.wake` file from a phrase and explicit pronunciation, then detect it offline without training a model for each phrase. A `.wake` is MintWakeWord data, not a TFLite, ONNX, or Porcupine model.

**Status: experimental.** The end-to-end pipeline works on synthesized replay. The default detector did not pass our initial human-speech test; do not rely on it for always-on detection yet. See [the evaluation notes](docs/evaluation.md).

## Try it

Use Python 3.11–3.13 and install Flite 2.2 with `kal16` available (`brew install flite` on macOS, or `sudo apt install flite` on Ubuntu 24.04). Flite is only needed when generating a package.

```sh
uv sync --locked
uv run mintwakeword generate 'Hey Nova' --phones 'hh ey n ow v ax' \
  -o hey_nova.wake --reference-wav reference.wav
uv run mintwakeword detect hey_nova.wake reference.wav
cargo run --locked --release --manifest-path rust/Cargo.toml -- hey_nova.wake reference.wav
```

The example produced a **770-byte** package on the tested setup. Run `generate` twice with the same inputs and toolchain and compare its printed SHA-256. Only the phones are synthesized; the phrase is a label. Use lowercase Flite US English phone names, not raw IPA or stress-marked ARPAbet. Use `--voice awb` to reproduce the tuned evaluation if your Flite build includes that voice.

To try your own recording, convert it to classic mono, 16 kHz PCM16 WAV, then pass it to `detect`:

```sh
ffmpeg -i recorded.m4a -ac 1 -ar 16000 -c:a pcm_s16le recorded.wav
uv run mintwakeword detect hey_nova.wake recorded.wav
```

For live audio, use a system-default microphone with 16 kHz input and grant microphone permission. PortAudio must be available (`libportaudio2` on Debian/Ubuntu).

```sh
uv sync --locked --extra mic
uv run --no-sync mintwakeword listen hey_nova.wake
```

Listen mode emits a JSON line per wake and stops on overflow instead of silently dropping audio. Detection distance is **lower-is-better**, not a probability. `--threshold` changes the maximum accepted distance; higher thresholds increase sensitivity and can increase false wakes. The default `2.0` is a smoke-test setting, not a recommended operating point for human speech.

## Build and integrate

- Python: `uv run --locked python -W error -m unittest discover -s tests -v`.
- Rust: `cargo test --locked --manifest-path rust/Cargo.toml`.
- Both runtimes accept the same versioned [.wake artifact](docs/format.md). Application code supplies PCM and receives events; synthesis is not part of runtime. Native mobile, browser, and microcontroller bindings are not shipped or verified.
- Run `uv run mintwakeword evaluate hey_nova.wake --positive nova.wav --negative speech.wav` for a first labeled replay. Repeat the flags to add more recordings.
Tiny offline wake-word packages from explicit pronunciation, without per-phrase model training.

If you try it, [tell us what you found](https://github.com/suhaasbadada/mintwakeword/issues/new): your phrase, device, and whether it missed or woke by mistake. Please don’t post private recordings. Star the repo if you’d like to follow the project.
