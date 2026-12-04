# MintWakeWord

**Pick a phrase. Mint a wake word. Skip the training run.**

Generate a tiny `.wake` file from a typed English phrase, then detect it offline without training a model for each phrase. MintWakeWord matches compact MFCC templates with dynamic time warping. A `.wake` is MintWakeWord data, not a TFLite, ONNX, or Porcupine model.

**Status: experimental.** Synthesized replay works, but the held-out human-speech pilot did not meet its miss-rate target, and accuracy across accents is unverified. Do not rely on it for always-on detection yet. See [the evaluation notes](docs/evaluation.md).

## Try it

Run these commands from the repository root. Use [`uv`](https://docs.astral.sh/uv/getting-started/installation/) with Python 3.11–3.13 and install Flite 2.2 on `PATH` with `kal16` available (`brew install flite` on macOS, or `sudo apt install flite` on Ubuntu 24.04). For the Rust replay command, use a current stable Rust toolchain. The Rust runtime needs neither Python nor Flite; Flite is only used to generate packages.

```sh
uv sync --locked
uv run --offline --no-sync mintwakeword generate 'Hey Nova' \
  -o hey_nova.wake --reference-wav reference.wav
uv run --offline --no-sync mintwakeword detect hey_nova.wake reference.wav
cargo run --locked --release --manifest-path rust/Cargo.toml -- hey_nova.wake reference.wav
```

After setup, generation uses only the installed Flite executable and a built-in voice. It does not download voices or send phrase text to a service. The first Rust build may fetch dependencies; use `cargo run --offline` once they are cached, or run the built binary directly.

Without `--phones`, Flite guesses a US English pronunciation. This mode accepts up to 200 ASCII letters and spaces after trimming outer spaces, with at least one letter. It rejects digits, punctuation (including apostrophes and hyphens), non-ASCII text and other whitespace. The result must be one utterance with 2–40 supported phones and no internal pauses, and the synthesized template must fit the v1 frame limits. Flite may guess names, acronyms, or ambiguous words incorrectly. Listen to the optional `--reference-wav` to check the result.

To choose the pronunciation yourself or use a label outside the text-mode restrictions:

```sh
uv run --offline --no-sync mintwakeword generate 'Hey Nova' --phones 'hh ey n ow v ax' \
  -o hey_nova.wake --reference-wav reference.wav
```

With `--phones`, the phrase is only a label and the compiler skips text pronunciation. Use lowercase Flite US English phones, not raw IPA or stress-marked ARPAbet. Both modes synthesize the selected phones and produce the same `.wake` v1 format. Repeating generation with the same inputs and toolchain should give the same printed SHA-256. Replaying the synthesized reference checks compatibility, not accuracy on human speech. See the [evaluation notes](docs/evaluation.md) for the human pilot results.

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
