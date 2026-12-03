# Portable wake words and device support

The product goal is reliable, portable offline custom wake words. Improve recognition and the phrase-to-wake workflow across supported runtimes. The project's ESP32 speakers are one eventual hardware target, not a prerequisite for progress on other platforms. The public browser demo is a short microphone test, not evidence that the same detector fits or works on an ESP32. No ESP32 board has passed this checklist yet.

## Portability contract

- Create the wake phrase once, without user recordings, enrollment, or per-phrase model training. Copy the same phrase artifact to compatible runtimes; do not regenerate it for each device. Platform-specific firmware supplies microphone audio and handles wake events.
- Portability is not universal device compatibility. A device needs a suitable microphone, access to its audio stream, a compatible local runtime, and enough resources for the detector. A speaker without a mic cannot hear a wake phrase by itself.
- [`.wake` v1](format.md) is the existing template artifact shared by the Python and Rust runtimes. The browser's shared model uses a different detection path. Do not claim that a browser hit validates a `.wake` file or that the browser model can run on the speakers. Compare candidates on the same clips before selecting an embedded runtime.

## Eventual ESP32 validation

Before choosing an integration, confirm the exact board revision and chip (ESP32-S3 is an unverified planning assumption), microphone or codec, available flash and PSRAM, and firmware stack.

1. Bring up a local mic-to-detector pipeline on one actual speaker. Normalize the input to the detector's PCM contract (for v1, mono 16 kHz signed 16-bit PCM). Confirm that chunking does not change wake decisions on the same captured samples.
2. Run the detector offline in idle mode. On a wake, deliver a local event and retain a short pre-roll so the start of an immediately following command is not lost. Verify this with networking disabled and also test with the speaker playing audio; do not count a playback-only demo as acoustic validation.
3. Measure firmware flash, peak internal RAM and PSRAM, sustained CPU load, audio overruns, and phrase-end latency while the rest of the firmware is running. Record the board, build, detector version, and phrase artifact hash with the results.
4. Apply the [accuracy gate](evaluation.md#next-accuracy-gate) to the actual runtime: at most 15% missed intended wakes, a one-sided 95% upper bound of at most 0.5 false wakes/hour over at least 20 hours of target-absent audio, and p95 phrase-end latency at most 500 ms on the board. Report near-miss behavior separately. Advertise support per tested board and firmware combination, not for the entire ESP32 family by inference.
