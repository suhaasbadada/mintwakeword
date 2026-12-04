# Browser demo

The demo tests presets and typed wake phrases with the same English speech model in the browser. Audio stays on the device, and adding phrases requires no training or enrollment recordings. The Pages site needs a connection to load the page and download the model and runtime on first use. Once loaded, the current tab can run tests without sending audio or phrases to a server. The site does not install itself for offline reopening.

For local development, install Node.js 22 and npm, then run from the repository root:

```sh
bash web/build.sh
python3 -m http.server 8000 --directory public
```

Open `http://localhost:8000/`. Pick a visible phrase or type your own (up to 64 English letters and spaces), then select **Test**. A completed test saves new phrases in the browser, even if the phrase was not detected. Say the phrase once when prompted: the microphone stops on detection, after a short pause following speech, when you select **Finish**, or at the four-second limit. Microphone access requires permission and either localhost or HTTPS. The shared model can miss clear speech; this short microphone test does not generate or test a `.wake` package.

GitHub Pages uses the shared model. The optional **Pronunciation (Flite phones)** field requires the experimental loopback server. Build the site first, then run `python -m experiments.pronunciation_preview` from the same checkout. Use NumPy, PyTorch 2.6+, Transformers 4.x, and the pinned model from `experiments/phoneme_replay.py` in the Hugging Face cache. Open `http://127.0.0.1:8843/`. Up to four pronunciations can be separated by `|` (128 characters in total). Audio stays on the machine; the experimental cutoff is not validated for real speech. Leave the field blank when using a plain static server. To generate a `.wake` package or test it against a WAV, use the [CLI](../README.md).

On GitHub, select **Settings → Pages → Build and deployment → GitHub Actions**. The Website workflow builds on pull requests and deploys `main` to Pages.

For a Pages smoke test, use a fresh browser session. Test a preset and a new typed phrase, confirm that each produces a verdict and local playback, and verify the microphone stops. For a different unsaved phrase, deny permission and confirm it is not saved; restore permission and retry. Block the model download on a fresh load, check the retry message, then unblock it and retry without reloading. In DevTools, check that the shared-model flow only requests static assets and does not send audio or phrase text.
