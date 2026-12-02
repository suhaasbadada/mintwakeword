# Browser demo

The demo tests wake phrases with a shared English speech model in the browser. Audio stays on the device, and adding phrases requires no training or recordings.

For local development, install Node.js 22 and npm, then run from the repository root:

```sh
bash web/build.sh
python3 -m http.server 8000 --directory public
```

Open `http://localhost:8000/`. Pick a visible phrase or type your own, then select **Test**. New phrases are saved in the browser. Say the phrase once when prompted: the microphone stops on detection, after a short pause following speech, when you select **Finish**, or at the four-second limit. Microphone access requires permission and either localhost or HTTPS.

GitHub Pages uses the shared model. The optional **Pronunciation (Flite phones)** field requires the experimental loopback server. Build the site first, then run `python -m experiments.pronunciation_preview` from the same checkout. Use NumPy, PyTorch 2.6+, Transformers 4.x, and the pinned model from `experiments/phoneme_replay.py` in the Hugging Face cache. Open `http://127.0.0.1:8843/`. Up to four pronunciations can be separated by `|` (128 characters in total). Audio stays on the machine; the experimental cutoff is not validated for real speech. Leave the field blank when using a plain static server. To generate a `.wake` package or test it against a WAV, use the [CLI](../README.md).

On GitHub, select **Settings → Pages → Build and deployment → GitHub Actions**. The Website workflow builds on pull requests and deploys `main` to Pages.
