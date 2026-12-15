# Browser listener

The [browser app](https://suhaasbadada.github.io/mintwakeword/) uses the same English speech model for presets and typed wake phrases. The shared model processes audio locally without sending audio or phrases to a server. No training or enrollment recordings are needed.

- **Listen** keeps checking while this tab is visible. It saves the phrase when listening starts, counts detections for the session and shows the three most recent events or test results. Audio is processed in a bounded stream with no recording or playback. **Stop**, switching tabs, leaving the page or a processing failure ends the session. Return and start again manually.
- **Test** checks once and offers local playback. A completed test saves the phrase even on a miss. The microphone stops on detection, after a pause following speech, on **Finish**, or at four seconds.
- **Ready offline** means the browser has cached the page, model and runtime. Visit online first, then reopen the same URL in the same browser profile. Storage eviction or clearing site data can remove offline access. If an update is ready, close all app tabs and reopen to activate it. Browsers without service workers can still use the app online.

Microphone access requires permission and HTTPS or localhost. Clear speech can be missed and other speech can trigger detections. Neither mode generates or tests a `.wake` package.

For local development, install Node.js 22 and npm, then run from the repository root:

```sh
bash web/build.sh
python3 -m http.server 8000 --directory public
```

Open `http://localhost:8000/`. Pick a visible phrase or type your own (up to 64 English letters and spaces). Rebuild after editing: the build generates a versioned service worker with integrity hashes for the static assets. It ignores APIs and non-GET requests. The optional local pronunciation server is not part of the offline cache.

GitHub Pages uses the shared model. The optional **Pronunciation (Flite phones)** field requires the experimental loopback server. Build the site first, then run `python -m experiments.pronunciation_preview` from the same checkout. Use NumPy, PyTorch 2.6+, Transformers 4.x, and the pinned model from `experiments/phoneme_replay.py` in the Hugging Face cache. Open `http://127.0.0.1:8843/`. Up to four pronunciations can be separated by `|` (128 characters in total). Audio stays on the machine; the experimental cutoff is not validated for real speech. Leave the field blank when using a plain static server. To generate a `.wake` package or test it against a WAV, use the [CLI](../README.md).

On GitHub, select **Settings → Pages → Build and deployment → GitHub Actions**. The Website workflow builds on pull requests and deploys `main` to Pages.

For a Pages smoke test, use a fresh browser session. Test a preset and a new typed phrase, confirm that each produces a verdict and local playback, and verify the microphone stops. For a different unsaved phrase, deny permission and confirm it is not saved; restore permission and retry. Block the model download on a fresh load, check the retry message, then unblock it and retry without reloading. In DevTools, check that the shared-model flow only requests static assets and does not send audio or phrase text.

Wait for **Ready offline**, disconnect and reopen. Try **Listen** with repeated synthetic phrases, check the count and recent activity, then stop and verify the microphone is released with no playback. Also check tab hiding, a delayed permission grant after Stop, and restarting Test. For upgrades, rebuild with a changed asset, check for an update while a tab is open, then close all tabs and reopen to verify the new version.
