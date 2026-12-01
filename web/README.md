# Browser demo

The site generates real `.wake` v1 packages using WebAssembly Flite and the Python compiler running in Pyodide. Choose a preset or supply a label and explicit Flite phones. Test the generated reference, another WAV, or a four-second microphone recording. Audio and packages are processed on-device. Pyodide and NumPy are loaded from a version-pinned CDN on first use. The browser build may not produce identical bytes to a native toolchain.

For local development, activate Emscripten 4.0.10, then run from the repository root:

```sh
bash web/build.sh
python3 -m http.server 8000 --directory public
```

Open `http://localhost:8000/`. Microphone access requires permission and either localhost or HTTPS. The demo uses the baseline detector, not the experimental frozen phoneme model. A single replay match is not an accuracy measurement.

On GitHub, select **Settings → Pages → Build and deployment → GitHub Actions**. The Website workflow builds on pull requests and deploys `main` to Pages.
