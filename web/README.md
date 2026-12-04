# Browser demo

The site generates real `.wake` v1 packages using WebAssembly Flite and the Python compiler running in Pyodide. Choose a preset or type a custom phrase such as `Hey Mycroft`. Leave the phones field blank to let Flite guess the pronunciation, or enter lowercase Flite phones to override it. The generated result shows the phones actually used. Test the generated reference, another WAV, or a four-second microphone recording. Audio and packages are processed on-device. Pyodide and NumPy are loaded from a version-pinned CDN on first use. The browser build may not produce identical bytes to a native toolchain.

For local development, activate Emscripten 4.0.10, then run from the repository root:

```sh
bash web/build.sh
python3 -m http.server 8873 --bind 127.0.0.1 --directory public
```

Open [http://127.0.0.1:8873/](http://127.0.0.1:8873/). Enter `Hey Mycroft`, click **Generate .wake**, then **Test reference**. Try **Record 4 seconds** to test your own voice. Microphone access requires permission and either localhost or HTTPS. The demo uses the baseline detector, not the experimental frozen phoneme model. A single replay match is not an accuracy measurement.

With Node, Playwright and its Chromium browser installed, run `node web/smoke.cjs http://127.0.0.1:8873/` from another terminal. The smoke uses only synthesized or generated audio, including a fake microphone stream; it does not measure human accuracy. `PLAYWRIGHT_MODULE` and `CHROMIUM_BIN` can point at an existing local Playwright module and Chromium executable.

On GitHub, select **Settings → Pages → Build and deployment → GitHub Actions**. The Website workflow builds on pull requests and deploys `main` to Pages.
