# `.wake` version 1

All integers and floating-point values are little-endian. There is one template per file. The wrapper is not an executable, archive, or third-party model format.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 4 | ASCII `MWAK` |
| 4 | 1 | Version `1` |
| 5 | 1 | Feature dimension `12` |
| 6 | 2 | Window samples `400` |
| 8 | 2 | Hop samples `160` |
| 10 | 2 | Template frame count `M`, inclusive bounds 20–300 |
| 12 | 4 | Sample rate `16000` |
| 16 | 8 | Finite IEEE-754 binary64 maximum accepted distance, 0–1008.0625 |
| 24 | 1–1024 | UTF-8 JSON object with exactly four unique keys and valid Unicode string values: nonblank `phrase`, `locale` (`en-US`), `phones`, and `generator` |
| end minus 32 minus `M*12` | `M*12` | Row-major signed 8-bit feature values, range −127…127 |
| end minus 32 | 32 | Raw SHA-256 digest of all preceding bytes; integrity check, not authentication |

The metadata ends where the template begins. JSON whitespace is allowed within the metadata field, but there is no separate padding field. The compiler writes compact JSON with keys sorted and the phrase normalized to NFC. Byte reproducibility is scoped to identical input, Flite 2.2 build and voice, NumPy 2.2.6, and compiler environment. Do not assume identical generation on all architectures: synthesis and the FFT are floating point. The packaged template bytes are portable independently of synthesis.

## Detector semantics

Mono signed PCM16 divided by 32768. Full windows only, symmetric Hamming window. 512-point real DFT with squared magnitude divided by 512. Mel frequency uses `2595*log10(1+f/700)`; 26 triangular filters between 50 and 7600 Hz with 28 equally spaced mel edges. Apply the natural log with a floor of `1e-12`, then orthonormal DCT-II terms c1–c12. Subtract the per-coefficient mean over each full candidate/template window, multiply by 8, round ties to even, and clip to the signed range above.

Scan ends at every other hop (starting at frame zero), evaluating duration ratios 70, 85, 100, 115, 130 and 145 percent of the template, rounded to nearest frame with ties up. A window is eligible if at least 40% of raw frame mean-square values are at least `1e-6`. End-to-end DTW uses squared coefficient distance in integer units. A diagonal step costs twice the local distance; an axial step costs it once. The initial cell costs twice its local distance. Stay within `max(3, ceil(candidate_frames/6))` candidate frames of the linear path joining the corners. Divide total cost by `(M + candidate_frames) * 12 * 64`.

At an end, choose the minimum distance (shorter candidate wins ties). Emit at the first eligible end with distance at or below threshold, then suppress until the end is at least the larger of 150 hops and the longest candidate length past the last wake. The distance does not have to rise above threshold before another wake can emit. Replay batches 16 hops, starting at frame 0, and processes remaining full windows at EOF. `start_s` and `end_s` reflect the selected window; `emitted_s` is the audio-relative end of its batch, not wall-clock latency or a measured word boundary.
