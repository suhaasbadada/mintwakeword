use std::{f64::consts::PI, sync::Arc};

use rustfft::{num_complex::Complex64, Fft, FftPlanner};

pub(crate) const RATE: u32 = 16000;
pub(crate) const FRAME: usize = 400;
pub(crate) const HOP: usize = 160;
pub(crate) const DIMS: usize = 12;
const FFT: usize = 512;
const BANDS: usize = 26;

pub(crate) type Features = [f64; DIMS];
pub(crate) type Quantized = [i8; DIMS];

pub(crate) struct Frontend {
    fft: Arc<dyn Fft<f64>>,
    fft_buffer: [Complex64; FFT],
    fft_scratch: Vec<Complex64>,
    window: [f64; FRAME],
    banks: [Vec<(usize, f64)>; BANDS],
    dct: [[f64; DIMS]; BANDS],
}

impl Frontend {
    pub(crate) fn new() -> Self {
        let fft = FftPlanner::new().plan_fft_forward(FFT);
        let fft_scratch = vec![Complex64::default(); fft.get_inplace_scratch_len()];
        let mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
        let step = (mel(7600.0) - mel(50.0)) / (BANDS + 1) as f64;
        let edge = |i| mel(50.0) + i as f64 * step;
        let banks = std::array::from_fn(|i| {
            (0..=FFT / 2)
                .filter_map(|j| {
                    let f = mel((j as u32 * RATE) as f64 / FFT as f64);
                    let weight = ((f - edge(i)) / (edge(i + 1) - edge(i)))
                        .min((edge(i + 2) - f) / (edge(i + 2) - edge(i + 1)));
                    (weight > 0.0).then_some((j, weight))
                })
                .collect()
        });
        let dct = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (2.0 / BANDS as f64).sqrt()
                    * (PI / BANDS as f64 * (i as f64 + 0.5) * (j + 1) as f64).cos()
            })
        });
        Self {
            fft,
            fft_buffer: [Complex64::default(); FFT],
            fft_scratch,
            window: std::array::from_fn(|i| {
                0.54 - 0.46 * (2.0 * PI * i as f64 / (FRAME - 1) as f64).cos()
            }),
            banks,
            dct,
        }
    }

    /// Input is exactly one complete frame of little-endian PCM16.
    pub(crate) fn extract(&mut self, frame: &[u8]) -> (Features, bool) {
        let mut energy = 0.0;
        for ((sample, &window), bin) in frame
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&self.window)
            .zip(&mut self.fft_buffer)
        {
            let x = f64::from(i16::from_le_bytes(*sample)) / 32768.0;
            energy += x * x;
            *bin = Complex64::new(x * window, 0.0);
        }
        self.fft_buffer[FRAME..].fill(Complex64::default());
        self.fft
            .process_with_scratch(&mut self.fft_buffer, &mut self.fft_scratch);
        let power: [_; FFT / 2 + 1] =
            std::array::from_fn(|i| self.fft_buffer[i].norm_sqr() / FFT as f64);
        let mut features = [0.0; DIMS];
        for (bank, dct) in self.banks.iter().zip(&self.dct) {
            let weighted: f64 = bank.iter().map(|&(bin, weight)| power[bin] * weight).sum();
            let log_power = weighted.max(1e-12).ln();
            for (coefficient, factor) in features.iter_mut().zip(dct) {
                *coefficient += log_power * factor;
            }
        }
        (features, energy / FRAME as f64 >= 1e-6)
    }
}

pub(crate) fn quantize(frames: &[Features], output: &mut Vec<Quantized>) {
    let mut means = [0.0; DIMS];
    for row in frames {
        for (mean, value) in means.iter_mut().zip(row) {
            *mean += value;
        }
    }
    means
        .iter_mut()
        .for_each(|mean| *mean /= frames.len() as f64);
    output.clear();
    output.extend(frames.iter().map(|row| {
        std::array::from_fn(|i| {
            ((row[i] - means[i]) * 8.0)
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8
        })
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mfcc_against_python_reference() {
        let mut frontend = Frontend::new();
        let pcm: Vec<_> = (0..(FRAME + HOP) as i32)
            .flat_map(|i| ((((i * i * 13 + i * 31) % 60001) - 30000) as i16).to_le_bytes())
            .collect();
        let (a, voiced_a) = frontend.extract(&pcm[..2 * FRAME]);
        let (b, voiced_b) = frontend.extract(&pcm[2 * HOP..]);
        assert!(voiced_a && voiced_b);
        assert!((a[0] - (-2.749082092289388)).abs() < 1e-10);
        assert!((b[0] - (-7.830705740626429)).abs() < 1e-10);
        assert!((a[11] - (-0.1392289725591846)).abs() < 1e-10);
        assert!((b[11] - 0.7643547280076213).abs() < 1e-10);
        let mut quantized = Vec::new();
        quantize(&[a, b], &mut quantized);
        assert_eq!(
            quantized,
            vec![
                [20, -4, -13, 0, 14, 4, -2, 4, 0, -1, -1, -4],
                [-20, 4, 13, 0, -14, -4, 2, -4, 0, 1, 1, 4],
            ]
        );
        assert!(!frontend.extract(&[0; 2 * FRAME]).1);
    }

    #[test]
    fn quantize_ties_even_and_clipping() {
        let mut output = Vec::new();
        for (delta, expected) in [(0.125, 0), (0.375, 2), (100.0, 127)] {
            quantize(&[[3.0 + delta; DIMS], [3.0; DIMS]], &mut output);
            assert_eq!(output, [[expected; DIMS], [-expected; DIMS]]);
        }
    }
}
