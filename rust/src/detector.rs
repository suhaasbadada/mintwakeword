use std::io;

use serde::Serialize;

use crate::audio::{quantize, Features, Frontend, Quantized, DIMS, FRAME, HOP, RATE};
use crate::package::{check_threshold, Wake};

const BLOCK: usize = 16;
const SCAN_HOPS: usize = 2;
const COOLDOWN: u64 = 150;
const BLOCK_BYTES: usize = 2 * (FRAME + (BLOCK - 1) * HOP);
const BLOCK_ADVANCE: usize = 2 * BLOCK * HOP;
const INF: i32 = 1 << 29;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Event {
    pub start_s: f64,
    pub end_s: f64,
    pub emitted_s: f64,
    pub distance: f64,
}

#[derive(Default)]
struct Dtw {
    previous: Vec<i32>,
    current: Vec<i32>,
}

impl Dtw {
    fn score(&mut self, template: &[Quantized], window: &[Quantized]) -> f64 {
        let (m, n) = (template.len(), window.len());
        let band = n.div_ceil(6).max(3) * (m - 1);
        self.previous.resize(n + 1, INF);
        self.current.resize(n + 1, INF);
        self.previous.fill(INF);
        self.previous[0] = 0;
        for (i, t) in template.iter().enumerate() {
            self.current.fill(INF);
            let center = i * (n - 1);
            let first = center.saturating_sub(band).div_ceil(m - 1);
            let last = ((center + band) / (m - 1)).min(n - 1);
            for (j, w) in window.iter().enumerate().take(last + 1).skip(first) {
                let cost: i32 = t
                    .iter()
                    .zip(w)
                    .map(|(&a, &b)| {
                        let delta = i32::from(a) - i32::from(b);
                        delta * delta
                    })
                    .sum();
                self.current[j + 1] = (self.previous[j] + 2 * cost)
                    .min(self.previous[j + 1].min(self.current[j]) + cost)
                    .min(INF);
            }
            std::mem::swap(&mut self.previous, &mut self.current);
        }
        f64::from(self.previous[n]) / ((m + n) * DIMS * 64) as f64
    }
}

/// Streaming mono 16 kHz PCM16 detector. Chunk boundaries do not affect scores
/// or event emission timestamps. Call [`finish`](Self::finish) at end of input.
pub struct Detector<'a> {
    wake: &'a Wake,
    threshold: f64,
    lengths: Vec<usize>,
    frontend: Frontend,
    dtw: Dtw,
    candidate: Vec<Quantized>,
    pending: [u8; BLOCK_BYTES],
    pending_len: usize,
    history: Vec<Features>,
    voiced: Vec<bool>,
    frames: u64,
    next_trigger: u64,
    closed: bool,
    best_distance: Option<f64>,
}

impl<'a> Detector<'a> {
    pub fn new(wake: &'a Wake, threshold: Option<f64>) -> io::Result<Self> {
        let threshold = check_threshold(threshold.unwrap_or(wake.threshold))?;
        let m = wake.template.len();
        let mut lengths: Vec<_> = [70, 85, 100, 115, 130, 145]
            .into_iter()
            .map(|r| (m * r + 50) / 100)
            .collect();
        lengths.dedup();
        let max_len = *lengths.last().unwrap();
        Ok(Self {
            wake,
            threshold,
            lengths,
            frontend: Frontend::new(),
            dtw: Dtw::default(),
            candidate: Vec::with_capacity(max_len),
            pending: [0; BLOCK_BYTES],
            pending_len: 0,
            history: Vec::with_capacity(max_len + BLOCK - 1),
            voiced: Vec::with_capacity(max_len + BLOCK - 1),
            frames: 0,
            next_trigger: 0,
            closed: false,
            best_distance: None,
        })
    }

    pub fn best_distance(&self) -> Option<f64> {
        self.best_distance
    }

    pub fn feed(&mut self, mut pcm: &[u8]) -> io::Result<Vec<Event>> {
        self.ensure_open()?;
        if !pcm.len().is_multiple_of(2) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "PCM chunks must contain whole 16-bit samples",
            ));
        }
        let mut events = Vec::new();
        while !pcm.is_empty() {
            let n = pcm.len().min(BLOCK_BYTES - self.pending_len);
            self.pending[self.pending_len..self.pending_len + n].copy_from_slice(&pcm[..n]);
            self.pending_len += n;
            pcm = &pcm[n..];
            if self.pending_len == BLOCK_BYTES {
                self.consume(&mut events);
                self.pending.copy_within(BLOCK_ADVANCE.., 0);
                self.pending_len -= BLOCK_ADVANCE;
            }
        }
        Ok(events)
    }

    pub fn finish(&mut self) -> io::Result<Vec<Event>> {
        self.ensure_open()?;
        self.closed = true;
        let mut events = Vec::new();
        self.consume(&mut events);
        self.pending_len = 0;
        Ok(events)
    }

    fn ensure_open(&self) -> io::Result<()> {
        if self.closed {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "detector is finished",
            ))
        } else {
            Ok(())
        }
    }

    fn consume(&mut self, events: &mut Vec<Event>) {
        if self.pending_len < 2 * FRAME {
            return;
        }
        let previous_len = self.history.len();
        for start in (0..=self.pending_len - 2 * FRAME).step_by(2 * HOP) {
            let (coefficients, voiced) = self
                .frontend
                .extract(&self.pending[start..start + 2 * FRAME]);
            self.history.push(coefficients);
            self.voiced.push(voiced);
        }
        let base = self.frames - previous_len as u64;
        let emitted = end_time(base + self.history.len() as u64 - 1);
        let max_len = *self.lengths.last().unwrap();
        for end in previous_len..self.history.len() {
            let global_end = base + end as u64;
            if !global_end.is_multiple_of(SCAN_HOPS as u64) {
                continue;
            }
            let mut best = f64::INFINITY;
            let mut length = 0;
            for &n in &self.lengths {
                if n > end + 1 {
                    break;
                }
                let start = end + 1 - n;
                let live = self.voiced[start..=end].iter().filter(|&&v| v).count();
                if live * 5 < n * 2 {
                    continue;
                }
                quantize(&self.history[start..=end], &mut self.candidate);
                let score = self.dtw.score(&self.wake.template, &self.candidate);
                if score < best {
                    best = score;
                    length = n;
                }
            }
            if best.is_finite() {
                self.best_distance = Some(best.min(self.best_distance.unwrap_or(f64::INFINITY)));
                if best <= self.threshold && global_end >= self.next_trigger {
                    events.push(Event {
                        start_s: ((global_end + 1 - length as u64) * HOP as u64) as f64
                            / f64::from(RATE),
                        end_s: end_time(global_end),
                        emitted_s: emitted,
                        distance: best,
                    });
                    self.next_trigger = global_end + COOLDOWN.max(max_len as u64);
                }
            }
        }
        self.frames = base + self.history.len() as u64;
        let discard = self.history.len().saturating_sub(max_len - 1);
        self.history.drain(..discard);
        self.voiced.drain(..discard);
    }
}

fn end_time(end: u64) -> f64 {
    (end * HOP as u64 + FRAME as u64) as f64 / f64::from(RATE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::{test_package, TEST_META};

    #[test]
    fn dtw_uses_weighted_steps_and_normalization() {
        let mut dtw = Dtw::default();
        assert_eq!(
            dtw.score(&[[0; DIMS], [2; DIMS]], &[[0; DIMS], [1; DIMS], [2; DIMS]]),
            1.0 / (5.0 * 64.0)
        );
        assert_eq!(
            dtw.score(&[[-127; DIMS]; 300], &[[127; DIMS]; 435]),
            f64::from(INF) / ((300 + 435) * DIMS * 64) as f64
        );
    }

    #[test]
    fn stream_chunking_timestamps_and_cooldown() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        let pcm = [0x00, 0x10].repeat(FRAME + 170 * HOP + 17);
        let run = |chunk: usize| {
            let mut detector = Detector::new(&wake, None).unwrap();
            let mut events: Vec<_> = pcm
                .chunks(chunk)
                .flat_map(|p| detector.feed(p).unwrap())
                .collect();
            events.extend(detector.finish().unwrap());
            assert!(detector.feed(&[]).is_err());
            assert!(detector.finish().is_err());
            (events, detector.best_distance())
        };
        let expected = (
            vec![
                Event {
                    start_s: 0.01,
                    end_s: 0.165,
                    emitted_s: 0.175,
                    distance: 0.0,
                },
                Event {
                    start_s: 1.51,
                    end_s: 1.665,
                    emitted_s: 1.725,
                    distance: 0.0,
                },
            ],
            Some(0.0),
        );
        assert_eq!(run(pcm.len()), expected);
        assert_eq!(run(46), expected);
    }

    #[test]
    fn final_partial_block_silence_and_invalid_chunks() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        assert!(Detector::new(&wake, Some(-1.0)).is_err());
        let mut detector = Detector::new(&wake, None).unwrap();
        assert!(detector.feed(&[0]).is_err());
        assert!(detector
            .feed(&[0x00, 0x10].repeat(FRAME + 14 * HOP))
            .unwrap()
            .is_empty());
        assert_eq!(
            detector.finish().unwrap(),
            [Event {
                start_s: 0.01,
                end_s: 0.165,
                emitted_s: 0.165,
                distance: 0.0
            }]
        );
        let mut detector = Detector::new(&wake, None).unwrap();
        assert!(detector.feed(&[0; 3 * BLOCK_BYTES]).unwrap().is_empty());
        assert!(detector.finish().unwrap().is_empty());
        assert_eq!(detector.best_distance(), None);
    }
}
