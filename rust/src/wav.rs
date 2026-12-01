use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::Serialize;

use crate::audio::RATE;
use crate::{invalid_data, Detector, Event, Wake};

const FORMAT_ERROR: &str = "expected mono 16-bit PCM WAV at 16000 Hz";

#[derive(Debug, PartialEq, Serialize)]
pub struct Scan {
    pub duration_s: f64,
    pub best_distance: Option<f64>,
    pub events: Vec<Event>,
}

/// Scan a mono 16 kHz PCM16 WAV in bounded chunks. An optional threshold
/// overrides the one stored in the package.
pub fn scan_wav(wake: &Wake, path: impl AsRef<Path>, threshold: Option<f64>) -> io::Result<Scan> {
    scan_reader(wake, BufReader::new(File::open(path)?), threshold)
}

fn scan_reader(
    wake: &Wake,
    mut source: impl Read + Seek,
    threshold: Option<f64>,
) -> io::Result<Scan> {
    let mut detector = Detector::new(wake, threshold)?;
    let samples = read_header(&mut source)?;
    let mut remaining = samples;
    let mut buffer = [0; 2 * 4096];
    let mut events = Vec::new();
    while remaining != 0 {
        let n = remaining.min(4096);
        let chunk = &mut buffer[..2 * n as usize];
        source.read_exact(chunk).map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                invalid_data("truncated WAV data")
            } else {
                error
            }
        })?;
        events.extend(detector.feed(chunk)?);
        remaining -= n;
    }
    events.extend(detector.finish()?);
    Ok(Scan {
        duration_s: f64::from(samples) / f64::from(RATE),
        best_distance: detector.best_distance(),
        events,
    })
}

/// Return the number of full PCM16 samples and leave the reader at the data.
fn read_header(source: &mut (impl Read + Seek)) -> io::Result<u32> {
    let mut header = [0; 12];
    source.read_exact(&mut header)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return Err(invalid_data("expected RIFF/WAVE header"));
    }
    let riff_end = u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap())) + 8;
    let mut cursor = 12;
    let mut valid_format = false;
    while cursor + 8 <= riff_end {
        let mut chunk = [0; 8];
        source.read_exact(&mut chunk)?;
        let size = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        cursor += 8;
        match &chunk[..4] {
            b"fmt " => {
                let mut fmt = [0; 16];
                if size < 16 || cursor + u64::from(size) > riff_end {
                    return Err(invalid_data("truncated WAV format chunk"));
                }
                source.read_exact(&mut fmt)?;
                let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
                let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                let align = u16::from_le_bytes([fmt[12], fmt[13]]);
                let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
                if (tag, channels, rate, align, bits) != (1, 1, RATE, 2, 16) {
                    return Err(invalid_data(FORMAT_ERROR));
                }
                valid_format = true;
            }
            b"data" => {
                if !valid_format {
                    return Err(invalid_data(FORMAT_ERROR));
                }
                if size & 1 != 0 {
                    return Err(invalid_data("WAV data must contain whole 16-bit samples"));
                }
                if cursor + u64::from(size) > riff_end {
                    return Err(invalid_data("truncated WAV data"));
                }
                return Ok(size / 2);
            }
            _ => (),
        }
        // RIFF chunks are padded to an even byte offset; the pad is not counted in size.
        cursor += u64::from(size) + u64::from(size % 2);
        source.seek(SeekFrom::Start(cursor))?;
    }
    Err(invalid_data("fmt chunk and/or data chunk missing"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::{test_package, TEST_META};
    use std::io::Cursor;

    fn wav(sample_bytes: u32) -> Vec<u8> {
        let mut result = b"RIFF\0\0\0\0WAVEJUNK\x01\x00\x00\x00x\0fmt ".to_vec();
        result.extend(16u32.to_le_bytes());
        result.extend(1u16.to_le_bytes());
        result.extend(1u16.to_le_bytes());
        result.extend(16000u32.to_le_bytes());
        result.extend(32000u32.to_le_bytes());
        result.extend(2u16.to_le_bytes());
        result.extend(16u16.to_le_bytes());
        result.extend(b"data");
        result.extend(sample_bytes.to_le_bytes());
        result.resize(result.len() + (sample_bytes + sample_bytes % 2) as usize, 0);
        let riff_size = result.len() as u32 - 8;
        result[4..8].copy_from_slice(&riff_size.to_le_bytes());
        result
    }

    #[test]
    fn supports_chunk_padding_and_empty_wav() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        for (byte_count, seconds) in [(0, 0.0), (9000, 0.28125)] {
            let scan = scan_reader(&wake, Cursor::new(wav(byte_count)), None).unwrap();
            assert_eq!(scan.duration_s, seconds);
            assert!(scan.events.is_empty());
            assert_eq!(scan.best_distance, None);
        }
    }

    #[test]
    fn rejects_invalid_sample_format_and_truncated_data() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        let mut truncated = wav(800);
        truncated.pop();
        let error = scan_reader(&wake, Cursor::new(truncated), None).unwrap_err();
        assert_eq!(error.to_string(), "truncated WAV data");
        let mut invalid = wav(800);
        invalid[34..38].copy_from_slice(&8000u32.to_le_bytes());
        let error = scan_reader(&wake, Cursor::new(invalid), None).unwrap_err();
        assert_eq!(error.to_string(), FORMAT_ERROR);
    }

    #[test]
    fn rejects_partial_pcm_frame_even_when_only_full_frames_exist() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        let odd = wav(9001);
        let mut missing_partial = wav(9000);
        missing_partial[50..54].copy_from_slice(&9001u32.to_le_bytes());
        for bytes in [&odd[..], &missing_partial[..]] {
            let error = scan_reader(&wake, Cursor::new(bytes), None).unwrap_err();
            assert_eq!(
                error.to_string(),
                "WAV data must contain whole 16-bit samples"
            );
        }
    }
}
