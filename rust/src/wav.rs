use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::Serialize;

use crate::audio::RATE;
use crate::{invalid_data, Detector, Event, Wake};

const FORMAT_ERROR: &str = "expected mono 16-bit PCM WAV at 16000 Hz";
const PCM_GUID: [u8; 16] = [
    1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
];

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
    let mut format = None;
    while cursor + 8 <= riff_end {
        let mut chunk = [0; 8];
        source.read_exact(&mut chunk)?;
        let size = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        cursor += 8;
        match &chunk[..4] {
            b"fmt " => {
                let mut fmt = [0; 16];
                if size < 16 || cursor + 16 > riff_end {
                    return Err(invalid_data("truncated WAV format chunk"));
                }
                source.read_exact(&mut fmt)?;
                let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
                match tag {
                    1 => (), // WAVE_FORMAT_PCM
                    0xfffe if size >= 40 && cursor + 40 <= riff_end => {
                        let mut extension = [0; 24];
                        source.read_exact(&mut extension)?;
                        if extension[8..] != PCM_GUID {
                            return Err(invalid_data(FORMAT_ERROR));
                        }
                    }
                    _ => return Err(invalid_data(FORMAT_ERROR)),
                }
                let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
                if channels == 0 || bits == 0 {
                    return Err(invalid_data(FORMAT_ERROR));
                }
                format = Some((channels, rate, bits.div_ceil(8)));
            }
            b"data" => {
                if format != Some((1, RATE, 2)) {
                    return Err(invalid_data(FORMAT_ERROR));
                }
                if cursor + u64::from(size / 2) * 2 > riff_end {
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

    fn wav(sample_bytes: u32, extensible: bool) -> Vec<u8> {
        let mut result = b"RIFF\0\0\0\0WAVEJUNK\x01\x00\x00\x00x\0fmt ".to_vec();
        let fmt_size: u32 = if extensible { 40 } else { 16 };
        result.extend(fmt_size.to_le_bytes());
        let tag: u16 = if extensible { 0xfffe } else { 1 };
        result.extend(tag.to_le_bytes());
        result.extend(1u16.to_le_bytes());
        result.extend(RATE.to_le_bytes());
        result.extend((RATE * 2).to_le_bytes());
        result.extend(2u16.to_le_bytes());
        result.extend(16u16.to_le_bytes());
        if extensible {
            result.extend(22u16.to_le_bytes());
            result.extend(16u16.to_le_bytes());
            result.extend(4u32.to_le_bytes());
            result.extend(PCM_GUID);
        }
        result.extend(b"data");
        result.extend(sample_bytes.to_le_bytes());
        result.resize(result.len() + (sample_bytes + sample_bytes % 2) as usize, 0);
        let riff_size = result.len() as u32 - 8;
        result[4..8].copy_from_slice(&riff_size.to_le_bytes());
        result
    }

    #[test]
    fn supports_chunk_padding_extensible_pcm_and_empty_wav() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        for extensible in [false, true] {
            for byte_count in [0, 3, 9000] {
                let scan =
                    scan_reader(&wake, Cursor::new(wav(byte_count, extensible)), None).unwrap();
                assert_eq!(scan.duration_s, (byte_count / 2) as f64 / f64::from(RATE));
                assert!(scan.events.is_empty());
                assert_eq!(scan.best_distance, None);
            }
        }
    }

    #[test]
    fn rejects_invalid_sample_format_and_truncated_data() {
        let wake = Wake::from_bytes(&test_package(20, 0.0, TEST_META)).unwrap();
        let mut truncated = wav(800, false);
        truncated.pop();
        let error = scan_reader(&wake, Cursor::new(truncated), None).unwrap_err();
        assert_eq!(error.to_string(), "truncated WAV data");
        let mut invalid = wav(800, false);
        invalid[32..36].copy_from_slice(&8000u32.to_le_bytes());
        let error = scan_reader(&wake, Cursor::new(invalid), None).unwrap_err();
        assert_eq!(error.to_string(), FORMAT_ERROR);
    }
}
