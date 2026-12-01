use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::audio::{Quantized, DIMS, FRAME, HOP, RATE};
use crate::invalid_data;

const HEADER: usize = 24;
const DIGEST: usize = 32;
const MAX_METADATA: usize = 1024;
const MIN_FRAMES: usize = 20;
const MAX_FRAMES: usize = 300;
const MAX_BYTES: usize = HEADER + MAX_METADATA + MAX_FRAMES * DIMS + DIGEST;
const MAX_DISTANCE: f64 = 254.0 * 254.0 / 64.0;

/// The metadata stored in a MintWakeWord v1 package.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub phrase: String,
    pub locale: String,
    pub phones: String,
    pub generator: String,
}

pub(crate) fn check_threshold(value: f64) -> io::Result<f64> {
    if (0.0..=MAX_DISTANCE).contains(&value) {
        Ok(value)
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("threshold must be between 0 and {MAX_DISTANCE}"),
        ))
    }
}

/// A validated MintWakeWord v1 package.
#[derive(Debug)]
pub struct Wake {
    metadata: Metadata,
    pub(crate) template: Vec<Quantized>,
    pub(crate) threshold: f64,
}

impl Wake {
    /// Read and validate a bounded `.wake` file.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut data = Vec::new();
        File::open(path)?
            .take((MAX_BYTES + 1) as u64)
            .read_to_end(&mut data)?;
        Self::from_bytes(&data)
    }

    /// Validate a complete v1 package held in memory.
    pub fn from_bytes(data: &[u8]) -> io::Result<Self> {
        if !(HEADER + DIGEST..=MAX_BYTES).contains(&data.len()) {
            return Err(invalid_data("invalid .wake size"));
        }
        let u16_at = |i| u16::from_le_bytes([data[i], data[i + 1]]) as usize;
        let rate = u32::from_le_bytes(data[12..16].try_into().unwrap());
        if &data[..4] != b"MWAK"
            || data[4] != 1
            || usize::from(data[5]) != DIMS
            || u16_at(6) != FRAME
            || u16_at(8) != HOP
            || rate != RATE
        {
            return Err(invalid_data(
                "unsupported .wake header or feature parameters",
            ));
        }

        let count = u16_at(10);
        let end = data.len() - DIGEST;
        let meta_end = end.saturating_sub(count * DIMS);
        if !(MIN_FRAMES..=MAX_FRAMES).contains(&count)
            || !(HEADER + 1..=HEADER + MAX_METADATA).contains(&meta_end)
        {
            return Err(invalid_data("invalid .wake dimensions"));
        }
        if Sha256::digest(&data[..end])[..] != data[end..] {
            return Err(invalid_data(".wake checksum mismatch"));
        }

        let metadata = &data[HEADER..meta_end];
        if metadata.iter().find(|byte| !b" \t\n\r".contains(byte)) != Some(&b'{') {
            return Err(invalid_data("invalid .wake metadata"));
        }
        let metadata: Metadata =
            serde_json::from_slice(metadata).map_err(|_| invalid_data("invalid .wake metadata"))?;
        if metadata.locale != "en-US"
            || !metadata
                .phrase
                .chars()
                .any(|ch| !ch.is_whitespace() && !('\x1c'..='\x1f').contains(&ch))
        {
            return Err(invalid_data("invalid .wake metadata"));
        }
        let payload = &data[meta_end..end];
        if payload.contains(&0x80) {
            return Err(invalid_data("invalid .wake quantization"));
        }
        let template = payload
            .as_chunks::<DIMS>()
            .0
            .iter()
            .map(|row| row.map(|coefficient| coefficient as i8))
            .collect();
        let threshold = check_threshold(f64::from_le_bytes(data[16..24].try_into().unwrap()))?;
        Ok(Self {
            metadata,
            template,
            threshold,
        })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }
}

#[cfg(test)]
pub(crate) fn test_package(count: usize, threshold: f64, metadata: &[u8]) -> Vec<u8> {
    let mut data = b"MWAK\x01\x0c\x90\x01\xa0\x00".to_vec();
    data.extend((count as u16).to_le_bytes());
    data.extend(16000u32.to_le_bytes());
    data.extend(threshold.to_le_bytes());
    data.extend(metadata);
    data.resize(data.len() + count * 12, 0);
    data.extend(Sha256::digest(&data));
    data
}

#[cfg(test)]
pub(crate) const TEST_META: &[u8] =
    br#"{"phrase":"mint","locale":"en-US","phones":"mint","generator":"test"}"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_validation() {
        let valid = test_package(20, 2.5, TEST_META);
        let wake = Wake::from_bytes(&valid).unwrap();
        let metadata = wake.metadata();
        assert_eq!(metadata.phrase, "mint");
        assert_eq!(metadata.locale, "en-US");
        assert_eq!(metadata.phones, "mint");
        assert_eq!(metadata.generator, "test");
        assert_eq!(wake.template, vec![[0; 12]; 20]);
        assert_eq!(wake.threshold(), 2.5);
        assert!(Wake::from_bytes(&test_package(300, 1008.0625, TEST_META)).is_ok());
        assert!(Wake::from_bytes(&test_package(19, 0.0, TEST_META)).is_err());
        assert!(Wake::from_bytes(&test_package(301, 0.0, TEST_META)).is_err());
        assert!(Wake::from_bytes(&test_package(20, f64::NAN, TEST_META)).is_err());
        assert!(Wake::from_bytes(&test_package(20, 0.0, b"{}")).is_err());
        assert!(Wake::from_bytes(&valid[..valid.len() - 1]).is_err());
        for offset in [0, 4, 5, 6, 8, 12] {
            let mut incompatible = valid[..valid.len() - 32].to_vec();
            incompatible[offset] ^= 1;
            incompatible.extend(Sha256::digest(&incompatible));
            assert!(Wake::from_bytes(&incompatible)
                .unwrap_err()
                .to_string()
                .contains("header"));
        }
        let mut corrupt = valid;
        let end = corrupt.len() - DIGEST;
        corrupt[end - 1] = 0x80;
        assert!(Wake::from_bytes(&corrupt)
            .unwrap_err()
            .to_string()
            .contains("checksum"));
        corrupt.truncate(end);
        corrupt.extend(Sha256::digest(&corrupt));
        assert!(Wake::from_bytes(&corrupt)
            .unwrap_err()
            .to_string()
            .contains("quantization"));
    }

    #[test]
    fn rejects_invalid_metadata() {
        for metadata in [
            &br#"[]"#[..],
            br#"{"phrase":"\u001c\u3000","locale":"en-US","phones":"x","generator":"test"}"#,
            br#"{"phrase":42,"locale":"en-US","phones":"x","generator":"test"}"#,
            br#"{"phrase":"mint","locale":"en-GB","phones":"x","generator":"test"}"#,
            br#"{"phrase":"mint","locale":"en-US","generator":"test"}"#,
            br#"{"phrase":"mint","locale":"en-US","phones":[]}"#,
            br#"{"phrase":"mint","locale":"en-US","phones":"x","generator":null}"#,
            br#"{"phrase":"\ud800","locale":"en-US","phones":"x","generator":"test"}"#,
            br#"["mint","en-US","x","test"]"#,
            br#"{"phrase":"old","phrase":"mint","locale":"en-US","phones":"x","generator":"test"}"#,
            br#"{"phrase":"mint","locale":"en-US","phones":"x","generator":"test","extra":18446744073709551617}"#,
            br#"{"phrase":"mint","locale":"en-US","phones":"x","generator":"test","\u001b[2J":0}"#,
        ] {
            let error = Wake::from_bytes(&test_package(20, 2.5, metadata)).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert_eq!(error.to_string(), "invalid .wake metadata");
        }
    }
}
