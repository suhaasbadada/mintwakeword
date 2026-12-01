//! Offline MintWakeWord v1 runtime for mono 16 kHz PCM16 audio.

mod audio;
mod detector;
mod package;
mod wav;

pub use detector::{Detector, Event};
pub use package::{Metadata, Wake};
pub use wav::{scan_wav, Scan};

fn invalid_data(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}
