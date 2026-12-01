use std::io::{self, Write};
use std::process::ExitCode;

use mintwakeword::{scan_wav, Wake};

fn run() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [package, recording] = args.as_slice() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: mintwakeword PACKAGE.wake RECORDING.wav",
        ));
    };
    let scan = scan_wav(&Wake::load(package)?, recording, None)?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &scan)?;
    writeln!(stdout)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mintwakeword: {error}");
            ExitCode::FAILURE
        }
    }
}
