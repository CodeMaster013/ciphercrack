//! Command-line interface definition.

use std::ffi::OsString;

use clap::{ArgAction, Parser};

/// Deterministic offline classical cipher cracker.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "ciphercrack",
    version,
    about = "Deterministic offline classical cipher cracker (encodings, fingerprinting, composite peeling)"
)]
pub struct Cli {
    /// Input file path, or "-" to read from stdin.
    #[arg(value_name = "INPUT", default_value = "-")]
    pub input: String,

    /// Input file path (alternative to the positional argument).
    #[arg(long = "input", value_name = "FILE", conflicts_with = "input")]
    pub input_flag: Option<String>,

    /// Inline ciphertext text (alternative to a file or stdin).
    #[arg(
        short = 't',
        long = "text",
        value_name = "TEXT",
        conflicts_with_all = ["input", "input_flag"],
        allow_hyphen_values = true
    )]
    pub text: Option<OsString>,

    /// Maximum number of cipher layers to peel (composite search).
    #[arg(long = "max-depth", value_name = "N", default_value_t = 3)]
    pub max_depth: u8,

    /// Increase verbosity (repeat for more diagnostic detail).
    #[arg(short = 'v', long = "verbose", action = ArgAction::Count)]
    pub verbose: u8,

    /// Override the adaptive n-gram order (4 or 5; 6 is clamped to 5).
    #[arg(long = "ngram-order", value_name = "ORDER")]
    pub ngram_order: Option<u8>,

    /// Disable the ONNX ML classifier and NLM verifier (statistical path only).
    #[arg(long = "no-ml")]
    pub no_ml: bool,

    /// Enable the optional AZdecrypt-style entropy multiplier in scoring.
    #[arg(long = "entropy-term")]
    pub entropy_term: bool,

    /// Emit the full report as JSON.
    #[arg(long = "json")]
    pub json: bool,
}

impl Cli {
    /// Resolve the effective input path from the positional/`--input` forms.
    pub fn input_path(&self) -> &str {
        self.input_flag.as_deref().unwrap_or(&self.input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_input_is_stdin() {
        let cli = Cli::try_parse_from(["ciphercrack"]).unwrap();
        assert_eq!(cli.input_path(), "-");
        assert_eq!(cli.max_depth, 3);
        assert_eq!(cli.verbose, 0);
        assert!(cli.ngram_order.is_none());
        assert!(!cli.no_ml);
    }

    #[test]
    fn positional_and_input_flag_both_work() {
        let a = Cli::try_parse_from(["ciphercrack", "file.txt", "--max-depth", "2"]).unwrap();
        assert_eq!(a.input_path(), "file.txt");
        assert_eq!(a.max_depth, 2);

        let b = Cli::try_parse_from(["ciphercrack", "--input", "test_caesar.txt"]).unwrap();
        assert_eq!(b.input_path(), "test_caesar.txt");
    }

    #[test]
    fn inline_text_flag_parses_and_conflicts_with_file_inputs() {
        let a = Cli::try_parse_from(["ciphercrack", "-t", "KHOOR ZRUOG"]).unwrap();
        assert_eq!(a.text.as_deref(), Some(std::ffi::OsStr::new("KHOOR ZRUOG")));
        assert_eq!(a.input_path(), "-");

        let b = Cli::try_parse_from(["ciphercrack", "--text", "- .... ."]).unwrap();
        assert_eq!(b.text.as_deref(), Some(std::ffi::OsStr::new("- .... .")));

        assert!(Cli::try_parse_from(["ciphercrack", "-t", "abc", "--input", "f.txt"]).is_err());
        assert!(Cli::try_parse_from(["ciphercrack", "-t", "abc", "f.txt"]).is_err());
    }

    #[test]
    fn flags_parse() {
        let c = Cli::try_parse_from([
            "ciphercrack",
            "-vv",
            "--no-ml",
            "--ngram-order",
            "4",
            "in.txt",
        ])
        .unwrap();
        assert_eq!(c.verbose, 2);
        assert!(c.no_ml);
        assert_eq!(c.ngram_order, Some(4));
    }
}
