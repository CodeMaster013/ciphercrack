//! Error types for the cipher cracking library.

use thiserror::Error;

/// Top-level library error type.
#[derive(Debug, Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("input is empty")]
    EmptyInput,

    #[error("fingerprinting failed: {0}")]
    FingerprintingFailed(String),

    #[error(
        "fingerprint confidence too low on both paths (ml={ml_confidence:?}, statistical={statistical_confidence:.3}); raw statistical features: {features}"
    )]
    LowFingerprintConfidence {
        ml_confidence: Option<f32>,
        statistical_confidence: f32,
        features: String,
    },

    #[error("maximum composite depth exceeded")]
    DepthExceeded,

    #[error("model inference failed: {0}")]
    Model(String),

    #[error("invalid n-gram order {0}: supported orders are 4 and 5 (6-gram tables are deferred)")]
    InvalidNgramOrder(u8),

    #[error("scoring table unavailable: {0}")]
    TableUnavailable(String),

    #[error("solver failed: {0}")]
    Solver(String),

    #[error("no solution found: {0}")]
    NoSolution(String),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Cli(String),
}

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
impl From<ort::Error> for Error {
    fn from(value: ort::Error) -> Self {
        Error::Model(value.to_string())
    }
}

/// Convenience result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;
