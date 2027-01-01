//! Process-wide ONNX Runtime environment.
//!
//! `ort` 2.0.0-rc.15 allows only one `Environment` per process, so the
//! classifier and the NLM verifier share this lazily initialised handle.

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
mod enabled {
    use std::sync::OnceLock;

    use ort::environment::Environment;

    use crate::error::{Error, Result};

    static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

    /// Return a clone of the shared ONNX Runtime environment.
    pub fn shared_environment() -> Result<Environment> {
        match ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string())) {
            Ok(env) => Ok(env.clone()),
            Err(e) => Err(Error::Model(format!(
                "failed to initialise ONNX Runtime environment: {e}"
            ))),
        }
    }
}

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
pub use enabled::shared_environment;

#[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
/// Return a clean error when this build has no ONNX Runtime support.
pub fn shared_environment() -> crate::error::Result<()> {
    Err(crate::error::Error::Model(
        "ONNX Runtime support is disabled in this build".into(),
    ))
}
