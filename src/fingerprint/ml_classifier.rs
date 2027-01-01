//! ONNX cipher-type classifier.
//!
//! The embedded model (`models/cipher_classifier.onnx`) is a small MLP
//! (48 -> 64 -> 32 -> 10) trained on synthetic ciphertexts by
//! `scripts/train_classifier.py`. It maps the feature vector produced by
//! [`crate::fingerprint::features::extract_features`] to logits over ten
//! classes; softmax is applied here.
//!
//! Note on interior mutability: `ort` 2.0.0-rc.15 requires `&mut Session` to
//! run inference, so the session lives behind a `Mutex`. This is only the
//! ONNX Runtime handle, never search/optimization state.

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use std::sync::Mutex;

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use ort::environment::Environment;
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use ort::session::builder::GraphOptimizationLevel;
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use ort::session::Session;
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use ort::value::Tensor;
use serde::Serialize;

use crate::config::{CLASSIFIER_CLASSES, FEATURE_DIM};
use crate::error::{Error, Result};
use crate::fingerprint::features::extract_features;

/// Embedded classifier model bytes.
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
static CLASSIFIER_MODEL: &[u8] = include_bytes!("../../models/cipher_classifier.onnx");

/// Number of classifier classes.
pub const NUM_CLASSES: usize = 10;

/// Classifier labels (index = ONNX output index).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum MlClass {
    Plaintext,
    Caesar,
    Affine,
    Substitution,
    Vigenere,
    RailFence,
    Columnar,
    Playfair,
    Hill,
    Xor,
}

impl MlClass {
    pub const ALL: [MlClass; NUM_CLASSES] = [
        MlClass::Plaintext,
        MlClass::Caesar,
        MlClass::Affine,
        MlClass::Substitution,
        MlClass::Vigenere,
        MlClass::RailFence,
        MlClass::Columnar,
        MlClass::Playfair,
        MlClass::Hill,
        MlClass::Xor,
    ];

    pub fn index(self) -> usize {
        match self {
            MlClass::Plaintext => 0,
            MlClass::Caesar => 1,
            MlClass::Affine => 2,
            MlClass::Substitution => 3,
            MlClass::Vigenere => 4,
            MlClass::RailFence => 5,
            MlClass::Columnar => 6,
            MlClass::Playfair => 7,
            MlClass::Hill => 8,
            MlClass::Xor => 9,
        }
    }

    pub fn from_index(i: usize) -> Option<Self> {
        Self::ALL.get(i).copied()
    }

    pub fn name(self) -> &'static str {
        CLASSIFIER_CLASSES[self.index()]
    }
}

/// Output of the ML classifier.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassificationResult {
    pub class: MlClass,
    /// Softmax probability of the winning class.
    pub confidence: f32,
    /// Full softmax distribution (indexed by `MlClass::index`).
    pub probabilities: [f32; NUM_CLASSES],
    /// Runner-up class and its probability (useful for ambiguity checks).
    pub runner_up: MlClass,
    pub runner_up_confidence: f32,
}

/// ONNX cipher-type classifier.
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
pub struct CipherClassifier {
    session: Mutex<Session>,
    _env: Environment,
}

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
impl CipherClassifier {
    /// Load the classifier from ONNX model bytes.
    pub fn load(model_bytes: &[u8]) -> Result<Self> {
        let env = crate::ort_env::shared_environment()?;
        let mut builder = Session::builder(&env)
            .map_err(|e| Error::Model(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::Model(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| Error::Model(e.to_string()))?;
        let session = builder
            .commit_from_memory(model_bytes)
            .map_err(|e| Error::Model(e.to_string()))?;
        Ok(Self {
            session: Mutex::new(session),
            _env: env,
        })
    }

    /// Load the embedded classifier model.
    pub fn load_embedded() -> Result<Self> {
        Self::load(CLASSIFIER_MODEL)
    }

    /// Feature vector used by the classifier (exposed for diagnostics/tests).
    pub fn features(text: &str) -> [f32; FEATURE_DIM] {
        extract_features(text)
    }

    /// Classify a ciphertext and return the softmax distribution.
    pub fn classify(&self, text: &str) -> Result<ClassificationResult> {
        let feats = extract_features(text);
        let tensor = Tensor::from_array(([1usize, FEATURE_DIM], feats.to_vec()))?;
        let logits: Vec<f32> = {
            let mut session = self
                .session
                .lock()
                .map_err(|_| Error::Model("classifier session mutex poisoned".into()))?;
            let outputs = session.run(ort::inputs!["features" => &tensor])?;
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            if dims != [1, NUM_CLASSES] {
                return Err(Error::Model(format!(
                    "unexpected classifier output shape {dims:?}, expected [1, {NUM_CLASSES}]"
                )));
            }
            data.to_vec()
        };
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::Model("classifier produced non-finite logits".into()));
        }
        // Numerically stable softmax.
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = [0.0f32; NUM_CLASSES];
        let mut sum = 0.0f32;
        for (i, &l) in logits.iter().enumerate() {
            let e = (l - max_logit).exp();
            probs[i] = e;
            sum += e;
        }
        for p in probs.iter_mut() {
            *p /= sum;
        }
        let mut best = 0usize;
        let mut second = 0usize;
        for i in 1..NUM_CLASSES {
            if probs[i] > probs[best] {
                second = best;
                best = i;
            } else if i != best && (second == best || probs[i] > probs[second]) {
                second = i;
            }
        }
        // Make sure runner-up is never the winner (when best == 0 initially).
        if second == best {
            second = (0..NUM_CLASSES).find(|&i| i != best).unwrap_or(0);
        }
        let class = MlClass::from_index(best)
            .ok_or_else(|| Error::Model("classifier index out of range".into()))?;
        let runner_up = MlClass::from_index(second)
            .ok_or_else(|| Error::Model("classifier index out of range".into()))?;
        Ok(ClassificationResult {
            class,
            confidence: probs[best],
            probabilities: probs,
            runner_up,
            runner_up_confidence: probs[second],
        })
    }

    /// Return the top-n class labels by probability (descending).
    pub fn top_classes(&self, result: &ClassificationResult, n: usize) -> Vec<(MlClass, f32)> {
        let mut pairs: Vec<(MlClass, f32)> = MlClass::ALL
            .iter()
            .map(|&c| (c, result.probabilities[c.index()]))
            .collect();
        pairs.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.index().cmp(&b.0.index()))
        });
        pairs.truncate(n);
        pairs
    }
}

/// Stub classifier used when ONNX Runtime support is compiled out
/// (`--features no-ml`, or building without the optional `ort` feature).
#[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
pub struct CipherClassifier {
    _private: (),
}

#[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
impl CipherClassifier {
    /// Load the classifier (always succeeds; classification returns an error).
    pub fn load(_model_bytes: &[u8]) -> Result<Self> {
        Ok(Self { _private: () })
    }

    /// Load the embedded classifier model.
    pub fn load_embedded() -> Result<Self> {
        Self::load(&[])
    }

    /// Feature vector used by the classifier (exposed for diagnostics/tests).
    pub fn features(text: &str) -> [f32; FEATURE_DIM] {
        extract_features(text)
    }

    /// Classification is unavailable without ONNX Runtime support.
    pub fn classify(&self, _text: &str) -> Result<ClassificationResult> {
        Err(Error::Model(
            "ML classifier unavailable: built without ONNX Runtime (no-ml)".into(),
        ))
    }

    /// Return the top-n class labels by probability (descending).
    pub fn top_classes(&self, result: &ClassificationResult, n: usize) -> Vec<(MlClass, f32)> {
        let mut pairs: Vec<(MlClass, f32)> = MlClass::ALL
            .iter()
            .map(|&c| (c, result.probabilities[c.index()]))
            .collect();
        pairs.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.index().cmp(&b.0.index()))
        });
        pairs.truncate(n);
        pairs
    }
}

#[cfg(all(test, feature = "ort", not(feature = "no-ml")))]
mod tests {
    use super::*;

    #[test]
    fn embedded_classifier_loads_and_predicts() {
        let clf = CipherClassifier::load_embedded().unwrap();
        let plain = "hows Whereon the stars in secret influence comment. When I perceive that men as plants increase, Cheered and checked even by the self-same sky: Vaunt in their youthful sap, at height decrease, And wear their brave state out of memory. Then the conceit of this inconstant stay, Sets you most rich in youth before my sight, Where wasteful Time debateth with Decay To change your day of youth to sullied";
        let res = clf.classify(plain).unwrap();
        let total: f32 = res.probabilities.iter().sum();
        assert!((total - 1.0).abs() < 1e-4);
        assert_eq!(res.class, MlClass::Plaintext, "probs {:?}", res.probabilities);
        assert!(res.confidence > 0.85, "confidence {}", res.confidence);

        // Caesar shift of the same plaintext should be recognised as monoalphabetic.
        let shifted: String = plain
            .chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    let base = if c.is_ascii_uppercase() { b'A' } else { b'a' };
                    (base + (c as u8 - base + 3) % 26) as char
                } else {
                    c
                }
            })
            .collect();
        let res2 = clf.classify(&shifted).unwrap();
        let top = clf.top_classes(&res2, 3);
        assert!(
            top.iter().any(|(c, _)| matches!(
                c,
                MlClass::Caesar | MlClass::Affine | MlClass::Substitution
            )),
            "top classes: {top:?}"
        );
    }
}
