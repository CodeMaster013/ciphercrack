//! Post-hoc neural language model (NLM) verification via ONNX Runtime.
//!
//! The embedded model is a small autoregressive character-level language model
//! exported to ONNX (`models/char_lm.onnx`, see `scripts/build_char_lm.py`).
//! For each character position it takes the previous 6 characters and emits a
//! log-probability distribution over the next character. A candidate plaintext
//! is scored by the mean natural-log probability per character.
//!
//! The NLM is deliberately **not** used inside optimization loops: it is only
//! applied to the top-k candidate plaintexts returned by a solver.
//!
//! Note on interior mutability: `ort` 2.0.0-rc.15's `Session::run` requires
//! `&mut Session`. The `Mutex<Session>` here only serialises access to the
//! ONNX Runtime session handle; it is not search/optimization state.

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

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use crate::config::{NLM_BOS_ID, NLM_CONTEXT_LEN, NLM_VOCAB_SIZE};
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
use crate::error::Error;
use crate::error::Result;

/// Embedded NLM model bytes.
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
static CHAR_LM_MODEL: &[u8] = include_bytes!("../../models/char_lm.onnx");

/// Calibration constants from `models/char_lm_meta.json`.
const NLM_ENGLISH_REF: f32 = -2.8949;
const NLM_RANDOM_REF: f32 = -5.8976;

/// Longest prefix of a candidate scored by the NLM (bounds latency on huge inputs).
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
const NLM_MAX_CHARS: usize = 2_000;

/// Result of NLM verification for one candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedCandidate {
    pub plaintext: String,
    pub ngram_score: f32,
    pub nlm_score: f32,
    pub nlm_quality: f32,
}

/// Neural language model verifier.
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
pub struct NlmVerifier {
    session: Mutex<Session>,
    _env: Environment,
    english_ref: f32,
    random_ref: f32,
}

#[cfg(all(feature = "ort", not(feature = "no-ml")))]
impl NlmVerifier {
    /// Load the verifier from ONNX model bytes.
    pub fn load(model_bytes: &[u8]) -> Result<Self> {
        let env = crate::ort_env::shared_environment()?;
        let threads = 1usize;
        let mut builder = Session::builder(&env)
            .map_err(|e| Error::Model(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::Model(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| Error::Model(e.to_string()))?;
        let session = builder
            .commit_from_memory(model_bytes)
            .map_err(|e| Error::Model(e.to_string()))?;
        Ok(Self {
            session: Mutex::new(session),
            _env: env,
            english_ref: NLM_ENGLISH_REF,
            random_ref: NLM_RANDOM_REF,
        })
    }

    /// Load the embedded model.
    pub fn load_embedded() -> Result<Self> {
        Self::load(CHAR_LM_MODEL)
    }

    /// Encode text into the model's 29-symbol vocabulary.
    pub fn tokenize(text: &str) -> Vec<i64> {
        text.chars()
            .map(|c| {
                if c.is_ascii_uppercase() {
                    (c as u8 - b'A') as i64
                } else if c.is_ascii_lowercase() {
                    (c as u8 - b'a') as i64
                } else if matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c') {
                    26
                } else {
                    27
                }
            })
            .collect()
    }

    /// Mean natural-log probability per character for `text`.
    pub fn score(&self, text: &str) -> Result<f32> {
        let mut ids = Self::tokenize(text);
        if ids.is_empty() {
            return Ok(self.random_ref);
        }
        if ids.len() > NLM_MAX_CHARS {
            ids.truncate(NLM_MAX_CHARS);
        }
        const K: usize = NLM_CONTEXT_LEN;
        let bos = NLM_BOS_ID as i64;
        // full[i] = token at position i; full[0] is BOS, full[i+1] = ids[i].
        let t = ids.len();
        let rows = t; // one prediction per real character
        let mut columns: Vec<Vec<i64>> = (0..K).map(|_| Vec::with_capacity(rows)).collect();
        for row in 0..rows {
            // Predict ids[row] = full[row + 1] from full[row+1-K ..= row].
            for (j, col) in columns.iter_mut().enumerate() {
                let src = (row as isize) + 1 - (K as isize) + (j as isize);
                let tok = if src <= 0 {
                    bos
                } else {
                    let idx = (src - 1) as usize;
                    if idx < ids.len() {
                        ids[idx]
                    } else {
                        bos
                    }
                };
                col.push(tok);
            }
        }

        let mut run = {
            let mut session = self
                .session
                .lock()
                .map_err(|_| Error::Model("NLM session mutex poisoned".into()))?;
            let t0 = Tensor::<i64>::from_array(([rows], columns[0].clone()))?;
            let t1 = Tensor::<i64>::from_array(([rows], columns[1].clone()))?;
            let t2 = Tensor::<i64>::from_array(([rows], columns[2].clone()))?;
            let t3 = Tensor::<i64>::from_array(([rows], columns[3].clone()))?;
            let t4 = Tensor::<i64>::from_array(([rows], columns[4].clone()))?;
            let t5 = Tensor::<i64>::from_array(([rows], columns[5].clone()))?;
            let outputs = session.run(ort::inputs![
                "c0" => t0,
                "c1" => t1,
                "c2" => t2,
                "c3" => t3,
                "c4" => t4,
                "c5" => t5,
            ])?;
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            if dims.len() != 2 || dims[0] != rows || dims[1] != NLM_VOCAB_SIZE {
                return Err(Error::Model(format!(
                    "unexpected NLM output shape {dims:?}, expected [{rows}, {NLM_VOCAB_SIZE}]"
                )));
            }
            data.to_vec()
        };

        let mut total = 0.0f64;
        for (row, &target) in ids.iter().enumerate() {
            let idx = row * NLM_VOCAB_SIZE + target as usize;
            total += run[idx] as f64;
        }
        run.clear();
        Ok((total / ids.len() as f64) as f32)
    }

    /// Map an NLM score to a 0..1 quality (English reference -> 1, random -> 0).
    pub fn quality(&self, nlm_score: f32) -> f32 {
        let span = self.english_ref - self.random_ref;
        if span.abs() < 1e-6 {
            return 0.0;
        }
        ((nlm_score - self.random_ref) / span).clamp(0.0, 1.0)
    }

    pub fn english_ref(&self) -> f32 {
        self.english_ref
    }

    pub fn random_ref(&self) -> f32 {
        self.random_ref
    }

    /// Score and rank candidate plaintexts by NLM log-probability (descending).
    ///
    /// `candidates` is a slice of `(plaintext, ngram_score)`. If inference fails
    /// for a candidate, it falls back to its n-gram score so ranking still works.
    pub fn verify(&self, candidates: &[(String, f32)]) -> Vec<VerifiedCandidate> {
        let mut out: Vec<VerifiedCandidate> = candidates
            .iter()
            .map(|(plain, ngram)| {
                let s = self.score(plain).unwrap_or(self.random_ref);
                VerifiedCandidate {
                    plaintext: plain.clone(),
                    ngram_score: *ngram,
                    nlm_score: s,
                    nlm_quality: self.quality(s),
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.nlm_score
                .partial_cmp(&a.nlm_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.ngram_score
                        .partial_cmp(&a.ngram_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.plaintext.cmp(&b.plaintext))
        });
        out
    }
}

/// Stub NLM verifier used when ONNX Runtime support is compiled out
/// (`--features no-ml`, or building without the optional `ort` feature).
/// It reports a fixed quality of 0.5 so callers remain deterministic.
#[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
pub struct NlmVerifier {
    english_ref: f32,
    random_ref: f32,
}

#[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
impl NlmVerifier {
    /// Load the verifier (no model is loaded in the stub).
    pub fn load(_model_bytes: &[u8]) -> Result<Self> {
        Ok(Self {
            english_ref: NLM_ENGLISH_REF,
            random_ref: NLM_RANDOM_REF,
        })
    }

    /// Load the embedded model (no-op in the stub).
    pub fn load_embedded() -> Result<Self> {
        Self::load(&[])
    }

    /// Encode text into the model's 29-symbol vocabulary.
    pub fn tokenize(text: &str) -> Vec<i64> {
        text.chars()
            .map(|c| {
                if c.is_ascii_uppercase() {
                    (c as u8 - b'A') as i64
                } else if c.is_ascii_lowercase() {
                    (c as u8 - b'a') as i64
                } else if matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c') {
                    26
                } else {
                    27
                }
            })
            .collect()
    }

    /// Fixed score for the stub implementation.
    pub fn score(&self, _text: &str) -> Result<f32> {
        Ok(self.english_ref)
    }

    /// Fixed quality of 0.5 for the stub implementation.
    pub fn quality(&self, _nlm_score: f32) -> f32 {
        0.5
    }

    pub fn english_ref(&self) -> f32 {
        self.english_ref
    }

    pub fn random_ref(&self) -> f32 {
        self.random_ref
    }

    /// Score and rank candidate plaintexts; all candidates receive quality 0.5
    /// and ties are broken by n-gram score then plaintext.
    pub fn verify(&self, candidates: &[(String, f32)]) -> Vec<VerifiedCandidate> {
        let mut out: Vec<VerifiedCandidate> = candidates
            .iter()
            .map(|(plain, ngram)| {
                let s = self.score(plain).unwrap_or(self.random_ref);
                VerifiedCandidate {
                    plaintext: plain.clone(),
                    ngram_score: *ngram,
                    nlm_score: s,
                    nlm_quality: self.quality(s),
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.nlm_score
                .partial_cmp(&a.nlm_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.ngram_score
                        .partial_cmp(&a.ngram_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.plaintext.cmp(&b.plaintext))
        });
        out
    }
}

#[cfg(all(test, feature = "ort", not(feature = "no-ml")))]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_maps_alphabet() {
        let t = NlmVerifier::tokenize("Ab z!");
        assert_eq!(t, vec![0, 1, 26, 25, 27]);
    }

    #[test]
    fn english_scores_above_gibberish() {
        let nlm = NlmVerifier::load_embedded().unwrap();
        let english = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.";
        let gibberish = "QXZJ KWVB PMFGY HCLND STROI UEAQZ XWVB PMFGY HCLND STROI UEAQZ";
        let s_en = nlm.score(english).unwrap();
        let s_gib = nlm.score(gibberish).unwrap();
        assert!(s_en > s_gib + 1.0, "english {s_en} gibberish {s_gib}");
        assert!(nlm.quality(s_en) > 0.8);
        assert!(nlm.quality(s_gib) < 0.5);
    }

    #[test]
    fn verify_sorts_best_first() {
        let nlm = NlmVerifier::load_embedded().unwrap();
        let cands = vec![
            ("QXZJ KWVB PMFGY HCLND STROI UEAQZ".to_string(), -8.0f32),
            (
                "The quick brown fox jumps over the lazy dog and keeps running through the field."
                    .to_string(),
                -5.0f32,
            ),
        ];
        let ranked = nlm.verify(&cands);
        assert!(ranked[0].plaintext.starts_with("The quick"));
        assert!(ranked[0].nlm_quality > ranked[1].nlm_quality);
    }
}
