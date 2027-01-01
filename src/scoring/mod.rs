//! Scoring: n-gram fitness, adaptive order selection, and the ONNX NLM verifier.

pub mod ngram_table;
pub mod nlm_verifier;

use std::collections::HashMap;

use crate::error::{Error, Result};
use ngram_table::NgramTable;

/// Fitness function shared by every solver and optimizer.
///
/// Higher is better; values are (negative) average log10 n-gram probabilities.
pub trait NgramScorer: Send + Sync {
    /// Score a text string (non-letters ignored).
    fn score(&self, text: &str) -> f32;
    /// Score pre-filtered letter codes (0..=25); hot path for optimizers.
    fn score_letter_codes(&self, codes: &[u8]) -> f32;
    /// N-gram order of the underlying table.
    fn order(&self) -> u8;
    /// Score assigned to unseen n-grams.
    fn floor(&self) -> f32;
    /// Mean score of English reference samples.
    fn english_ref(&self) -> f32;
    /// Mean score of uniform random letters.
    fn random_ref(&self) -> f32;
    /// Map a raw score to a 0..1 Englishness quality.
    fn quality(&self, score: f32) -> f32;
    /// Raw score below which a candidate is flagged low-confidence.
    fn low_confidence_score(&self) -> f32;
    /// Whether the AZdecrypt-style entropy multiplier is active.
    fn entropy_term_enabled(&self) -> bool;
}

impl NgramScorer for NgramTable {
    #[inline]
    fn score(&self, text: &str) -> f32 {
        NgramTable::score(self, text)
    }
    #[inline]
    fn score_letter_codes(&self, codes: &[u8]) -> f32 {
        NgramTable::score_letter_codes(self, codes)
    }
    #[inline]
    fn order(&self) -> u8 {
        NgramTable::order(self)
    }
    #[inline]
    fn floor(&self) -> f32 {
        NgramTable::floor(self)
    }
    #[inline]
    fn english_ref(&self) -> f32 {
        NgramTable::english_ref(self)
    }
    #[inline]
    fn random_ref(&self) -> f32 {
        NgramTable::random_ref(self)
    }
    #[inline]
    fn quality(&self, score: f32) -> f32 {
        NgramTable::quality(self, score)
    }
    #[inline]
    fn low_confidence_score(&self) -> f32 {
        NgramTable::low_confidence_score(self)
    }
    fn entropy_term_enabled(&self) -> bool {
        false
    }
}

/// Shannon entropy in bits over the characters of `text`.
pub fn shannon_entropy_bits(text: &str) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let mut freq: HashMap<char, u32> = HashMap::new();
    let mut n = 0u32;
    for ch in text.chars() {
        *freq.entry(ch).or_insert(0) += 1;
        n += 1;
    }
    let nf = n as f32;
    let mut h = 0.0f32;
    for &c in freq.values() {
        let p = c as f32 / nf;
        h -= p * p.log2();
    }
    h
}

/// Optional AZdecrypt-style wrapper: `score = ngram_score * entropy(text)`.
///
/// Disabled by default (`Config::use_entropy_term = false`). Reference values
/// used for quality mapping are scaled by the typical English entropy (~4.2
/// bits/char) so confidence calibration stays comparable when the flag is on.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveScorer<'a> {
    table: &'a NgramTable,
    use_entropy_term: bool,
}

impl<'a> AdaptiveScorer<'a> {
    pub fn new(table: &'a NgramTable, use_entropy_term: bool) -> Self {
        Self {
            table,
            use_entropy_term,
        }
    }

    pub fn table(&self) -> &'a NgramTable {
        self.table
    }
}

const ENTROPY_ENGLISH_REF: f32 = 4.2;

impl NgramScorer for AdaptiveScorer<'_> {
    fn score(&self, text: &str) -> f32 {
        let raw = self.table.score(text);
        if self.use_entropy_term {
            raw * shannon_entropy_bits(text)
        } else {
            raw
        }
    }

    fn score_letter_codes(&self, codes: &[u8]) -> f32 {
        let raw = self.table.score_letter_codes(codes);
        if self.use_entropy_term {
            let mut counts = [0u32; 26];
            for &c in codes {
                if (c as usize) < 26 {
                    counts[c as usize] += 1;
                }
            }
            let n = codes.len().max(1) as f32;
            let mut h = 0.0f32;
            for &c in &counts {
                if c > 0 {
                    let p = c as f32 / n;
                    h -= p * p.log2();
                }
            }
            raw * h
        } else {
            raw
        }
    }

    #[inline]
    fn order(&self) -> u8 {
        self.table.order()
    }
    #[inline]
    fn floor(&self) -> f32 {
        self.table.floor()
    }
    #[inline]
    fn english_ref(&self) -> f32 {
        if self.use_entropy_term {
            self.table.english_ref() * ENTROPY_ENGLISH_REF
        } else {
            self.table.english_ref()
        }
    }
    #[inline]
    fn random_ref(&self) -> f32 {
        if self.use_entropy_term {
            self.table.random_ref() * ENTROPY_ENGLISH_REF
        } else {
            self.table.random_ref()
        }
    }
    #[inline]
    fn quality(&self, score: f32) -> f32 {
        if self.use_entropy_term {
            let span = self.english_ref() - self.random_ref();
            if span.abs() < 1e-6 {
                return 0.0;
            }
            ((score - self.random_ref()) / span).clamp(0.0, 1.0)
        } else {
            self.table.quality(score)
        }
    }
    #[inline]
    fn low_confidence_score(&self) -> f32 {
        if self.use_entropy_term {
            self.table.low_confidence_score() * ENTROPY_ENGLISH_REF
        } else {
            self.table.low_confidence_score()
        }
    }
    fn entropy_term_enabled(&self) -> bool {
        self.use_entropy_term
    }
}

/// Select the n-gram order for a given input length.
///
/// Adaptive policy: 4-grams for inputs under 100 characters, 5-grams for
/// inputs of 100 characters or more.
///
/// Note: the original design sketch proposed 6-grams for inputs >= 200 chars,
/// but 6-gram support (a sparse/1.2 GB table) is explicitly listed as a future
/// enhancement, so requests for order 6 are clamped to 5 here and reported by
/// [`validate_order_override`].
pub fn select_order(input_len: usize, override_: Option<u8>) -> u8 {
    #[cfg(all(feature = "ort", not(feature = "no-ml")))]
    {
        match override_ {
            Some(4) => 4,
            Some(5) | Some(6) => 5,
            Some(o) => o,
            None => {
                if input_len >= 100 {
                    5
                } else {
                    4
                }
            }
        }
    }
    #[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
    {
        // Only the embedded 4-gram table is available without ONNX/ML support.
        let _ = (input_len, override_);
        4
    }
}

/// Validate a user-supplied n-gram order override.
///
/// Returns the effective order (6 -> 5 with the caller responsible for a
/// warning, see [`order_override_was_clamped`]).
pub fn validate_order_override(override_: Option<u8>) -> Result<Option<u8>> {
    match override_ {
        None => Ok(None),
        Some(4) => Ok(Some(4)),
        Some(5) => Ok(Some(5)),
        Some(6) => Ok(Some(5)),
        Some(other) => Err(Error::InvalidNgramOrder(other)),
    }
}

/// True when an override of 6 was requested (and will be clamped to 5).
pub fn order_override_was_clamped(override_: Option<u8>) -> bool {
    override_ == Some(6)
}

/// Human-readable description of the order used.
pub fn order_name(order: u8) -> &'static str {
    match order {
        4 => "quadgram (4-gram)",
        5 => "quintgram (5-gram)",
        _ => "n-gram",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_order_policy() {
        assert_eq!(select_order(50, None), 4);
        assert_eq!(select_order(99, None), 4);
        assert_eq!(select_order(100, None), 5);
        assert_eq!(select_order(250, None), 5);
        assert_eq!(select_order(250, Some(4)), 4);
        assert_eq!(select_order(50, Some(5)), 5);
        assert_eq!(select_order(250, Some(6)), 5);
        assert!(validate_order_override(Some(3)).is_err());
        assert_eq!(validate_order_override(Some(6)).unwrap(), Some(5));
    }

    #[test]
    fn entropy_helper() {
        assert!((shannon_entropy_bits("aaaa") - 0.0).abs() < 1e-6);
        assert!((shannon_entropy_bits("ab") - 1.0).abs() < 1e-6);
        assert!((shannon_entropy_bits("abcd") - 2.0).abs() < 1e-6);
    }
}
