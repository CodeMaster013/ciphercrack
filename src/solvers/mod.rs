//! Classical cipher solvers and shared solution types.
//!
//! Every solver follows the same contract: take ciphertext plus a
//! [`SolveContext`] and return a [`SolveResult`] containing the best solution
//! and a ranked list of alternatives. Solvers are deterministic: all search
//! randomness comes from seeded `StdRng` streams derived from
//! [`crate::config::SEARCH_SEED`], and parallel reductions sort explicitly.

pub mod composite;
pub mod hill;
pub mod monoalphabetic;
pub mod polyalphabetic;
pub mod transposition;
pub mod xor;

use std::time::Instant;

use serde::Serialize;

use crate::config::{Config, LOW_CONFIDENCE_QUALITY_THRESHOLD, PLAINTEXT_QUALITY_THRESHOLD};
use crate::dispatch::CipherType;
use crate::error::Result;
use crate::fingerprint::ml_classifier::CipherClassifier;
use crate::scoring::nlm_verifier::NlmVerifier;
use crate::scoring::NgramScorer;

/// Shared solver context.
pub struct SolveContext<'a> {
    pub scorer: &'a dyn NgramScorer,
    pub nlm: Option<&'a NlmVerifier>,
    pub classifier: Option<&'a CipherClassifier>,
    pub config: &'a Config,
    /// Optional emergency wall-clock guard. Normal deterministic runs pass
    /// `None`; the composite planner uses it only as a safety net.
    pub deadline: Option<Instant>,
}

/// One candidate plaintext produced by a solver before NLM verification.
#[derive(Debug, Clone)]
pub struct RawCandidate {
    pub plaintext: String,
    pub key: String,
    /// Confidence in the recovered key/layer (0..1), independent of whether
    /// the resulting plaintext is English (used by composite peeling).
    pub key_confidence: f32,
}

/// A fully evaluated candidate solution.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Solution {
    /// Cipher / variant name (for composite results: the layer chain).
    pub cipher: String,
    /// Key description.
    pub key: String,
    pub plaintext: String,
    pub ngram_score: f32,
    pub ngram_quality: f32,
    pub nlm_score: Option<f32>,
    pub nlm_quality: Option<f32>,
    /// Confidence that the plaintext is correct English (0..1).
    pub confidence: f32,
    /// Confidence in the recovered key/layer (0..1).
    pub key_confidence: f32,
    /// Flagged when the n-gram score is below the order-aware threshold.
    pub low_confidence: bool,
}

/// One peeled layer of a composite solution.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerRecord {
    pub cipher: String,
    pub key: String,
    pub key_confidence: f32,
    /// N-gram Englishness quality of the text after peeling this layer.
    pub text_quality: f32,
}

/// Output of a solver invocation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SolveResult {
    pub cipher_type: CipherType,
    pub best: Solution,
    /// Top verified alternatives, best first (includes `best` or starts with
    /// alternative candidates depending on solver; never empty when best exists).
    pub candidates: Vec<Solution>,
    /// Peeled layers, outermost first. For single-layer solvers this has one
    /// entry; for composite results it has one entry per peeled cipher.
    pub layers: Vec<LayerRecord>,
    pub low_confidence: bool,
    pub warnings: Vec<String>,
}

/// Extract all ASCII letters from `text` as upper-case codes 0..=25.
pub fn letter_codes(text: &str) -> Vec<u8> {
    text.bytes()
        .filter_map(|b| {
            if b.is_ascii_uppercase() {
                Some(b - b'A')
            } else if b.is_ascii_lowercase() {
                Some(b - b'a')
            } else {
                None
            }
        })
        .collect()
}

/// Take up to `max_letters` letter codes from `text`.
pub fn letter_codes_prefix(text: &str, max_letters: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_letters.min(text.len()));
    for b in text.bytes() {
        if out.len() >= max_letters {
            break;
        }
        if b.is_ascii_uppercase() {
            out.push(b - b'A');
        } else if b.is_ascii_lowercase() {
            out.push(b - b'a');
        }
    }
    out
}

/// Take letter codes from the first `max_chars` characters of `text`.
///
/// If the window contains very few letters (e.g. text with lots of
/// punctuation) and the full text has more, fall back to the first
/// `max_chars` letters so optimization still has signal.
pub fn letter_codes_window(text: &str, max_chars: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_chars);
    for ch in text.chars().take(max_chars) {
        if ch.is_ascii_uppercase() {
            out.push(ch as u8 - b'A');
        } else if ch.is_ascii_lowercase() {
            out.push(ch as u8 - b'a');
        }
    }
    if out.len() < 16 && text.chars().count() > max_chars {
        out = letter_codes_prefix(text, max_chars);
    }
    out
}

/// Apply a 26-letter mapping (cipher letter -> plain letter) preserving case
/// and passing non-letters (including non-ASCII characters) through unchanged.
pub fn map_letters_preserve_case(text: &str, mapping: &[u8; 26]) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii_uppercase() {
            let idx = (ch as u8 - b'A') as usize;
            out.push((b'A' + mapping[idx]) as char);
        } else if ch.is_ascii_lowercase() {
            let idx = (ch as u8 - b'a') as usize;
            out.push((b'a' + mapping[idx]) as char);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Blend n-gram quality with optional NLM quality into a 0..1 confidence.
pub fn blend_confidence(ngram_quality: f32, nlm_quality: Option<f32>) -> f32 {
    match nlm_quality {
        Some(q) => 0.7 * ngram_quality + 0.3 * q,
        None => ngram_quality,
    }
}

fn base_solution(raw: &RawCandidate, cipher_name: &str, ctx: &SolveContext) -> Solution {
    let ngram_score = ctx.scorer.score(&raw.plaintext);
    let ngram_quality = ctx.scorer.quality(ngram_score);
    let confidence = blend_confidence(ngram_quality, None);
    let low_confidence = ngram_quality < LOW_CONFIDENCE_QUALITY_THRESHOLD
        || ngram_score < ctx.scorer.low_confidence_score();
    Solution {
        cipher: cipher_name.to_string(),
        key: raw.key.clone(),
        plaintext: raw.plaintext.clone(),
        ngram_score,
        ngram_quality,
        nlm_score: None,
        nlm_quality: None,
        confidence,
        key_confidence: raw.key_confidence,
        low_confidence,
    }
}

/// Finalize raw candidates into [`Solution`]s.
///
/// Ranking policy:
/// - If the best candidate looks like English (n-gram quality >= 0.5), the
///   top `nlm_top_k` candidates are verified by the NLM (when available) and
///   ordered by NLM score, falling back to n-gram score. The NLM is only run
///   on that top-k set (never on every candidate).
/// - If no candidate looks like English (this happens for intermediate
///   composite layers), the solver-supplied order is preserved; NLM scoring
///   is skipped so composite search stays cheap.
///
/// The returned vector is never empty when `raw` is non-empty, and its first
/// entry is the solver's chosen best solution.
pub fn finalize_solutions(
    raw: Vec<RawCandidate>,
    cipher_name: &str,
    ctx: &SolveContext,
) -> Vec<Solution> {
    if raw.is_empty() {
        return Vec::new();
    }
    // Deduplicate identical plaintexts while preserving solver order.
    let mut dedup: Vec<RawCandidate> = Vec::with_capacity(raw.len());
    for cand in raw {
        if let Some(existing) = dedup.iter_mut().find(|c| c.plaintext == cand.plaintext) {
            if cand.key_confidence > existing.key_confidence {
                *existing = cand;
            }
        } else {
            dedup.push(cand);
        }
    }

    let mut evaluated: Vec<Solution> = dedup
        .iter()
        .map(|r| base_solution(r, cipher_name, ctx))
        .collect();

    // Only treat the candidate set as English-like when the solver's own
    // highest-priority candidate is English-like. Intermediate composite
    // layers are intentionally non-English (e.g. Vigenere/Rail Fence output),
    // and a wrong XOR key can produce a deceptively high n-gram score on a
    // degenerate sparse letter stream; re-sorting by raw n-gram would discard
    // the solver's key-fit ordering in that case.
    let english_like = evaluated
        .first()
        .map(|s| s.ngram_quality >= 0.5)
        .unwrap_or(false);

    if english_like {
        // Rank by n-gram first, then verify the top-k with the NLM.
        evaluated.sort_by(|a, b| {
            b.ngram_score
                .partial_cmp(&a.ngram_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.key_confidence
                        .partial_cmp(&a.key_confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| a.plaintext.cmp(&b.plaintext))
        });
        if let Some(nlm) = ctx.nlm {
            let k = ctx.config.nlm_top_k.max(1).min(evaluated.len());
            for sol in evaluated.iter_mut().take(k) {
                if let Ok(score) = nlm.score(&sol.plaintext) {
                    let q = nlm.quality(score);
                    sol.nlm_score = Some(score);
                    sol.nlm_quality = Some(q);
                    sol.confidence = blend_confidence(sol.ngram_quality, Some(q));
                }
            }
            // Rank verified candidates by blended confidence first. NLM
            // log-probabilities can differ by tiny amounts on near-English
            // candidates whose qualities are both clamped to 1.0; n-gram
            // score breaks such ties so a substantially worse transposition
            // (e.g. width=10 for a width=5 columnar cipher) cannot win on a
            // 0.004-NLM fluctuation.
            evaluated[..k].sort_by(|a, b| {
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        b.ngram_score
                            .partial_cmp(&a.ngram_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        b.nlm_score
                            .partial_cmp(&a.nlm_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| a.key.cmp(&b.key))
                    .then_with(|| a.plaintext.cmp(&b.plaintext))
            });
        }
    }
    evaluated
}

/// Wrap a single solution into a `SolveResult` with a layer record.
pub fn single_layer_result(
    cipher_type: CipherType,
    raw: Vec<RawCandidate>,
    cipher_name: &str,
    ctx: &SolveContext,
) -> Result<SolveResult> {
    let sols = finalize_solutions(raw, cipher_name, ctx);
    let best = sols
        .first()
        .cloned()
        .ok_or_else(|| crate::error::Error::NoSolution(format!("{cipher_name}: no candidates")))?;
    let layers = vec![LayerRecord {
        cipher: cipher_name.to_string(),
        key: best.key.clone(),
        key_confidence: best.key_confidence,
        text_quality: best.ngram_quality,
    }];
    let low_confidence = best.low_confidence;
    Ok(SolveResult {
        cipher_type,
        best,
        candidates: sols,
        layers,
        low_confidence,
        warnings: Vec::new(),
    })
}

/// True when the text reaches the "plain English" n-gram quality threshold.
pub fn is_plaintext_quality(text: &str, scorer: &dyn NgramScorer) -> bool {
    scorer.quality(scorer.score(text)) >= PLAINTEXT_QUALITY_THRESHOLD
}

/// Ratio of characters that are printable ASCII or common whitespace.
pub fn ascii_printable_ratio(text: &str) -> f32 {
    let mut total = 0usize;
    let mut ok = 0usize;
    for ch in text.chars() {
        total += 1;
        let cp = ch as u32;
        if (0x20..=0x7e).contains(&cp) || matches!(ch, '\t' | '\n' | '\r') {
            ok += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        ok as f32 / total as f32
    }
}

/// Ratio of characters that are ASCII letters.
pub fn ascii_letter_ratio(text: &str) -> f32 {
    let mut total = 0usize;
    let mut ok = 0usize;
    for ch in text.chars() {
        total += 1;
        if ch.is_ascii_alphabetic() {
            ok += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        ok as f32 / total as f32
    }
}
