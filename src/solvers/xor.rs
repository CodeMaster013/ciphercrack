//! Single-byte XOR solver (key 1..=255).
//!
//! Convention: the ciphertext is the raw XOR of the plaintext bytes with one
//! byte. When those bytes are not valid UTF-8 they are carried through the
//! pipeline losslessly as Latin-1 code points (`char` = byte value), so
//! [`text_to_bytes`] reverses that mapping. Characters above `0xFF` are
//! re-encoded as UTF-8.
//!
//! Scoring is printability-filtered: candidate keys whose plaintext is at
//! least 95% printable ASCII (plus tab/newline/CR) are ranked by
//! `ngram_score + 5.0 * letter_ratio + 2.0 * min(space_ratio, 0.20)`.
//! The letter/space bonuses are essential when the XOR layer wraps another
//! cipher: wrong keys can turn spaces into repeated letters (yielding a
//! deceptively high n-gram score on a short, degenerate letter stream), while
//! the true key preserves the full letter ratio and word spacing of the
//! intermediate text.

use rayon::prelude::*;

use crate::dispatch::CipherType;
use crate::error::{Error, Result};

use super::{
    ascii_letter_ratio, ascii_printable_ratio, blend_confidence, single_layer_result, RawCandidate,
    SolveContext, SolveResult,
};

/// Minimum printable ratio for a key to be considered plausible.
const PRINTABLE_THRESHOLD: f32 = 0.95;
/// Bonus weight applied to the letter ratio.
const LETTER_RATIO_WEIGHT: f32 = 5.0;
/// Bonus weight applied to the ASCII-space ratio (capped so pathological
/// all-space decodings cannot dominate).
const SPACE_RATIO_WEIGHT: f32 = 2.0;
const SPACE_RATIO_CAP: f32 = 0.20;

/// Convert a (possibly lossless Latin-1) string back to raw bytes.
pub fn text_to_bytes(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let cp = ch as u32;
        if cp <= 0xFF {
            out.push(cp as u8);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

/// Single-byte XOR transform (symmetric).
pub fn xor_bytes(data: &[u8], key: u8) -> Vec<u8> {
    data.iter().map(|&b| b ^ key).collect()
}

/// Losslessly render decoded bytes as a string (ASCII stays ASCII; bytes
/// >= 0x80 become Latin-1 code points so the pipeline can carry them on).
pub fn bytes_to_text(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => bytes.iter().map(|&b| b as char).collect(),
    }
}

/// XOR-encrypt ASCII text with `key` (helper for tests/fixtures).
pub fn xor_encrypt(text: &str, key: u8) -> String {
    let bytes = text.as_bytes();
    bytes_to_text(&xor_bytes(bytes, key))
}

struct XorCandidate {
    combined: f32,
    lowercase_ratio: f32,
    letter_ratio: f32,
    key: u8,
    text: String,
}

fn lowercase_ratio_bytes(bytes: &[u8]) -> f32 {
    if bytes.is_empty() {
        return 0.0;
    }
    let lower = bytes.iter().filter(|b| b.is_ascii_lowercase()).count();
    lower as f32 / bytes.len() as f32
}

fn is_printable_byte(b: u8) -> bool {
    (0x20..=0x7e).contains(&b) || matches!(b, b'\t' | b'\n' | b'\r')
}

/// Solve single-byte XOR.
pub fn solve(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let bytes = text_to_bytes(text);
    if bytes.is_empty() {
        return Err(Error::NoSolution("XOR: empty input".into()));
    }
    let scorer = ctx.scorer;

    let mut evaluated: Vec<XorCandidate> = (1u16..=255)
        .into_par_iter()
        .filter_map(|k| {
            let key = k as u8;
            let decoded: Vec<u8> = bytes.iter().map(|&b| b ^ key).collect();
            let printable = decoded.iter().filter(|&&b| is_printable_byte(b)).count() as f32
                / decoded.len() as f32;
            if printable < PRINTABLE_THRESHOLD {
                return None;
            }
            let letter_ratio =
                decoded.iter().filter(|b| b.is_ascii_alphabetic()).count() as f32
                    / decoded.len() as f32;
            let lower_ratio = lowercase_ratio_bytes(&decoded);
            let space_ratio = decoded.iter().filter(|&&b| b == b' ').count() as f32
                / decoded.len() as f32;
            // Render as Latin-1 chars for n-gram scoring (non-letter bytes
            // are ignored by the n-gram scorer just like punctuation).
            let scored_text: String = decoded.iter().map(|&b| b as char).collect();
            let ngram_score = scorer.score(&scored_text);
            // For the returned plaintext, prefer UTF-8 when valid; otherwise
            // keep the lossless byte string.
            let out_text = bytes_to_text(&decoded);
            Some(XorCandidate {
                combined: ngram_score
                    + LETTER_RATIO_WEIGHT * letter_ratio
                    + SPACE_RATIO_WEIGHT * space_ratio.min(SPACE_RATIO_CAP),
                lowercase_ratio: lower_ratio,
                letter_ratio,
                key,
                text: out_text,
            })
        })
        .collect();

    // If nothing passed the printability filter (non-XOR input), relax the
    // filter so the solver still returns a deterministic ranked list.
    if evaluated.is_empty() {
        evaluated = (1u16..=255)
            .into_par_iter()
            .map(|k| {
                let key = k as u8;
                let decoded: Vec<u8> = bytes.iter().map(|&b| b ^ key).collect();
                let letter_ratio =
                    decoded.iter().filter(|b| b.is_ascii_alphabetic()).count() as f32
                        / decoded.len() as f32;
                let lower_ratio = lowercase_ratio_bytes(&decoded);
                let space_ratio = decoded.iter().filter(|&&b| b == b' ').count() as f32
                    / decoded.len() as f32;
                let scored_text: String = decoded.iter().map(|&b| b as char).collect();
                let ngram_score = scorer.score(&scored_text);
                XorCandidate {
                    combined: ngram_score
                        + LETTER_RATIO_WEIGHT * letter_ratio
                        + SPACE_RATIO_WEIGHT * space_ratio.min(SPACE_RATIO_CAP),
                    lowercase_ratio: lower_ratio,
                    letter_ratio,
                    key,
                    text: bytes_to_text(&decoded),
                }
            })
            .collect();
    }

    // Rank by combined score, prefer natural (mostly lower-case) text on
    // ties so the case-flipped XOR twin (key ^ 0x20) does not win, then key.
    evaluated.sort_by(|a, b| {
        b.combined
            .partial_cmp(&a.combined)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.lowercase_ratio
                    .partial_cmp(&a.lowercase_ratio)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.key.cmp(&b.key))
    });

    // Drop case-equivalent duplicates (key and key^0x20 over letters), keeping
    // the first (more naturally cased / lower key) representative.
    let mut unique: Vec<XorCandidate> = Vec::with_capacity(evaluated.len());
    for cand in evaluated {
        let norm = cand.text.to_lowercase();
        if unique.iter().any(|u| u.text.to_lowercase() == norm) {
            continue;
        }
        unique.push(cand);
    }
    if unique.is_empty() {
        return Err(Error::NoSolution("XOR: no candidates".into()));
    }

    let best = &unique[0];
    let second_comb = unique.get(1).map(|c| c.combined).unwrap_or(f32::NEG_INFINITY);
    let gap = if second_comb.is_finite() {
        (best.combined - second_comb).max(0.0)
    } else {
        1.0
    };
    let letter_part = ((best.letter_ratio - 0.55) / 0.22).clamp(0.0, 1.0);
    let gap_part = (gap / 0.5).clamp(0.0, 1.0);
    let key_confidence = (0.7 * letter_part + 0.3 * gap_part).clamp(0.0, 1.0);

    let best_key = unique[0].key;
    let raw: Vec<RawCandidate> = unique
        .into_iter()
        .map(|cand| RawCandidate {
            plaintext: cand.text,
            key: format!("key=0x{:02X}", cand.key),
            key_confidence: if cand.key == best_key {
                key_confidence
            } else {
                key_confidence * 0.5
            },
        })
        .collect();

    single_layer_result(CipherType::Xor, raw, "XOR", ctx)
}

/// Confidence helper for a decoded XOR candidate (used by composite pruning).
pub fn printable_and_letter_ratios(text: &str) -> (f32, f32, f32) {
    let printable = ascii_printable_ratio(text);
    let letter = ascii_letter_ratio(text);
    let blended = blend_confidence(letter, None);
    (printable, letter, blended)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;

    const PLAIN: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";

    #[test]
    fn recovers_single_byte_key() {
        let t = table(5).unwrap();
        let scorer = AdaptiveScorer::new(t, false);
        let config = Config::default();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        for key in [0x5Au8, 0x21, 0x80, 0x03, 0x7F] {
            let ct = xor_encrypt(PLAIN, key);
            let res = solve(&ct, &ctx).unwrap();
            assert_eq!(res.best.key, format!("key=0x{key:02X}"));
            assert_eq!(res.best.plaintext, PLAIN);
            assert!(res.best.ngram_quality > 0.8);
        }
    }

    #[test]
    fn text_bytes_roundtrip() {
        for key in [0x5Au8, 0x80, 0xFF] {
            let ct = xor_encrypt(PLAIN, key);
            let bytes = text_to_bytes(&ct);
            assert_eq!(bytes, xor_bytes(PLAIN.as_bytes(), key));
        }
    }
}
