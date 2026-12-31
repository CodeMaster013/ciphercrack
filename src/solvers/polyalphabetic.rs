//! Polyalphabetic (Vigenère) solver.
//!
//! Convention: letters are shifted by a repeating key, case is preserved and
//! non-letters are untouched (the key advances only on letters).
//!
//! Strategy:
//! 1. Scan candidate key lengths `1..=max_key_length`, grouping letters into
//!    `m` columns and computing the minimum chi-squared fit to English letter
//!    frequencies for each column independently. Correct key lengths (and
//!    their multiples) produce low per-column chi-squared (≈ degrees of
//!    freedom = 25), while wrong lengths mix shifts and fit poorly.
//! 2. Rank lengths by `average_chi_squared + small length penalty` so the
//!    shortest equivalent key is preferred.
//! 3. Derive each column's shift from the frequency fit, decrypt, and (for
//!    plaintext-looking results) refine the key by coordinate ascent on the
//!    n-gram score of the first `max_eval_chars` characters.
//!
//! The frequency-fit path also works when the Vigenère layer wraps an inner
//! transposition: permutations preserve the global letter multiset, so each
//! column still has an English (shifted) distribution.

use rayon::prelude::*;

use crate::config::ENGLISH_LETTER_FREQ;
use crate::dispatch::CipherType;
use crate::error::{Error, Result};

use super::{
    letter_codes, letter_codes_window, single_layer_result, RawCandidate, SolveContext, SolveResult,
};

/// Encrypt (or decrypt with negated key) letters only, preserving case.
pub fn vigenere_transform(text: &str, key_shifts: &[u8], encrypt: bool) -> String {
    if key_shifts.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;
    let klen = key_shifts.len();
    for ch in text.chars() {
        if ch.is_ascii_uppercase() {
            let c = (ch as u8 - b'A') as usize;
            let k = (key_shifts[idx % klen] % 26) as usize;
            let p = if encrypt { (c + k) % 26 } else { (c + 26 - k) % 26 };
            out.push((b'A' + p as u8) as char);
            idx += 1;
        } else if ch.is_ascii_lowercase() {
            let c = (ch as u8 - b'a') as usize;
            let k = (key_shifts[idx % klen] % 26) as usize;
            let p = if encrypt { (c + k) % 26 } else { (c + 26 - k) % 26 };
            out.push((b'a' + p as u8) as char);
            idx += 1;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Encrypt with an alphabetic key (e.g. `"LEMON"`).
pub fn vigenere_encrypt(text: &str, key: &str) -> String {
    let shifts: Vec<u8> = key
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase() - b'A')
        .collect();
    vigenere_transform(text, &shifts, true)
}

/// Decrypt with an alphabetic key (e.g. `"LEMON"`).
pub fn vigenere_decrypt(text: &str, key: &str) -> String {
    let shifts: Vec<u8> = key
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase() - b'A')
        .collect();
    vigenere_transform(text, &shifts, false)
}

/// Key string from shifts (`A` = 0, ..., `Z` = 25).
pub fn key_string(shifts: &[u8]) -> String {
    shifts
        .iter()
        .map(|&s| (b'A' + s % 26) as char)
        .collect()
}

/// For a column frequency table, find the decryption shift minimizing
/// chi-squared distance from English letter frequencies. Returns `(shift, chi2)`.
pub fn best_column_shift(counts: &[u32; 26]) -> (u8, f64) {
    let total: u32 = counts.iter().sum();
    if total == 0 {
        return (0, 0.0);
    }
    let l = total as f64;
    let mut best_shift = 0u8;
    let mut best_chi = f64::INFINITY;
    for shift in 0..26usize {
        let mut chi = 0.0f64;
        for p in 0..26usize {
            // plaintext letter p corresponds to ciphertext letter (p + shift) % 26
            let observed = counts[(p + shift) % 26] as f64;
            let expected = ENGLISH_LETTER_FREQ[p] * l;
            let diff = observed - expected;
            chi += diff * diff / expected;
        }
        if chi < best_chi - 1e-12 {
            best_chi = chi;
            best_shift = shift as u8;
        }
    }
    (best_shift, best_chi)
}

/// Derive a key for a fixed key length by independent column frequency
/// analysis. Returns `(key_shifts, average_chi_squared)`.
fn column_key(letters: &[u8], m: usize) -> (Vec<u8>, f64) {
    if m == 0 {
        return (Vec::new(), f64::INFINITY);
    }
    let mut columns = vec![[0u32; 26]; m];
    for (i, &c) in letters.iter().enumerate() {
        columns[i % m][c as usize] += 1;
    }
    let mut key = Vec::with_capacity(m);
    let mut chi_sum = 0.0f64;
    for counts in &columns {
        let (shift, chi) = best_column_shift(counts);
        key.push(shift);
        chi_sum += chi;
    }
    (key, chi_sum / m as f64)
}

/// Score a key's decryption on the evaluation prefix of `letters`.
fn vigenere_eval_key(codes: &[u8], key: &[u8], scorer: &dyn crate::scoring::NgramScorer) -> f32 {
    let m = key.len();
    if m == 0 {
        return f32::NEG_INFINITY;
    }
    let n = codes.len().min(300);
    let mut buf = [0u8; 300];
    for i in 0..n {
        let c = codes[i] as i32;
        let k = key[i % m] as i32;
        buf[i] = (c - k).rem_euclid(26) as u8;
    }
    scorer.score_letter_codes(&buf[..n])
}

/// Coordinate-ascent refinement of a Vigenère key on the n-gram score of the
/// first `max_eval_chars` characters. Only used when the decryption already
/// looks English-like.
fn refine_key(codes: &[u8], key: &[u8], scorer: &dyn crate::scoring::NgramScorer) -> Vec<u8> {
    let mut key = key.to_vec();
    let m = key.len();
    if m == 0 || codes.is_empty() {
        return key;
    }
    let mut current = vigenere_eval_key(codes, &key, scorer);
    for _pass in 0..3 {
        let mut improved = false;
        for j in 0..m {
            let mut best_shift = key[j];
            let mut best_score = current;
            for shift in 0..26u8 {
                if shift == key[j] {
                    continue;
                }
                key[j] = shift;
                let s = vigenere_eval_key(codes, &key, scorer);
                if s > best_score + 1e-6 {
                    best_score = s;
                    best_shift = shift;
                }
            }
            key[j] = best_shift;
            if best_shift != key[j] || (best_score - current).abs() > 1e-6 {
                // Note: best_shift may equal original key[j]; check improvement.
            }
            if best_score > current + 1e-6 {
                current = best_score;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    key
}

/// Confidence in a key derived from unigram column chi-squared.
fn fit_confidence(avg_chi: f64) -> f32 {
    let excess = (avg_chi - 25.0).max(0.0);
    (1.0 - excess / 200.0).clamp(0.05, 1.0) as f32
}

/// Solve a Vigenère cipher, optionally guided by a key-length hint.
pub fn solve(
    text: &str,
    key_length_hint: Option<usize>,
    ctx: &SolveContext<'_>,
) -> Result<SolveResult> {
    let letters = letter_codes(text);
    let n = letters.len();
    if n < 2 {
        return Err(Error::NoSolution(
            "Polyalphabetic: not enough letters in input".into(),
        ));
    }
    let max_len_cap = ctx.config.poly_max_key_length.max(1);
    let data_cap = (n / 4).max(1);
    let max_len = max_len_cap.min(data_cap);

    // Scan all key lengths for unigram column fit.
    let scan: Vec<(usize, Vec<u8>, f64, f64)> = (1..=max_len)
        .into_par_iter()
        .map(|m| {
            let (key, avg_chi) = column_key(&letters, m);
            // Model-selection score: total chi-squared across all columns plus
            // a small per-column penalty. Using the total (rather than the
            // average) strongly prefers the shortest fundamental key period
            // over its multiples (e.g. 5 over 10/15/20).
            let metric = avg_chi * m as f64 + m as f64;
            (m, key, avg_chi, metric)
        })
        .collect();
    let mut ranked_lengths: Vec<(usize, Vec<u8>, f64, f64)> = scan;
    ranked_lengths.sort_by(|a, b| {
        a.3.partial_cmp(&b.3)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    // Candidate key lengths: best few by fit, plus the hint when supplied.
    let wanted = ctx.config.poly_refine_candidates.max(1);
    let mut chosen: Vec<usize> = Vec::new();
    for entry in ranked_lengths.iter().take(wanted) {
        if !chosen.contains(&entry.0) {
            chosen.push(entry.0);
        }
    }
    if let Some(hint) = key_length_hint {
        if hint >= 1 && hint <= max_len_cap && !chosen.contains(&hint) {
            // Ensure the hint can be evaluated even if its length exceeds the
            // data-based scan cap.
            if hint <= max_len {
                chosen.push(hint);
            } else if hint <= n / 2 {
                chosen.push(hint);
            }
        }
    }
    if chosen.is_empty() {
        chosen.push(1);
    }

    let eval_codes = letter_codes_window(text, ctx.config.max_eval_chars);
    let scorer = ctx.scorer;

    // Evaluate chosen lengths, keeping their fit metric for ordering.
    let mut evaluated: Vec<(f64, Vec<u8>, f64, String)> = chosen
        .into_par_iter()
        .map(|m| {
            let (key, avg_chi) = if let Some(entry) = ranked_lengths.iter().find(|e| e.0 == m) {
                (entry.1.clone(), entry.2)
            } else {
                column_key(&letters, m)
            };
            let mut key_final = key.clone();
            let mut plain = vigenere_transform(text, &key_final, false);
            // Refine only if the decryption already looks English-like.
            let q = scorer.quality(scorer.score(&plain));
            if q >= 0.5 {
                let refined = refine_key(&eval_codes, &key_final, scorer);
                if refined != key_final {
                    let refined_plain = vigenere_transform(text, &refined, false);
                    if scorer.score(&refined_plain) > scorer.score(&plain) {
                        key_final = refined;
                        plain = refined_plain;
                    }
                }
            }
            let metric = avg_chi * m as f64 + m as f64;
            (metric, key_final, avg_chi, plain)
        })
        .collect();
    // Deterministic order by fit metric, then key length, then plaintext.
    evaluated.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.len().cmp(&b.1.len()))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.3.cmp(&b.3))
    });

    let top_n = ctx.config.nlm_top_k.max(5).min(evaluated.len());
    let raw: Vec<RawCandidate> = evaluated
        .into_iter()
        .take(top_n)
        .map(|(_, key, avg_chi, plain)| RawCandidate {
            plaintext: plain,
            key: format!("key={}", key_string(&key)),
            key_confidence: fit_confidence(avg_chi),
        })
        .collect();

    // Record the actual best key length on the cipher type when known.
    let best_hint = if !raw.is_empty() {
        let key_part = raw[0].key.trim_start_matches("key=");
        let len = key_part.len();
        if len > 0 {
            Some(len)
        } else {
            key_length_hint
        }
    } else {
        key_length_hint
    };

    single_layer_result(
        CipherType::Polyalphabetic {
            key_length_hint: best_hint,
        },
        raw,
        "Polyalphabetic/Vigenere",
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;

    const PLAIN: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.";

    #[test]
    fn recovers_vigenere_key() {
        let t = table(4).unwrap();
        let scorer = AdaptiveScorer::new(t, false);
        let config = Config::default();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        for key in ["LEMON", "CRYPTO", "KEY", "ZEBRA"] {
            let ct = vigenere_encrypt(PLAIN, key);
            assert_ne!(ct, PLAIN);
            let res = solve(&ct, None, &ctx).unwrap();
            assert_eq!(res.best.plaintext, PLAIN, "key {key}");
            assert_eq!(res.best.key, format!("key={key}"));
            assert!(res.best.ngram_quality > 0.8);
        }
    }

    #[test]
    fn column_shift_roundtrip() {
        // Column with plaintext letter distribution shifted by 3.
        let mut counts = [0u32; 26];
        for p in 0..26usize {
            let expected = (crate::config::ENGLISH_LETTER_FREQ[p] * 10000.0).round() as u32;
            counts[(p + 3) % 26] += expected;
        }
        let (shift, chi) = best_column_shift(&counts);
        assert_eq!(shift, 3);
        // Counts are rounded to integers, so a tiny chi-squared residual is
        // expected even when the shift is exact.
        assert!(chi < 0.2, "chi {chi}");
    }
}
