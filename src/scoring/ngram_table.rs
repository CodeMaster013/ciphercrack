//! Flat, base-26 indexed n-gram log10-probability tables.
//!
//! Embedded binary format (`NGM1`, little-endian):
//! ```text
//! magic        [u8; 4]  = b"NGM1"
//! order        u32
//! n            u32      = 26^order
//! floor        f32      = log10(0.01 / total)
//! english_ref  f32      = mean score of English 300-letter samples
//! random_ref   f32      = mean score of uniform-random 300-letter samples
//! body         n * f32  = log10(count / total), or `floor` when unseen
//! ```
//!
//! The Practical Cryptography text format (`"QUADGRAM COUNT"` per line) is
//! also supported via [`NgramTable::from_practical_cryptography_text`].

use std::sync::OnceLock;

use crate::config::KASISKI_MAX_LETTERS;
use crate::error::{Error, Result};

/// Embedded 4-gram table (canonical Practical Cryptography quadgrams).
static QUADGRAM_DATA: &[u8] = include_bytes!("../../data/quadgrams.bin");
/// Embedded 5-gram table (counted from the Project Gutenberg corpus).
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
static QUINTGRAM_DATA: &[u8] = include_bytes!("../../data/quintgrams.bin");

const MAGIC: &[u8; 4] = b"NGM1";
const HEADER_LEN: usize = 24;

/// A dense n-gram log-probability table indexed by base-26 encoding.
#[derive(Debug, Clone)]
pub struct NgramTable {
    order: u8,
    scores: Vec<f32>,
    floor: f32,
    english_ref: f32,
    random_ref: f32,
}

impl NgramTable {
    /// Parse the embedded binary table format.
    pub fn from_binary_bytes(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() < HEADER_LEN {
            return Err("table too short for header".into());
        }
        if &bytes[0..4] != MAGIC {
            return Err("bad table magic (expected NGM1)".into());
        }
        let order = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let floor = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let english_ref = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let random_ref = f32::from_le_bytes(bytes[20..24].try_into().unwrap());
        if order != 4 && order != 5 {
            return Err(format!("unsupported embedded n-gram order {order}"));
        }
        let expected_n = 26usize.pow(order);
        if n as usize != expected_n {
            return Err(format!("table size mismatch: header says {n}, expected {expected_n}"));
        }
        let body = &bytes[HEADER_LEN..];
        if body.len() != expected_n * 4 {
            return Err(format!(
                "table body size mismatch: got {} bytes, expected {}",
                body.len(),
                expected_n * 4
            ));
        }
        let mut scores = Vec::with_capacity(expected_n);
        for chunk in body.chunks_exact(4) {
            scores.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            order: order as u8,
            scores,
            floor,
            english_ref,
            random_ref,
        })
    }

    /// Parse a table in the Practical Cryptography text format
    /// (`"GRAM COUNT"` per line, e.g. `TION 13168375`).
    ///
    /// Calibration references are estimated from a short English reference
    /// paragraph and deterministic pseudo-random letters so the returned table
    /// can be used for quality scoring as well.
    pub fn from_practical_cryptography_text(order: u8, text: &str) -> Result<Self> {
        if order != 4 && order != 5 {
            return Err(Error::InvalidNgramOrder(order));
        }
        let n = 26usize.pow(order as u32);
        let mut counts = vec![0u64; n];
        let mut seen_total: u64 = 0;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(gram), Some(count_str)) = (parts.next(), parts.next()) else {
                continue;
            };
            if gram.len() != order as usize {
                continue;
            }
            let Some(cnt) = count_str.parse::<u64>().ok() else {
                continue;
            };
            let mut idx = 0usize;
            let mut ok = true;
            for b in gram.bytes() {
                let up = b.to_ascii_uppercase();
                if up.is_ascii_uppercase() {
                    idx = idx * 26 + (up - b'A') as usize;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                counts[idx] = cnt;
                seen_total = seen_total.saturating_add(cnt);
            }
        }
        if seen_total == 0 {
            return Err(Error::TableUnavailable("no n-grams found in text table".into()));
        }
        let total = seen_total as f64;
        let floor = (0.01f64 / total).log10() as f32;
        let mut scores = vec![floor; n];
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                scores[i] = (c as f64 / total).log10() as f32;
            }
        }
        let mut table = Self {
            order,
            scores,
            floor,
            english_ref: 0.0,
            random_ref: 0.0,
        };
        table.calibrate_references();
        Ok(table)
    }

    /// Estimate calibration references from a reference paragraph and random letters.
    fn calibrate_references(&mut self) {
        let sample = REFERENCE_ENGLISH;
        let eng = self.score(sample);
        // deterministic pseudo-random letters (xorshift64*)
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut total = 0.0f32;
        let mut runs = 0;
        for _ in 0..64 {
            let mut s = String::with_capacity(300);
            for _ in 0..300 {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
                s.push((b'A' + (v % 26) as u8) as char);
            }
            total += self.score(&s);
            runs += 1;
        }
        self.english_ref = eng.max(eng.min(self.floor) + 1e-3);
        self.random_ref = total / runs as f32;
        if (self.english_ref - self.random_ref).abs() < 1e-6 {
            self.english_ref = self.random_ref + 1.0;
        }
    }

    #[inline]
    fn hash(window: &[u8]) -> usize {
        let mut h = 0usize;
        for &c in window {
            h = h * 26 + c as usize;
        }
        h
    }

    /// Average log10 probability per n-gram window over the alphabetic
    /// characters of `text` (case-insensitive). Returns `floor` when the text
    /// has fewer than `order` letters.
    pub fn score(&self, text: &str) -> f32 {
        let n = self.order as usize;
        let mut ring = [0u8; 8];
        let mut filled = 0usize;
        let mut total = 0.0f32;
        let mut count = 0usize;
        for b in text.bytes() {
            let c = if b.is_ascii_uppercase() {
                b - b'A'
            } else if b.is_ascii_lowercase() {
                b - b'a'
            } else {
                continue;
            };
            if filled < n {
                ring[filled] = c;
                filled += 1;
            } else {
                ring.copy_within(1..n, 0);
                ring[n - 1] = c;
            }
            if filled == n {
                total += self.scores[Self::hash(&ring[..n])];
                count += 1;
            }
        }
        if count == 0 {
            self.floor
        } else {
            total / count as f32
        }
    }

    /// Same as [`NgramTable::score`] but takes pre-filtered letter codes (0..=25).
    /// This is the hot path used inside optimization loops.
    pub fn score_letter_codes(&self, codes: &[u8]) -> f32 {
        let n = self.order as usize;
        if codes.len() < n {
            return self.floor;
        }
        let windows = codes.len() - n + 1;
        let mut total = 0.0f32;
        if n == 4 {
            let s = &self.scores;
            for w in codes.windows(4) {
                let idx = ((w[0] as usize * 26 + w[1] as usize) * 26 + w[2] as usize) * 26
                    + w[3] as usize;
                total += s[idx];
            }
        } else if n == 5 {
            let s = &self.scores;
            for w in codes.windows(5) {
                let idx = (((w[0] as usize * 26 + w[1] as usize) * 26 + w[2] as usize) * 26
                    + w[3] as usize)
                    * 26
                    + w[4] as usize;
                total += s[idx];
            }
        } else {
            for w in codes.windows(n) {
                total += self.scores[Self::hash(w)];
            }
        }
        total / windows as f32
    }

    #[inline]
    pub fn order(&self) -> u8 {
        self.order
    }

    #[inline]
    pub fn floor(&self) -> f32 {
        self.floor
    }

    #[inline]
    pub fn english_ref(&self) -> f32 {
        self.english_ref
    }

    #[inline]
    pub fn random_ref(&self) -> f32 {
        self.random_ref
    }

    /// Map a raw average log10 score to a 0..1 "Englishness" quality.
    /// `english_ref` maps to 1.0 and `random_ref` maps to 0.0.
    #[inline]
    pub fn quality(&self, score: f32) -> f32 {
        let span = self.english_ref - self.random_ref;
        if span.abs() < 1e-6 {
            return 0.0;
        }
        ((score - self.random_ref) / span).clamp(0.0, 1.0)
    }

    /// Raw score below which a candidate is flagged low-confidence.
    /// This corresponds to quality `LOW_CONFIDENCE_QUALITY_THRESHOLD` (0.30):
    /// for quadgrams that is ≈ -7.07 (spec: -7.0), for quintgrams ≈ -8.02.
    #[inline]
    pub fn low_confidence_score(&self) -> f32 {
        self.random_ref
            + crate::config::LOW_CONFIDENCE_QUALITY_THRESHOLD * (self.english_ref - self.random_ref)
    }

    /// Number of table entries.
    pub fn len(&self) -> usize {
        self.scores.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scores.is_empty()
    }

    /// Letter count used by Kasiski features (kept here to share the constant).
    pub const KASISKI_LIMIT: usize = KASISKI_MAX_LETTERS;
}

static QUAD_CACHE: OnceLock<std::result::Result<NgramTable, String>> = OnceLock::new();
#[cfg(all(feature = "ort", not(feature = "no-ml")))]
static QUINT_CACHE: OnceLock<std::result::Result<NgramTable, String>> = OnceLock::new();

/// Load (once) the embedded table of the given order.
pub fn table(order: u8) -> Result<&'static NgramTable> {
    match order {
        4 => QUAD_CACHE
            .get_or_init(|| NgramTable::from_binary_bytes(QUADGRAM_DATA))
            .as_ref()
            .map_err(|e| Error::TableUnavailable(e.clone())),
        #[cfg(all(feature = "ort", not(feature = "no-ml")))]
        5 => QUINT_CACHE
            .get_or_init(|| NgramTable::from_binary_bytes(QUINTGRAM_DATA))
            .as_ref()
            .map_err(|e| Error::TableUnavailable(e.clone())),
        #[cfg(not(all(feature = "ort", not(feature = "no-ml"))))]
        5 => Err(Error::TableUnavailable(
            "5-gram table is disabled in this build (no-ml)".into(),
        )),
        other => Err(Error::InvalidNgramOrder(other)),
    }
}

/// Embedded English reference paragraph used only to calibrate tables parsed
/// from text format (public-domain Project Gutenberg text).
const REFERENCE_ENGLISH: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_tables_load() {
        let q = table(4).unwrap();
        assert_eq!(q.order(), 4);
        assert_eq!(q.len(), 456_976);
        let p = table(5).unwrap();
        assert_eq!(p.order(), 5);
        assert_eq!(p.len(), 11_881_376);
    }

    #[test]
    fn sample_scores_beat_random() {
        let sample = "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG";
        let random = "QXZJKWVBPMFGYHCLNDSTROIUEAQZXWVBPMF";
        for order in [4u8, 5] {
            let t = table(order).unwrap();
            let s_eng = t.score(sample);
            let s_rnd = t.score(random);
            assert!(
                s_eng > s_rnd + 1.5,
                "order {order}: english {s_eng} should beat random {s_rnd}"
            );
            assert!(t.quality(s_eng) > 0.7, "english quality {}", t.quality(s_eng));
            assert!(t.quality(s_rnd) < 0.4, "random quality {}", t.quality(s_rnd));
        }
    }

    #[test]
    fn score_and_codes_agree() {
        let text = "The quick brown fox jumps over the lazy dog!";
        let codes: Vec<u8> = text
            .bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .map(|b| b.to_ascii_uppercase() - b'A')
            .collect();
        for order in [4u8, 5] {
            let t = table(order).unwrap();
            assert!((t.score(text) - t.score_letter_codes(&codes)).abs() < 1e-6);
        }
    }

    #[test]
    fn short_text_returns_floor() {
        let t = table(5).unwrap();
        assert_eq!(t.score("ABC"), t.floor());
    }

    #[test]
    fn text_format_parser_matches_binary_quadgrams() {
        let text = include_str!("../../data/english_quadgrams.txt");
        let parsed = NgramTable::from_practical_cryptography_text(4, text).unwrap();
        let embedded = table(4).unwrap();
        let sample = "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG";
        assert!((parsed.score(sample) - embedded.score(sample)).abs() < 1e-5);
        assert!((parsed.floor() - embedded.floor()).abs() < 1e-5);
    }
}
