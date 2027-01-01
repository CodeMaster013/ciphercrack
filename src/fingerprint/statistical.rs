//! Statistical fingerprinting: IoC, Kasiski examination, Friedman test,
//! character-class analysis and letter-frequency chi-squared distance.

use std::collections::HashMap;

use serde::Serialize;

use crate::config::{ENGLISH_LETTER_FREQ, KASISKI_MAX_LETTERS, KASISKI_TOP_K};

/// One Kasiski key-length candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KasiskiCandidate {
    /// Offset between repeated trigrams (candidate key length).
    pub key_length: usize,
    /// Number of repeated trigram pairs at this offset.
    pub repetitions: usize,
}

/// Character-class ratios and casing information.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CharClassRatios {
    pub alpha: f64,
    pub digit: f64,
    pub space: f64,
    pub punct: f64,
    pub other: f64,
    /// Fraction of alphabetic letters that are upper-case.
    pub uppercase_ratio: f64,
}

/// Coarse statistical classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum StatisticalClass {
    Plaintext,
    Monoalphabetic,
    Polyalphabetic,
    Transposition,
    Xor,
    Unknown,
}

/// Complete statistical fingerprint of a text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StatisticalFingerprint {
    pub length: usize,
    pub letter_count: usize,
    /// Index of coincidence over alphabetic letters (English ≈ 0.0667, random ≈ 0.0385).
    pub ioc: f64,
    /// Shannon entropy in bits over all characters.
    pub entropy: f64,
    /// Chi-squared distance of the letter frequency distribution from English.
    pub chi_squared: f64,
    /// Normalised letter frequencies (A..Z).
    pub letter_frequencies: [f64; 26],
    /// Top Kasiski candidate key lengths (highest repetition count first).
    pub kasiski: Vec<KasiskiCandidate>,
    /// Best (smallest) offset among Kasiski candidates with near-maximal counts.
    pub kasiski_key_length_hint: Option<usize>,
    /// Friedman K statistic: (IoC - 1/N) / (1/26 - 1/N).
    pub friedman_k: f64,
    /// Key-length estimate derived from the Friedman K / IoC mixture.
    pub friedman_key_length: Option<f64>,
    /// Combined key-length hint (Kasiski cross-checked with Friedman).
    pub suggested_key_length: Option<usize>,
    pub char_classes: CharClassRatios,
    /// True when every alphabetic character is upper-case.
    pub all_uppercase_letters: bool,
    /// True when the text contains digits or non-space punctuation.
    pub contains_digits_or_symbols: bool,
    /// Adjacent letter-bigram IoC (English ≈ 0.005-0.008, shuffled ≈ 0.0015).
    pub bigram_ioc: f64,
    /// Best Caesar-rotation chi-squared fit (used to spot Caesar-like ciphers).
    pub caesar_best_chi_squared: f64,
    pub caesar_best_shift: u8,
    /// Statistical suggestion.
    pub suggested: StatisticalClass,
    /// Confidence of the statistical suggestion (0..1).
    pub confidence: f32,
}

fn shannon_entropy_bits(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let mut freq: HashMap<char, u32> = HashMap::new();
    let mut n = 0u32;
    for ch in text.chars() {
        *freq.entry(ch).or_insert(0) += 1;
        n += 1;
    }
    let nf = n as f64;
    freq.values()
        .map(|&c| {
            let p = c as f64 / nf;
            -p * p.log2()
        })
        .sum()
}

/// Kasiski examination over the alphabetic letters (capped at 600 letters).
///
/// For every offset `d` in `2..=N/2`, counts how many positions `i` have the
/// same 3-letter sequence at `i` and `i + d`. Returns the top candidates
/// sorted by repetition count (descending), then offset (ascending).
pub fn kasiski_candidates(letters: &[u8]) -> Vec<KasiskiCandidate> {
    let lv = &letters[..letters.len().min(KASISKI_MAX_LETTERS)];
    let l = lv.len();
    if l < 6 {
        return Vec::new();
    }
    let tri: Vec<u32> = lv
        .windows(3)
        .map(|w| ((w[0] as u32) * 26 + w[1] as u32) * 26 + w[2] as u32)
        .collect();
    let t_len = tri.len();
    let mut counts: Vec<(usize, usize)> = Vec::new();
    for d in 2..=(l / 2) {
        if t_len <= d {
            continue;
        }
        let mut c = 0usize;
        for i in 0..(t_len - d) {
            if tri[i] == tri[i + d] {
                c += 1;
            }
        }
        if c > 0 {
            counts.push((d, c));
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    counts
        .into_iter()
        .take(KASISKI_TOP_K)
        .map(|(key_length, repetitions)| KasiskiCandidate {
            key_length,
            repetitions,
        })
        .collect()
}

/// Compute the full statistical fingerprint of `text`.
pub fn statistical_fingerprint(text: &str) -> StatisticalFingerprint {
    let length = text.chars().count();
    let mut counts = [0u64; 26];
    let mut letters: Vec<u8> = Vec::new();
    let mut alpha = 0u64;
    let mut upper = 0u64;
    let mut digit = 0u64;
    let mut space = 0u64;
    let mut punct = 0u64;
    let mut other = 0u64;
    let mut control = 0u64;

    for ch in text.chars() {
        if ch.is_ascii_uppercase() {
            let idx = (ch as u8 - b'A') as usize;
            counts[idx] += 1;
            letters.push(idx as u8);
            alpha += 1;
            upper += 1;
        } else if ch.is_ascii_lowercase() {
            let idx = (ch as u8 - b'a') as usize;
            counts[idx] += 1;
            letters.push(idx as u8);
            alpha += 1;
        } else if ch.is_ascii_digit() {
            digit += 1;
        } else if matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c') {
            space += 1;
        } else if ch.is_ascii_graphic() {
            punct += 1;
        } else {
            if ch.is_ascii_control() {
                control += 1;
            }
            other += 1;
        }
    }

    let l = alpha;
    let entropy = shannon_entropy_bits(text);

    // IoC over letters.
    let ioc = if l > 1 {
        let num: f64 = counts
            .iter()
            .map(|&c| (c as f64) * (c as f64 - 1.0))
            .sum();
        num / (l as f64 * (l as f64 - 1.0))
    } else {
        0.0
    };

    // Letter frequencies and chi-squared distance from English.
    let mut letter_frequencies = [0.0f64; 26];
    let mut chi_squared = 0.0f64;
    if l > 0 {
        for i in 0..26 {
            letter_frequencies[i] = counts[i] as f64 / l as f64;
            let e = ENGLISH_LETTER_FREQ[i] * l as f64;
            let diff = counts[i] as f64 - e;
            chi_squared += diff * diff / e;
        }
    }

    // Best Caesar rotation fit.
    let mut caesar_best_chi_squared = f64::INFINITY;
    let mut caesar_best_shift = 0u8;
    if l > 0 {
        for shift in 0..26usize {
            let mut chi = 0.0f64;
            for i in 0..26 {
                // decrypt: plain = (cipher - shift) mod 26
                let observed = counts[(i + shift) % 26] as f64;
                let e = ENGLISH_LETTER_FREQ[i] * l as f64;
                let diff = observed - e;
                chi += diff * diff / e;
            }
            if chi < caesar_best_chi_squared {
                caesar_best_chi_squared = chi;
                caesar_best_shift = shift as u8;
            }
        }
    } else {
        caesar_best_chi_squared = 0.0;
    }

    // Kasiski candidates.
    let kasiski = kasiski_candidates(&letters);

    // Friedman K and key-length estimate.
    let friedman_k = if l > 1 && l != 26 {
        let lf = l as f64;
        (ioc - 1.0 / lf) / (1.0 / 26.0 - 1.0 / lf)
    } else {
        0.0
    };
    let friedman_key_length = if l >= 26 && ioc > 0.0400 && ioc < 0.0667 {
        let est = (0.0667 - 0.0385) / (ioc - 0.0385);
        if est.is_finite() && (1.0..=60.0).contains(&est) {
            Some(est)
        } else {
            None
        }
    } else if l >= 26 && ioc >= 0.0667 {
        Some(1.0)
    } else {
        None
    };

    // Combined key-length hint.
    //
    // Repeated-trigram offsets are multiples of the true key length (plus
    // occasional accidental collisions). Score each candidate period by the
    // total repetition weight of offsets that are multiples of it, and prefer
    // the fundamental period over its divisors/multiples.
    let mut kasiski_key_length_hint = None;
    if let Some(top) = kasiski.first() {
        if top.repetitions >= 2 {
            let max_l = (l as usize).min(32);
            let mut best: Option<(usize, usize)> = None; // (weight, period)
            for period in 2..=max_l {
                let weight: usize = kasiski
                    .iter()
                    .filter(|c| c.key_length % period == 0)
                    .map(|c| c.repetitions)
                    .sum();
                if weight < 2 {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((bw, bp)) => {
                        weight > bw || (weight == bw && period > bp)
                    }
                };
                if better {
                    best = Some((weight, period));
                }
            }
            kasiski_key_length_hint = best.map(|(_, period)| period);
        }
    }
    let suggested_key_length = match (kasiski_key_length_hint, friedman_key_length) {
        (Some(k), Some(f)) if (k as f64 - f).abs() <= 2.0 => Some(k),
        (Some(_k), Some(f)) if f <= 2.5 => Some(f.round() as usize),
        (Some(k), _) => Some(k),
        (None, Some(f)) if (1.5..=24.0).contains(&f) => Some(f.round() as usize),
        _ => None,
    };

    // Bigram IoC.
    let bigram_ioc = if letters.len() > 2 {
        let mut bc = [0u32; 676];
        for w in letters.windows(2) {
            bc[w[0] as usize * 26 + w[1] as usize] += 1;
        }
        let m = (letters.len() - 1) as f64;
        let num: f64 = bc
            .iter()
            .map(|&c| (c as f64) * (c as f64 - 1.0))
            .sum();
        num / (m * (m - 1.0))
    } else {
        0.0
    };

    let fn_ = length.max(1) as f64;
    let char_classes = CharClassRatios {
        alpha: alpha as f64 / fn_,
        digit: digit as f64 / fn_,
        space: space as f64 / fn_,
        punct: punct as f64 / fn_,
        other: other as f64 / fn_,
        uppercase_ratio: if alpha > 0 {
            upper as f64 / alpha as f64
        } else {
            0.0
        },
    };
    let all_uppercase_letters = alpha > 0 && upper == alpha;
    let contains_digits_or_symbols = digit > 0 || punct > 0;

    // ---- suggestion heuristic -------------------------------------------
    let non_ascii_ratio = char_classes.other;
    let control_ratio = control as f64 / fn_;
    let punct_ratio = (digit + punct) as f64 / fn_;
    let lf = l as f64;
    // Raw single-byte XOR over ASCII tends to produce stray control bytes
    // and/or a high-punctuation, degenerate-letter distribution (e.g. spaces
    // XORed to one repeated letter, giving an extreme IoC).
    let xor_like = non_ascii_ratio > 0.08
        || control_ratio > 0.001
        || (entropy > 5.2 && ioc < 0.05)
        || (punct_ratio > 0.35 && (!(0.05..=0.15).contains(&ioc) || char_classes.alpha < 0.35))
        || (ioc > 0.15 && char_classes.alpha < 0.5);
    let (suggested, confidence) = if length == 0 {
        (StatisticalClass::Unknown, 0.0)
    } else if l == 0 {
        if non_ascii_ratio > 0.1 || digit + punct > 0 {
            (StatisticalClass::Xor, 0.7)
        } else {
            (StatisticalClass::Unknown, 0.1)
        }
    } else if xor_like {
        let conf = if non_ascii_ratio > 0.08 || control_ratio > 0.001 {
            0.88
        } else {
            0.72
        };
        (StatisticalClass::Xor, conf)
    } else if l < 24 {
        (StatisticalClass::Unknown, 0.2)
    } else if ioc >= 0.058 {
        // High IoC: monoalphabetic substitution, transposition or plaintext.
        if chi_squared < 45.0 && bigram_ioc >= 0.0032 {
            (StatisticalClass::Plaintext, 0.62)
        } else if chi_squared < (40.0 + 0.45 * lf) && bigram_ioc < 0.0032 {
            // English-like unigrams but destroyed bigrams: transposition.
            let conf = (0.62 + (0.0032 - bigram_ioc).max(0.0) * 150.0).min(0.88);
            (StatisticalClass::Transposition, conf as f32)
        } else if chi_squared < 45.0 && bigram_ioc < 0.0032 {
            (StatisticalClass::Transposition, 0.75)
        } else {
            // Monoalphabetic (or possibly Hill/Playfair for short samples).
            let base = if l >= 60 { 0.62 } else { 0.5 };
            let bonus = ((ioc - 0.058) / 0.012).clamp(0.0, 0.22);
            (StatisticalClass::Monoalphabetic, (base + bonus).min(0.9) as f32)
        }
    } else if ioc <= 0.056 {
        // Low IoC: polyalphabetic, Hill, Playfair or XOR-like.
        if l < 50 {
            (StatisticalClass::Unknown, 0.35)
        } else {
            let clarity = ((0.056 - ioc) / 0.016).clamp(0.0, 1.0);
            let agreement = match (kasiski_key_length_hint, friedman_key_length) {
                (Some(k), Some(f)) if (k as f64 - f).abs() <= 3.0 => 0.12,
                (Some(_), _) | (_, Some(_)) => 0.06,
                _ => 0.0,
            };
            let conf = (0.52 + 0.22 * clarity + agreement).min(0.9);
            (StatisticalClass::Polyalphabetic, conf as f32)
        }
    } else {
        (StatisticalClass::Unknown, 0.42)
    };

    StatisticalFingerprint {
        length,
        letter_count: l as usize,
        ioc,
        entropy,
        chi_squared,
        letter_frequencies,
        kasiski,
        kasiski_key_length_hint,
        friedman_k,
        friedman_key_length,
        suggested_key_length,
        char_classes,
        all_uppercase_letters,
        contains_digits_or_symbols,
        bigram_ioc,
        caesar_best_chi_squared,
        caesar_best_shift,
        suggested,
        confidence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn letters_of(text: &str) -> Vec<u8> {
        text.bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .map(|b| b.to_ascii_uppercase() - b'A')
            .collect()
    }

    #[test]
    fn ioc_english_vs_random() {
        let english = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.";
        let fp = statistical_fingerprint(english);
        assert!(
            fp.ioc > 0.058 && fp.ioc < 0.085,
            "English IoC out of range: {}",
            fp.ioc
        );
        // IoC formula sanity check on a small hand-computed example:
        // "AABB": counts 2,2, N=4 -> (2 + 2) / (4*3) = 4/12 = 0.3333
        let fp_small = statistical_fingerprint("AABB");
        assert!((fp_small.ioc - (1.0 / 3.0)).abs() < 1e-9);

        // Random letters: IoC near 0.0385.
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut random_text = String::new();
        for _ in 0..4000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let c = b'A' + ((state >> 33) % 26) as u8;
            random_text.push(c as char);
        }
        let fp_rand = statistical_fingerprint(&random_text);
        assert!(
            fp_rand.ioc > 0.034 && fp_rand.ioc < 0.043,
            "random IoC {}",
            fp_rand.ioc
        );
    }

    #[test]
    fn kasiski_recovers_vigenere_key_length() {
        let plain = "The difference between a wrong answer and a right answer is that the right answer is often much harder to find and requires careful thought about the problem at hand. When we study classical ciphers we learn that frequency analysis breaks simple substitution while polyalphabetic ciphers require determining the key length first. The Kasiski examination looks for repeated sequences in the ciphertext and measures the distances between them because repeated plaintext words encrypted with the same part of the key produce repeated ciphertext.";
        let key = "LEMON";
        // Proper Vigenere encryption over letters only.
        let letters: Vec<u8> = plain
            .bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .map(|b| b.to_ascii_uppercase() - b'A')
            .collect();
        let kb = key.as_bytes();
        let cipher: String = letters
            .iter()
            .enumerate()
            .map(|(i, &c)| (b'A' + (c + (kb[i % kb.len()] - b'A')) % 26) as char)
            .collect();
        let _ = cipher;
        let fp = statistical_fingerprint(&cipher);
        let lv = letters_of(&cipher);
        let cands = kasiski_candidates(&lv);
        assert!(!cands.is_empty());
        assert!(
            cands.iter().any(|c| c.key_length % 5 == 0),
            "expected a multiple of 5 in Kasiski candidates: {cands:?}"
        );
        assert!(
            fp.suggested_key_length == Some(5),
            "hint should recover 5, got {:?} (kasiski hint {:?}, friedman {:?})",
            fp.suggested_key_length,
            fp.kasiski_key_length_hint,
            fp.friedman_key_length
        );
        let friedman = fp.friedman_key_length.unwrap();
        assert!(friedman > 1.5 && friedman < 15.0, "friedman estimate {friedman}");
        assert_eq!(fp.suggested, StatisticalClass::Polyalphabetic);
        assert!(fp.ioc < 0.056, "vigenere ioc {}", fp.ioc);
    }

    #[test]
    fn caesar_and_substitution_look_monoalphabetic() {
        let plain = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";
        let shift = 7u8;
        let caesar: String = plain
            .chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    let base = if c.is_ascii_uppercase() { b'A' } else { b'a' };
                    (base + (c as u8 - base + shift) % 26) as char
                } else {
                    c
                }
            })
            .collect();
        let fp = statistical_fingerprint(&caesar);
        assert_eq!(fp.suggested, StatisticalClass::Monoalphabetic);
        assert_eq!(fp.caesar_best_shift, shift);
        assert!(fp.confidence >= 0.5);

        // Arbitrary substitution permutation.
        let perm: [u8; 26] = [
            17, 4, 22, 9, 0, 15, 13, 2, 19, 25, 7, 11, 3, 20, 8, 1, 24, 5, 14, 6, 21, 12, 23, 10,
            16, 18,
        ];
        let sub: String = plain
            .chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    let base = if c.is_ascii_uppercase() { b'A' } else { b'a' };
                    (base + perm[(c as u8 - base) as usize]) as char
                } else {
                    c
                }
            })
            .collect();
        let fp_sub = statistical_fingerprint(&sub);
        assert_eq!(fp_sub.suggested, StatisticalClass::Monoalphabetic);
        assert!(fp_sub.chi_squared > 80.0);
    }

    #[test]
    fn plaintext_is_recognised() {
        let plain = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";
        let fp = statistical_fingerprint(plain);
        assert_eq!(fp.suggested, StatisticalClass::Plaintext);
        assert!(fp.ioc >= 0.058);
    }
}
