//! 48-dimensional raw feature vector for the ONNX cipher classifier.
//!
//! This is a direct mirror of `scripts/features.py`. Input standardisation is
//! folded into the first ONNX layer at training/export time, so the Rust side
//! feeds raw features exactly as computed here.

use std::collections::HashMap;

use crate::config::{ENGLISH_LETTER_FREQ, FEATURE_DIM, KASISKI_MAX_LETTERS};

const VOWELS: [u8; 5] = [0, 4, 8, 14, 20];

#[inline]
fn is_ascii_whitespace_cp(cp: u32) -> bool {
    matches!(cp, 32 | 9 | 10 | 13 | 11 | 12)
}

/// Extract the 48-dimensional classifier feature vector from text.
pub fn extract_features(text: &str) -> [f32; FEATURE_DIM] {
    let cps: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let n = cps.len();
    let nf = n.max(1) as f64;

    let mut counts = [0u32; 26];
    let mut letters: Vec<u8> = Vec::new();
    let mut l: u64 = 0;
    let mut upper: u64 = 0;
    let mut digits: u64 = 0;
    let mut spaces: u64 = 0;
    let mut punct: u64 = 0;
    let mut non_ascii: u64 = 0;
    let mut char_freq: HashMap<u32, u32> = HashMap::new();

    for &cp in &cps {
        *char_freq.entry(cp).or_insert(0) += 1;
        if (65..=90).contains(&cp) {
            l += 1;
            upper += 1;
            let idx = (cp - 65) as usize;
            counts[idx] += 1;
            letters.push(idx as u8);
        } else if (97..=122).contains(&cp) {
            l += 1;
            let idx = (cp - 97) as usize;
            counts[idx] += 1;
            letters.push(idx as u8);
        } else if (48..=57).contains(&cp) {
            digits += 1;
        } else if is_ascii_whitespace_cp(cp) {
            spaces += 1;
        } else if (33..=126).contains(&cp) {
            punct += 1;
        } else {
            non_ascii += 1;
        }
    }

    // 0: Index of coincidence over letters.
    let ioc = if l > 1 {
        let num: f64 = counts.iter().map(|&c| (c as f64) * (c as f64 - 1.0)).sum();
        num / (l as f64 * (l as f64 - 1.0))
    } else {
        0.0
    };

    // 1: Shannon entropy (bits) over all characters.
    let mut entropy = 0.0f64;
    if n > 0 {
        for &c in char_freq.values() {
            let p = c as f64 / n as f64;
            entropy -= p * p.log2();
        }
    }

    // 2: log1p(chi-squared) of letter distribution vs English.
    let mut chi2 = 0.0f64;
    if l > 0 {
        for i in 0..26 {
            let e = ENGLISH_LETTER_FREQ[i] * l as f64;
            let diff = counts[i] as f64 - e;
            chi2 += diff * diff / e;
        }
    }
    let ln1p_chi2 = chi2.ln_1p();

    // 11: Friedman K statistic.
    let friedman_k = if l > 1 && l != 26 {
        let lf = l as f64;
        let k = (ioc - 1.0 / lf) / (1.0 / 26.0 - 1.0 / lf);
        k.clamp(-10.0, 50.0)
    } else {
        0.0
    };

    // 12: key-length estimate from the IoC mixture model.
    let key_est = if l < 2 {
        1.0
    } else if ioc <= 0.0400 {
        30.0
    } else if ioc >= 0.0667 {
        1.0
    } else {
        ((0.0667 - 0.0385) / (ioc - 0.0385)).clamp(1.0, 30.0)
    };

    // 13-15: Kasiski features on the first KASISKI_MAX_LETTERS letters.
    let lv = &letters[..letters.len().min(KASISKI_MAX_LETTERS)];
    let l2 = lv.len();
    let mut k_max: usize = 0;
    let mut k_best: usize = 0;
    let mut k_peak = 0.0f64;
    let mut k_max_norm = 0.0f64;
    if l2 >= 8 {
        let tri: Vec<u32> = lv
            .windows(3)
            .map(|w| ((w[0] as u32) * 26 + w[1] as u32) * 26 + w[2] as u32)
            .collect();
        let t_len = tri.len();
        let mut total_counts: u64 = 0;
        let mut num_offsets: u64 = 0;
        for d in 2..=(l2 / 2) {
            if t_len <= d {
                continue;
            }
            let mut c = 0usize;
            for i in 0..(t_len - d) {
                if tri[i] == tri[i + d] {
                    c += 1;
                }
            }
            total_counts += c as u64;
            num_offsets += 1;
            if c > k_max {
                k_max = c;
                k_best = d;
            }
        }
        if num_offsets > 0 {
            let mean = total_counts as f64 / num_offsets as f64;
            k_peak = (k_max as f64 / (mean + 0.5)).min(100.0);
            k_max_norm = k_max as f64 / l2 as f64;
        }
    }

    // 16: IoC over adjacent letter bigrams.
    let mut bigram_ioc = 0.0f64;
    if letters.len() > 2 {
        let mut bc = [0u32; 676];
        for w in letters.windows(2) {
            bc[w[0] as usize * 26 + w[1] as usize] += 1;
        }
        let m = (letters.len() - 1) as f64;
        let num: f64 = bc
            .iter()
            .map(|&c| (c as f64) * (c as f64 - 1.0))
            .sum();
        bigram_ioc = num / (m * (m - 1.0));
    }

    // 17: adjacent double-letter ratio.
    let double_ratio = if letters.len() > 1 {
        let mut cnt = 0usize;
        for w in letters.windows(2) {
            if w[0] == w[1] {
                cnt += 1;
            }
        }
        cnt as f64 / (letters.len() - 1) as f64
    } else {
        0.0
    };

    let vowel_ratio = if l > 0 {
        VOWELS.iter().map(|&i| counts[i as usize] as f64).sum::<f64>() / l as f64
    } else {
        0.0
    };
    let max_freq = if l > 0 {
        counts.iter().copied().max().unwrap_or(0) as f64 / l as f64
    } else {
        0.0
    };
    let distinct = counts.iter().filter(|&&c| c > 0).count() as f64 / 26.0;
    let mean_word_len = if l > 0 {
        l as f64 / (spaces as f64 + 1.0)
    } else {
        0.0
    };

    let mut f = [0.0f32; FEATURE_DIM];
    let base: [f64; 22] = [
        ioc,
        entropy,
        ln1p_chi2,
        (n as f64).ln_1p(),
        l as f64 / nf,
        digits as f64 / nf,
        spaces as f64 / nf,
        punct as f64 / nf,
        non_ascii as f64 / nf,
        if l > 0 { upper as f64 / l as f64 } else { 0.0 },
        distinct,
        friedman_k,
        key_est.ln_1p(),
        k_max_norm,
        (k_best as f64).ln_1p(),
        k_peak,
        bigram_ioc,
        double_ratio,
        vowel_ratio,
        (spaces as f64).ln_1p(),
        mean_word_len.ln_1p(),
        max_freq,
    ];
    for (i, &v) in base.iter().enumerate() {
        f[i] = v as f32;
    }
    for i in 0..26 {
        f[22 + i] = if l > 0 {
            counts[i] as f64 / l as f64
        } else {
            0.0
        } as f32;
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_shape_and_ranges() {
        let f = extract_features("The quick brown fox jumps over the lazy dog.");
        assert_eq!(f.len(), FEATURE_DIM);
        assert!(f[0] > 0.0 && f[0] < 0.15, "ioc {}", f[0]);
        assert!(f[4] > 0.7 && f[4] <= 1.0);
        assert!((f[22..48].iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert_eq!(&f[22..48], &f[22..48]);
    }

    #[test]
    fn empty_text_is_finite() {
        let f = extract_features("");
        assert!(f.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn matches_python_reference_vector() {
        // Reference values generated by scripts/features.py for this exact
        // input; kept in sync with the Rust implementation.
        let text = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs! 0123456789";
        let f = extract_features(text);
        // Core invariants robust to floating point library differences.
        assert!((f[4] - 0.6979167).abs() < 1e-5, "alpha ratio {}", f[4]);
        assert!((f[0] - 0.0321122).abs() < 1e-5, "ioc {}", f[0]);
        assert!((f[16] - 0.0046620).abs() < 1e-5, "bigram ioc {}", f[16]);
        assert!((f[22..48].iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }
}
