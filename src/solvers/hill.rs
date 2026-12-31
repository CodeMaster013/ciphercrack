//! Hill cipher solver (2x2 matrix over Z_26).
//!
//! Convention (matching `scripts/train_classifier.py`):
//! - Plaintext is stripped to uppercase ASCII letters (no J -> I merge) and
//!   padded with `X` to an even length.
//! - Encryption splits into pairs `(x, y)` and computes
//!   `c1 = a*x + b*y`, `c2 = c*x + d*y` (mod 26) for an invertible matrix
//!   `[[a, b], [c, d]]` (`gcd(a*d - b*c, 26) == 1`).
//!
//! The solver enumerates all invertible 2x2 matrices (≈157k) in parallel,
//! ranks them by the n-gram score of the decrypted prefix, and rescores the
//! top candidates on the full text.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::dispatch::CipherType;
use crate::error::{Error, Result};

use super::{single_layer_result, RawCandidate, SolveContext, SolveResult};

const X_CODE: u8 = 23; // 'X'

fn mod_inverse_table() -> &'static [u8; 26] {
    static TABLE: OnceLock<[u8; 26]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut inv = [0u8; 26];
        for a in 1..26u8 {
            for b in 1..26u8 {
                if (a as u16 * b as u16) % 26 == 1 {
                    inv[a as usize] = b;
                    break;
                }
            }
        }
        inv
    })
}

/// Extract uppercase letter codes (no J -> I merge); Hill ciphertext is
/// normally letters-only, but non-letters are ignored.
pub fn hill_normalize(text: &str) -> Vec<u8> {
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

/// Encrypt plaintext as 2x2 Hill cipher, returning uppercase letters.
pub fn hill_encrypt(text: &str, a: u8, b: u8, c: u8, d: u8) -> String {
    let mut codes = hill_normalize(text);
    if codes.len() % 2 == 1 {
        codes.push(X_CODE);
    }
    let mut out = String::with_capacity(codes.len());
    for pair in codes.chunks_exact(2) {
        let x = pair[0] as i32;
        let y = pair[1] as i32;
        let c1 = ((a as i32 * x + b as i32 * y) % 26 + 26) % 26;
        let c2 = ((c as i32 * x + d as i32 * y) % 26 + 26) % 26;
        out.push((b'A' + c1 as u8) as char);
        out.push((b'A' + c2 as u8) as char);
    }
    out
}

/// Decrypt letter codes (padded to even length) with the inverse of
/// `[[a, b], [c, d]]`, returning plaintext letter codes.
pub fn hill_decrypt_codes(codes: &[u8], a: u8, b: u8, c: u8, d: u8) -> Vec<u8> {
    let det = ((a as i32 * d as i32 - b as i32 * c as i32) % 26 + 26) % 26;
    let inv_det = mod_inverse_table()[det as usize] as i32;
    let (ai, bi, ci, di) = (a as i32, b as i32, c as i32, d as i32);
    let mut out = Vec::with_capacity(codes.len() + (codes.len() % 2));
    let mut idx = 0usize;
    while idx < codes.len() {
        let x = codes[idx] as i32;
        let y = if idx + 1 < codes.len() {
            codes[idx + 1] as i32
        } else {
            X_CODE as i32
        };
        let p1 = (inv_det * (di * x - bi * y)).rem_euclid(26);
        let p2 = (inv_det * (-ci * x + ai * y)).rem_euclid(26);
        out.push(p1 as u8);
        out.push(p2 as u8);
        idx += 2;
    }
    out
}

/// Decrypt a Hill ciphertext string; returns uppercase letters only.
pub fn hill_decrypt(text: &str, a: u8, b: u8, c: u8, d: u8) -> String {
    let codes = hill_normalize(text);
    hill_decrypt_codes(&codes, a, b, c, d)
        .into_iter()
        .map(|c| (b'A' + c) as char)
        .collect()
}

struct Matrix {
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    inv_det: u8,
}

fn invertible_matrices() -> &'static [Matrix] {
    static MATRICES: OnceLock<Vec<Matrix>> = OnceLock::new();
    MATRICES.get_or_init(|| {
        let inv = mod_inverse_table();
        let mut mats = Vec::with_capacity(160_000);
        for a in 0..26u8 {
            for b in 0..26u8 {
                for c in 0..26u8 {
                    for d in 0..26u8 {
                        let det = ((a as i32 * d as i32 - b as i32 * c as i32) % 26 + 26) % 26;
                        if det % 2 == 1 && det % 13 != 0 {
                            mats.push(Matrix {
                                a,
                                b,
                                c,
                                d,
                                inv_det: inv[det as usize],
                            });
                        }
                    }
                }
            }
        }
        mats
    })
}

/// Exhaustive parallel Hill solver over all invertible 2x2 matrices.
pub fn solve(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let codes = hill_normalize(text);
    if codes.is_empty() {
        return Err(Error::NoSolution("Hill: no letters in input".into()));
    }
    let scorer = ctx.scorer;
    let prefix_cap = ctx.config.hill_prune_prefix_chars.max(2).min(1200);
    let prefix_n = codes.len().min(prefix_cap);
    let prefix_n = if prefix_n % 2 == 1 {
        if prefix_n + 1 <= codes.len() {
            prefix_n + 1
        } else {
            prefix_n - 1
        }
    } else {
        prefix_n
    };
    let prefix_n = prefix_n.max(0);

    // Evaluate every matrix on the prefix.
    let scored: Vec<(f32, usize)> = invertible_matrices()
        .par_iter()
        .enumerate()
        .map(|(idx, m)| {
            let (ai, bi, ci, di, invd) = (
                m.a as i32,
                m.b as i32,
                m.c as i32,
                m.d as i32,
                m.inv_det as i32,
            );
            let mut buf = Vec::with_capacity(prefix_n + 1);
            let mut i = 0usize;
            while i < prefix_n {
                let x = codes[i] as i32;
                let y = if i + 1 < prefix_n {
                    codes[i + 1] as i32
                } else {
                    X_CODE as i32
                };
                let p1 = (invd * (di * x - bi * y)).rem_euclid(26);
                let p2 = (invd * (-ci * x + ai * y)).rem_euclid(26);
                buf.push(p1 as u8);
                buf.push(p2 as u8);
                i += 2;
            }
            (scorer.score_letter_codes(&buf), idx)
        })
        .collect();

    let keep = ctx.config.hill_keep_top.max(1).min(scored.len());
    let mut top: Vec<(f32, usize)> = scored;
    top.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    });
    top.truncate(keep);

    // Full rescore of the kept matrices (parallel).
    let mats = invertible_matrices();
    let full: Vec<(f32, usize)> = top
        .par_iter()
        .map(|&(_, idx)| {
            let m = &mats[idx];
            let codes_full = hill_decrypt_codes(
                &codes,
                m.a,
                m.b,
                m.c,
                m.d,
            );
            (scorer.score_letter_codes(&codes_full), idx)
        })
        .collect();
    let mut full = full;
    full.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let mx = &mats[x.1];
                let my = &mats[y.1];
                (mx.a, mx.b, mx.c, mx.d).cmp(&(my.a, my.b, my.c, my.d))
            })
    });
    if full.is_empty() {
        return Err(Error::NoSolution("Hill: no candidates".into()));
    }
    let best_score = full[0].0;
    let second_score = full.get(1).map(|x| x.0).unwrap_or(best_score);
    let key_confidence = ((best_score - second_score) / 1.5).clamp(0.0, 1.0);

    let top_n = ctx.config.nlm_top_k.max(5).min(full.len());
    let raw: Vec<RawCandidate> = full
        .into_iter()
        .take(top_n)
        .map(|(_, idx)| {
            let m = &mats[idx];
            RawCandidate {
                plaintext: hill_decrypt(text, m.a, m.b, m.c, m.d),
                key: format!("matrix={},{},{},{}", m.a, m.b, m.c, m.d),
                key_confidence,
            }
        })
        .collect();

    single_layer_result(CipherType::Hill, raw, "Hill", ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;

    const PLAIN: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";

    #[test]
    fn matrix_roundtrip_and_solve() {
        // a=3,b=3,c=2,d=5 -> det=15-6=9, gcd(9,26)=1 (matches classic example).
        let (a, b, c, d) = (3u8, 3u8, 2u8, 5u8);
        let ct = hill_encrypt(PLAIN, a, b, c, d);
        let dec = hill_decrypt(&ct, a, b, c, d);
        let mut want: String = hill_normalize(PLAIN)
            .into_iter()
            .map(|c| (b'A' + c) as char)
            .collect();
        if want.len() % 2 == 1 {
            want.push('X');
        }
        assert_eq!(dec, want);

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
        let res = solve(&ct, &ctx).unwrap();
        assert_eq!(res.best.key, "matrix=3,3,2,5");
        assert_eq!(res.best.plaintext, dec);
    }
}
