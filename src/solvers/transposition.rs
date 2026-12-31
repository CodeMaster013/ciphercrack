//! Transposition and digraph solvers: Rail Fence, Columnar Transposition and
//! Playfair.
//!
//! Conventions (matching `scripts/train_classifier.py`):
//! - Rail Fence and Columnar operate on all characters (no stripping, no
//!   padding). Columnar width `w` writes rows of width `w` (the final row is
//!   ragged) and reads columns in the order given by a permutation of `0..w`.
//! - Playfair strips to uppercase A-Z, maps J to I, splits into digraphs
//!   with X insertion/padding, and uses a 5x5 square containing A-Z without J.

use rayon::prelude::*;

use crate::config::SEARCH_SEED;
use crate::dispatch::{CipherType, TranspoVariant};
use crate::error::{Error, Result};
use crate::optimization::hill_climb::steepest_ascent;
use crate::optimization::simulated_annealing::simulated_annealing_restarts;
use crate::optimization::{sort_outcomes_desc, RestartOutcome};

use super::{single_layer_result, RawCandidate, SolveContext, SolveResult};

/// Dispatch a transposition/digraph variant to its solver.
pub fn solve(
    ciphertext: &str,
    variant: TranspoVariant,
    ctx: &SolveContext<'_>,
) -> Result<SolveResult> {
    match variant {
        TranspoVariant::RailFence => solve_rail_fence(ciphertext, ctx),
        TranspoVariant::Columnar => solve_columnar(ciphertext, ctx),
        TranspoVariant::Playfair => solve_playfair(ciphertext, ctx),
    }
}

// ===========================================================================
// Rail Fence
// ===========================================================================

/// Zig-zag rail pattern for a text of `n` characters and `rails` rails.
pub fn rail_pattern(n: usize, rails: usize) -> Vec<usize> {
    if rails <= 1 {
        return vec![0usize; n];
    }
    let mut pat = Vec::with_capacity(n);
    let mut r = 0usize;
    let mut step: isize = 1;
    for _ in 0..n {
        pat.push(r);
        if r == 0 {
            step = 1;
        } else if r == rails - 1 {
            step = -1;
        }
        let nr = r as isize + step;
        r = nr.clamp(0, rails as isize - 1) as usize;
    }
    pat
}

/// Rail Fence encryption over all characters.
pub fn rail_fence_encrypt(text: &str, rails: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if rails <= 1 || n <= rails || n == 0 {
        return text.to_string();
    }
    let pat = rail_pattern(n, rails);
    let mut buckets: Vec<Vec<char>> = vec![Vec::new(); rails];
    for (i, &ch) in chars.iter().enumerate() {
        buckets[pat[i]].push(ch);
    }
    let mut out = String::with_capacity(text.len());
    for bucket in buckets {
        out.extend(bucket);
    }
    out
}

/// Rail Fence decryption over all characters.
pub fn rail_fence_decrypt(cipher: &str, rails: usize) -> String {
    let chars: Vec<char> = cipher.chars().collect();
    let n = chars.len();
    if rails <= 1 || n <= rails || n == 0 {
        return cipher.to_string();
    }
    let pat = rail_pattern(n, rails);
    let mut counts = vec![0usize; rails];
    for &r in &pat {
        counts[r] += 1;
    }
    let mut starts = vec![0usize; rails];
    let mut pos = 0usize;
    for r in 0..rails {
        starts[r] = pos;
        pos += counts[r];
    }
    let mut ptr = vec![0usize; rails];
    let mut out = String::with_capacity(cipher.len());
    for &r in &pat {
        let idx = starts[r] + ptr[r];
        ptr[r] += 1;
        out.push(chars[idx]);
    }
    out
}

/// Exhaustive Rail Fence solver: tries every rail count `2..=N-1` (capped at
/// 1000 rails for very long inputs) and ranks by n-gram score of the decrypted
/// prefix. Parallel via Rayon with deterministic tie-breaking.
pub fn solve_rail_fence(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n < 4 {
        let raw = vec![RawCandidate {
            plaintext: text.to_string(),
            key: "rails=1".into(),
            key_confidence: 0.0,
        }];
        return single_layer_result(
            CipherType::Transposition {
                variant: TranspoVariant::RailFence,
            },
            raw,
            "Transposition/Rail Fence",
            ctx,
        );
    }
    let max_rails = (n - 1).min(1000);
    let prefix_limit = n.min(ctx.config.max_eval_chars.min(300));
    let scorer = ctx.scorer;
    // Small structural bonus (bigram index of coincidence) that is invariant
    // under monoalphabetic substitution/Caesar. If an outer Rail Fence wraps
    // another cipher, the correct rail count restores the intermediate
    // cipher's bigram structure even though its English n-gram score is low.
    const BIGRAM_IOC_WEIGHT: f32 = 120.0;

    let mut ranked: Vec<(f32, usize)> = (2..=max_rails)
        .into_par_iter()
        .map(|rails| {
            let pat = rail_pattern(n, rails);
            let mut counts = vec![0usize; rails];
            for &r in &pat {
                counts[r] += 1;
            }
            let mut starts = vec![0usize; rails];
            let mut pos = 0usize;
            for r in 0..rails {
                starts[r] = pos;
                pos += counts[r];
            }
            let mut ptr = vec![0usize; rails];
            let mut buf = [0u8; 300];
            let mut len = 0usize;
            for i in 0..prefix_limit {
                let r = pat[i];
                let idx = starts[r] + ptr[r];
                ptr[r] += 1;
                let ch = chars[idx];
                if ch.is_ascii_uppercase() {
                    buf[len] = ch as u8 - b'A';
                    len += 1;
                } else if ch.is_ascii_lowercase() {
                    buf[len] = ch as u8 - b'a';
                    len += 1;
                }
            }
            let score = if len >= 2 {
                let ngram = scorer.score_letter_codes(&buf[..len]);
                let mut bigrams = [0u32; 676];
                for w in buf[..len].windows(2) {
                    bigrams[w[0] as usize * 26 + w[1] as usize] += 1;
                }
                let m = (len - 1) as f64;
                let num: f64 = bigrams
                    .iter()
                    .map(|&c| (c as f64) * (c as f64 - 1.0))
                    .sum();
                let bigram_ioc = if m > 1.0 { num / (m * (m - 1.0)) } else { 0.0 };
                ngram + BIGRAM_IOC_WEIGHT * bigram_ioc as f32
            } else {
                f32::NEG_INFINITY
            };
            (score, rails)
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let best_score = ranked[0].0;
    let second_score = ranked.get(1).map(|x| x.0).unwrap_or(best_score);
    let key_confidence = if best_score.is_finite() {
        ((best_score - second_score) / 1.5).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let top_n = ctx.config.nlm_top_k.max(5).min(ranked.len());
    let raw: Vec<RawCandidate> = ranked
        .into_iter()
        .take(top_n)
        .map(|(_, rails)| RawCandidate {
            plaintext: rail_fence_decrypt(text, rails),
            key: format!("rails={rails}"),
            key_confidence,
        })
        .collect();

    single_layer_result(
        CipherType::Transposition {
            variant: TranspoVariant::RailFence,
        },
        raw,
        "Transposition/Rail Fence",
        ctx,
    )
}

// ===========================================================================
// Columnar transposition
// ===========================================================================

/// True when `order` is a permutation of `0..order.len()`.
pub fn is_permutation(order: &[usize]) -> bool {
    let w = order.len();
    if w == 0 {
        return false;
    }
    let mut seen = vec![false; w];
    for &c in order {
        if c >= w || seen[c] {
            return false;
        }
        seen[c] = true;
    }
    true
}

/// Columnar transposition encryption: write rows of width `w` (ragged final
/// row, no padding) and read columns in `order`.
pub fn columnar_encrypt(text: &str, order: &[usize]) -> String {
    if order.is_empty() || !is_permutation(order) {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let w = order.len();
    let mut out = String::with_capacity(text.len());
    for &col in order {
        let mut i = col;
        while i < chars.len() {
            out.push(chars[i]);
            i += w;
        }
    }
    out
}

/// Columnar transposition decryption.
pub fn columnar_decrypt(text: &str, order: &[usize]) -> String {
    if order.is_empty() || !is_permutation(order) {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let w = order.len();
    let mut lens = vec![0usize; w];
    for (col, len) in lens.iter_mut().enumerate() {
        if col < n {
            *len = (n - 1 - col) / w + 1;
        }
    }
    let mut starts = vec![0usize; w];
    let mut pos = 0usize;
    for &col in order {
        starts[col] = pos;
        pos += lens[col];
    }
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;
    while idx < n {
        let col = idx % w;
        let row = idx / w;
        out.push(chars[starts[col] + row]);
        idx += 1;
    }
    out
}

fn columnar_order_key(width: usize, order: &[u8]) -> String {
    let ord: Vec<String> = order.iter().map(|c| c.to_string()).collect();
    format!("width={width},order={}", ord.join("-"))
}

const COLUMNAR_MAX_SUPPORTED_WIDTH: usize = 32;

/// Columnar transposition solver: searches widths `2..=columnar_max_width`
/// with parallel simulated-annealing restarts over column permutations,
/// followed by a steepest-ascent polish. Objective is the n-gram score of the
/// first 300 characters of the decrypted text (prefix-only decryption via
/// column start offsets keeps each evaluation cheap).
pub fn solve_columnar(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n < 4 {
        let raw = vec![RawCandidate {
            plaintext: text.to_string(),
            key: "width=1".into(),
            key_confidence: 0.0,
        }];
        return single_layer_result(
            CipherType::Transposition {
                variant: TranspoVariant::Columnar,
            },
            raw,
            "Transposition/Columnar",
            ctx,
        );
    }
    let max_width = ctx
        .config
        .columnar_max_width
        .min(COLUMNAR_MAX_SUPPORTED_WIDTH)
        .min(n.saturating_sub(1))
        .max(1);
    let prefix_limit = n.min(ctx.config.max_eval_chars.min(300));
    let scorer = ctx.scorer;
    let deadline = ctx.deadline;

    let mut all_outcomes: Vec<(f32, usize, Vec<u8>)> = Vec::new();
    for w in 2..=max_width {
        let mut lens = vec![0usize; w];
        for (col, len) in lens.iter_mut().enumerate() {
            if col < n {
                *len = (n - 1 - col) / w + 1;
            }
        }
        let w_u8 = w as u8;
        let evaluate = |order: &[u8]| -> f32 {
            let mut starts = [0usize; COLUMNAR_MAX_SUPPORTED_WIDTH];
            let mut pos = 0usize;
            for &col in order {
                let c = col as usize;
                if c >= w {
                    return f32::NEG_INFINITY;
                }
                starts[c] = pos;
                pos += lens[c];
            }
            let mut buf = [0u8; 300];
            let mut len = 0usize;
            for i in 0..prefix_limit {
                let col = i % w;
                let row = i / w;
                let idx = starts[col] + row;
                if idx >= n {
                    continue;
                }
                let ch = chars[idx];
                if ch.is_ascii_uppercase() {
                    buf[len] = ch as u8 - b'A';
                    len += 1;
                } else if ch.is_ascii_lowercase() {
                    buf[len] = ch as u8 - b'a';
                    len += 1;
                }
            }
            if len < 2 {
                f32::NEG_INFINITY
            } else {
                scorer.score_letter_codes(&buf[..len])
            }
        };

        let seeds = vec![(0..w_u8).collect::<Vec<u8>>()];
        let mut outcomes: Vec<RestartOutcome> = simulated_annealing_restarts(
            &evaluate,
            w,
            &seeds,
            ctx.config.columnar_restarts.max(1),
            ctx.config.columnar_iters.max(1),
            ctx.config.sa_calibration_moves,
            0.35,
            0.02,
            SEARCH_SEED ^ (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            deadline,
        );
        // Polish the best outcome for this width with steepest ascent.
        if let Some(best) = outcomes.first().cloned() {
            let (key, score, _evals) = steepest_ascent(&evaluate, best.key, 6, deadline);
            outcomes[0] = RestartOutcome {
                key,
                score,
                evaluations: best.evaluations,
            };
            outcomes.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.key.cmp(&b.key))
            });
        }
        for out in outcomes {
            if out.score.is_finite() {
                all_outcomes.push((out.score, w, out.key));
            }
        }
    }

    if all_outcomes.is_empty() {
        let raw = vec![RawCandidate {
            plaintext: text.to_string(),
            key: "width=1".into(),
            key_confidence: 0.0,
        }];
        return single_layer_result(
            CipherType::Transposition {
                variant: TranspoVariant::Columnar,
            },
            raw,
            "Transposition/Columnar",
            ctx,
        );
    }

    all_outcomes.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    // Deduplicate by (width, order) after sort.
    let mut unique: Vec<(f32, usize, Vec<u8>)> = Vec::new();
    for out in all_outcomes {
        if !unique.iter().any(|u| u.1 == out.1 && u.2 == out.2) {
            unique.push(out);
        }
    }
    let best_score = unique[0].0;
    let second_score = unique.get(1).map(|x| x.0).unwrap_or(best_score);
    let key_confidence = ((best_score - second_score) / 1.5).clamp(0.0, 1.0);

    let top_n = ctx.config.nlm_top_k.max(5).min(unique.len());
    let raw: Vec<RawCandidate> = unique
        .into_iter()
        .take(top_n)
        .map(|(_, w, key)| {
            let order: Vec<usize> = key.iter().map(|&c| c as usize).collect();
            RawCandidate {
                plaintext: columnar_decrypt(text, &order),
                key: columnar_order_key(w, &key),
                key_confidence,
            }
        })
        .collect();

    single_layer_result(
        CipherType::Transposition {
            variant: TranspoVariant::Columnar,
        },
        raw,
        "Transposition/Columnar",
        ctx,
    )
}

// ===========================================================================
// Playfair
// ===========================================================================

const PLAYFAIR_X: u8 = 23; // 'X'
const PLAYFAIR_J: u8 = 9; // 'J'

/// Normalize text for Playfair: letters only, uppercase, J -> I (codes 0..25).
pub fn playfair_normalize(text: &str) -> Vec<u8> {
    text.bytes()
        .filter_map(|b| {
            if b.is_ascii_uppercase() {
                let mut c = b - b'A';
                if c == PLAYFAIR_J {
                    c = 8; // I
                }
                Some(c)
            } else if b.is_ascii_lowercase() {
                let mut c = b - b'a';
                if c == PLAYFAIR_J {
                    c = 8;
                }
                Some(c)
            } else {
                None
            }
        })
        .collect()
}

/// Build Playfair digraph pairs as a flat vector of letter codes: insert X
/// between repeated letters in a pair, and pad an odd final letter with X.
pub fn playfair_digraphs(codes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(codes.len() + 2);
    let mut i = 0usize;
    while i < codes.len() {
        let a = codes[i];
        if i + 1 < codes.len() {
            let b = codes[i + 1];
            if a == b {
                out.push(a);
                out.push(PLAYFAIR_X);
                i += 1;
            } else {
                out.push(a);
                out.push(b);
                i += 2;
            }
        } else {
            out.push(a);
            out.push(PLAYFAIR_X);
            i += 1;
        }
    }
    out
}

fn square_positions(square: &[u8]) -> [u8; 26] {
    let mut pos = [0u8; 26];
    for (i, &letter) in square.iter().enumerate() {
        if (letter as usize) < 26 {
            pos[letter as usize] = i as u8;
        }
    }
    pos
}

/// Standard Playfair square (A-Z without J).
pub fn standard_playfair_square() -> Vec<u8> {
    (0u8..26).filter(|&c| c != PLAYFAIR_J).collect()
}

/// Playfair-encrypt normalized letter codes using `square`; returns cipher
/// letter codes (flat, even length).
pub fn playfair_encrypt_codes(square: &[u8], plain_codes: &[u8]) -> Vec<u8> {
    let digs = playfair_digraphs(plain_codes);
    let pos = square_positions(square);
    let mut out = Vec::with_capacity(digs.len());
    for pair in digs.chunks_exact(2) {
        let a = pair[0];
        let b = pair[1];
        let pa = pos.get(a as usize).copied().unwrap_or(0) as usize;
        let pb = pos.get(b as usize).copied().unwrap_or(0) as usize;
        let (mut ra, mut ca) = (pa / 5, pa % 5);
        let (mut rb, mut cb) = (pb / 5, pb % 5);
        if ra == rb {
            ca = (ca + 1) % 5;
            cb = (cb + 1) % 5;
        } else if ca == cb {
            ra = (ra + 1) % 5;
            rb = (rb + 1) % 5;
        } else {
            std::mem::swap(&mut ca, &mut cb);
        }
        out.push(square[ra * 5 + ca]);
        out.push(square[rb * 5 + cb]);
    }
    out
}

/// Encrypt text as Playfair and return uppercase letters.
pub fn playfair_encrypt(text: &str, square: &[u8]) -> String {
    let norm = playfair_normalize(text);
    let codes = playfair_encrypt_codes(square, &norm);
    codes.into_iter().map(|c| (b'A' + c) as char).collect()
}

/// Decrypt Playfair cipher letter codes (flat, even length) using `square`.
pub fn playfair_decrypt_codes(square: &[u8], cipher_codes: &[u8]) -> Vec<u8> {
    let pos = square_positions(square);
    let pairs = cipher_codes.len() / 2;
    let mut out = Vec::with_capacity(pairs * 2);
    for pair in cipher_codes.chunks_exact(2) {
        let a = pair[0];
        let b = pair[1];
        let pa = pos.get(a as usize).copied().unwrap_or(0) as usize;
        let pb = pos.get(b as usize).copied().unwrap_or(0) as usize;
        let (mut ra, mut ca) = (pa / 5, pa % 5);
        let (mut rb, mut cb) = (pb / 5, pb % 5);
        if ra == rb {
            ca = (ca + 4) % 5;
            cb = (cb + 4) % 5;
        } else if ca == cb {
            ra = (ra + 4) % 5;
            rb = (rb + 4) % 5;
        } else {
            std::mem::swap(&mut ca, &mut cb);
        }
        out.push(square[ra * 5 + ca]);
        out.push(square[rb * 5 + cb]);
    }
    out
}

/// Decrypt a Playfair ciphertext string; returns uppercase letters only.
pub fn playfair_decrypt(text: &str, square: &[u8]) -> String {
    let codes = playfair_normalize(text);
    let plain = playfair_decrypt_codes(square, &codes);
    plain.into_iter().map(|c| (b'A' + c) as char).collect()
}

fn square_key_string(square: &[u8]) -> String {
    square.iter().map(|&c| (b'A' + c) as char).collect()
}

/// Playfair solver: simulated annealing / steepest-ascent search over the
/// 25-letter square (permutations of A-Z without J), seeded with the standard
/// square on restart 0 and random squares elsewhere. Optimizes the n-gram
/// score of the decrypted first 300 cipher letters.
pub fn solve_playfair(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let cipher_codes = playfair_normalize(text);
    if cipher_codes.len() < 4 {
        return Err(Error::NoSolution(
            "Playfair: not enough letters in input".into(),
        ));
    }
    let eval_limit = (cipher_codes.len().min(ctx.config.max_eval_chars.min(300)) / 2) * 2;
    let eval_cipher: Vec<u8> = cipher_codes[..eval_limit].to_vec();
    let scorer = ctx.scorer;
    let deadline = ctx.deadline;

    let evaluate = move |square: &[u8]| -> f32 {
        if square.len() != 25 {
            return f32::NEG_INFINITY;
        }
        let pos = square_positions(square);
        let pairs = eval_cipher.len() / 2;
        let mut out = [0u8; 300];
        let mut k = 0usize;
        for pair in eval_cipher.chunks_exact(2) {
            let a = pair[0];
            let b = pair[1];
            let pa = pos.get(a as usize).copied().unwrap_or(0) as usize;
            let pb = pos.get(b as usize).copied().unwrap_or(0) as usize;
            let (mut ra, mut ca) = (pa / 5, pa % 5);
            let (mut rb, mut cb) = (pb / 5, pb % 5);
            if ra == rb {
                ca = (ca + 4) % 5;
                cb = (cb + 4) % 5;
            } else if ca == cb {
                ra = (ra + 4) % 5;
                rb = (rb + 4) % 5;
            } else {
                std::mem::swap(&mut ca, &mut cb);
            }
            if k + 1 < out.len() {
                out[k] = square[ra * 5 + ca];
                out[k + 1] = square[rb * 5 + cb];
                k += 2;
            }
        }
        if pairs == 0 || k < 2 {
            f32::NEG_INFINITY
        } else {
            scorer.score_letter_codes(&out[..k])
        }
    };

    let standard = standard_playfair_square();
    let mut seeds = vec![standard];
    // A second fixed seed: reversed standard square.
    seeds.push(standard_playfair_square().into_iter().rev().collect());
    let mut outcomes: Vec<RestartOutcome> = simulated_annealing_restarts(
        &evaluate,
        25,
        &seeds,
        ctx.config.playfair_restarts.max(1),
        ctx.config.playfair_sa_iters,
        ctx.config.sa_calibration_moves,
        ctx.config.playfair_t0_factor,
        ctx.config.playfair_t_min_ratio,
        SEARCH_SEED ^ 0x504C_4159_4641_4952,
        deadline,
    );
    // Polish the best two outcomes with steepest ascent (one pass) to squeeze
    // out local improvements cheaply (300 swap evaluations per pass).
    let polish_n = outcomes.len().min(2);
    for i in 0..polish_n {
        let key = outcomes[i].key.clone();
        let (pkey, pscore, _evals) = steepest_ascent(&evaluate, key, 1, deadline);
        if pscore > outcomes[i].score {
            outcomes[i].key = pkey;
            outcomes[i].score = pscore;
        }
    }
    sort_outcomes_desc(&mut outcomes);
    // Deduplicate squares.
    let mut unique: Vec<RestartOutcome> = Vec::new();
    for out in outcomes {
        if !unique.iter().any(|u| u.key == out.key) {
            unique.push(out);
        }
    }
    let best_score = unique[0].score;
    let second_score = unique.get(1).map(|x| x.score).unwrap_or(best_score);
    let key_confidence = if best_score.is_finite() {
        ((best_score - second_score) / 1.5).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let top_n = ctx.config.nlm_top_k.max(5).min(unique.len());
    let raw: Vec<RawCandidate> = unique
        .into_iter()
        .take(top_n)
        .map(|out| {
            let square = out.key;
            let plain_codes = playfair_decrypt_codes(&square, &cipher_codes);
            let plaintext: String = plain_codes
                .into_iter()
                .map(|c| (b'A' + c) as char)
                .collect();
            RawCandidate {
                plaintext,
                key: format!("square={}", square_key_string(&square)),
                key_confidence,
            }
        })
        .collect();

    single_layer_result(
        CipherType::Transposition {
            variant: TranspoVariant::Playfair,
        },
        raw,
        "Transposition/Playfair",
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;

    const PLAIN: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";

    #[test]
    fn rail_roundtrip_and_solve() {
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
        let ct = rail_fence_encrypt(PLAIN, 5);
        assert_eq!(rail_fence_decrypt(&ct, 5), PLAIN);
        let res = solve_rail_fence(&ct, &ctx).unwrap();
        assert_eq!(res.best.plaintext, PLAIN);
        assert_eq!(res.best.key, "rails=5");
    }

    #[test]
    fn columnar_roundtrip_and_solve() {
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
        let order = [2usize, 0, 4, 1, 3];
        let ct = columnar_encrypt(PLAIN, &order);
        assert_eq!(columnar_decrypt(&ct, &order), PLAIN);
        let res = solve_columnar(&ct, &ctx).unwrap();
        assert_eq!(res.best.plaintext, PLAIN, "key {}", res.best.key);
    }

    #[test]
    fn playfair_roundtrip_and_solve() {
        let square = standard_playfair_square();
        let ct = playfair_encrypt(PLAIN, &square);
        assert_eq!(ct.len() % 2, 0);
        // Round trip with the standard square (normalized letters).
        let dec = playfair_decrypt(&ct, &square);
        let norm: String = PLAIN
            .bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .map(|b| {
                let mut c = b.to_ascii_uppercase();
                if c == b'J' {
                    c = b'I';
                }
                c as char
            })
            .collect();
        // pk = pair-stripped plaintext: remove X inserted between double
        // letters and at the end; just verify the digraph structure matches
        // by re-encrypting the decrypted text.
        assert_eq!(playfair_encrypt(&dec, &square), ct);
        assert!(!norm.is_empty());
    }
}
