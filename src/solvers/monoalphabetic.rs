//! Monoalphabetic solvers: Caesar, affine, and general substitution.
//!
//! Conventions (matching `scripts/train_classifier.py`):
//! - Encryption maps letters only, preserving case and leaving non-letters
//!   untouched.
//! - Caesar: `c = (p + shift) mod 26`.
//! - Affine: `c = (a * p + b) mod 26`, `gcd(a, 26) = 1`.
//! - Substitution: arbitrary permutation of A..Z.

use rayon::prelude::*;

use crate::config::{ETAOIN, SEARCH_SEED};
use crate::dispatch::{CipherType, MonoVariant};
use crate::error::{Error, Result};
use crate::optimization::hill_climb::{hill_climb, hill_climb_restarts, steepest_ascent};
use crate::optimization::simulated_annealing::simulated_annealing_restarts;
use crate::optimization::{sort_outcomes_desc, stream_rng, RestartOutcome};

use super::{
    letter_codes, letter_codes_window, map_letters_preserve_case, single_layer_result,
    RawCandidate, SolveContext, SolveResult,
};

const AFFINE_A: [u8; 12] = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25];

/// Multiplicative inverse of `a` modulo 26 (assumes gcd(a, 26) == 1).
fn mod_inverse_26(a: u8) -> u8 {
    for inv in 0..26u8 {
        if (a as u16 * inv as u16) % 26 == 1 {
            return inv;
        }
    }
    0
}

/// Dispatch a monoalphabetic variant to its solver.
pub fn solve(ciphertext: &str, variant: MonoVariant, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    match variant {
        MonoVariant::Caesar => solve_caesar(ciphertext, ctx),
        MonoVariant::Affine => solve_affine(ciphertext, ctx),
        MonoVariant::Substitution => solve_substitution(ciphertext, ctx),
    }
}

fn mapping_for_caesar_decrypt(shift: u8) -> [u8; 26] {
    let mut map = [0u8; 26];
    for (c, slot) in map.iter_mut().enumerate() {
        *slot = ((c + 26 - (shift as usize % 26)) % 26) as u8;
    }
    map
}

fn mapping_for_affine_decrypt(a: u8, b: u8) -> [u8; 26] {
    let a_inv = mod_inverse_26(a) as i32;
    let mut map = [0u8; 26];
    for c in 0..26i32 {
        let p = (a_inv * (c - b as i32)).rem_euclid(26);
        map[c as usize] = p as u8;
    }
    map
}

/// Exhaustive Caesar solver over all 26 shifts (parallel, deterministic).
pub fn solve_caesar(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let codes = letter_codes_window(text, ctx.config.max_eval_chars);
    if codes.is_empty() {
        return Err(Error::NoSolution("Caesar: no letters in input".into()));
    }
    let scorer = ctx.scorer;
    let n = codes.len().min(300);

    let mut ranked: Vec<(f32, u8)> = (0u8..26)
        .into_par_iter()
        .map(|shift| {
            let map = mapping_for_caesar_decrypt(shift);
            let mut buf = [0u8; 300];
            for i in 0..n {
                let c = codes[i] as usize;
                buf[i] = if c < 26 { map[c] } else { 0 };
            }
            (scorer.score_letter_codes(&buf[..n]), shift)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let best_score = ranked[0].0;
    let second_score = ranked.get(1).map(|x| x.0).unwrap_or(best_score);
    let key_confidence = ((best_score - second_score) / 1.5).clamp(0.0, 1.0);

    let top_n = ctx.config.nlm_top_k.max(5).min(ranked.len());
    let raw: Vec<RawCandidate> = ranked
        .into_iter()
        .take(top_n)
        .map(|(_, shift)| {
            let map = mapping_for_caesar_decrypt(shift);
            RawCandidate {
                plaintext: map_letters_preserve_case(text, &map),
                key: format!("shift={shift}"),
                key_confidence,
            }
        })
        .collect();

    single_layer_result(
        CipherType::Monoalphabetic {
            variant: MonoVariant::Caesar,
        },
        raw,
        "Monoalphabetic/Caesar",
        ctx,
    )
}

/// Exhaustive affine solver over all 312 valid `(a, b)` keys (parallel).
pub fn solve_affine(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let codes = letter_codes_window(text, ctx.config.max_eval_chars);
    if codes.is_empty() {
        return Err(Error::NoSolution("Affine: no letters in input".into()));
    }
    let scorer = ctx.scorer;
    let n = codes.len().min(300);

    let keys: Vec<(u8, u8)> = AFFINE_A
        .iter()
        .flat_map(|&a| (0u8..26).map(move |b| (a, b)))
        .collect();
    let mut ranked: Vec<(f32, u8, u8)> = keys
        .par_iter()
        .map(|&(a, b)| {
            let inv = mod_inverse_26(a) as i32;
            let mut buf = [0u8; 300];
            for i in 0..n {
                let c = codes[i] as i32;
                let p = (inv * (c - b as i32)).rem_euclid(26) as u8;
                buf[i] = p;
            }
            (scorer.score_letter_codes(&buf[..n]), a, b)
        })
        .collect();
    ranked.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    let best_score = ranked[0].0;
    let second_score = ranked.get(1).map(|x| x.0).unwrap_or(best_score);
    let key_confidence = ((best_score - second_score) / 1.5).clamp(0.0, 1.0);

    let top_n = ctx.config.nlm_top_k.max(5).min(ranked.len());
    let raw: Vec<RawCandidate> = ranked
        .into_iter()
        .take(top_n)
        .map(|(_, a, b)| {
            let map = mapping_for_affine_decrypt(a, b);
            RawCandidate {
                plaintext: map_letters_preserve_case(text, &map),
                key: format!("a={a},b={b}"),
                key_confidence,
            }
        })
        .collect();

    single_layer_result(
        CipherType::Monoalphabetic {
            variant: MonoVariant::Affine,
        },
        raw,
        "Monoalphabetic/Affine",
        ctx,
    )
}

/// Frequency-seeded substitution key: most frequent ciphertext letters map
/// to ETAOIN in order. Ties are broken by letter index (deterministic).
pub fn frequency_seed_key(text: &str) -> Vec<u8> {
    let codes = letter_codes(text);
    let mut counts = [0u32; 26];
    for &c in &codes {
        counts[c as usize] += 1;
    }
    let mut order: Vec<usize> = (0..26).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
    let mut key = vec![0u8; 26];
    for (rank, &cipher_letter) in order.iter().enumerate() {
        key[cipher_letter] = ETAOIN[rank];
    }
    key
}

/// General monoalphabetic substitution solver combining simulated annealing
/// and hill climbing over 26-letter permutations.
///
/// Restart 0 starts from the ETAOIN frequency-seeded key; remaining restarts
/// start from random permutations. Candidate optimization scores only the
/// first `max_eval_chars` characters (default 300) for speed; final scoring,
/// NLM verification and decryption use the full text.
pub fn solve_substitution(text: &str, ctx: &SolveContext<'_>) -> Result<SolveResult> {
    let codes = letter_codes_window(text, ctx.config.max_eval_chars);
    if codes.len() < 2 {
        return Err(Error::NoSolution(
            "Substitution: not enough letters in input".into(),
        ));
    }
    let scorer = ctx.scorer;
    let eval_n = codes.len().min(300);
    let eval_codes: Vec<u8> = codes[..eval_n].to_vec();
    let evaluate = move |key: &[u8]| -> f32 {
        let mut buf = [0u8; 300];
        for i in 0..eval_n {
            let c = eval_codes[i] as usize;
            buf[i] = if c < key.len() { key[c] } else { 0 };
        }
        scorer.score_letter_codes(&buf[..eval_n])
    };

    let seed_key = frequency_seed_key(text);
    let seeds = vec![seed_key.clone()];
    let deadline = ctx.deadline;
    let base_seed = SEARCH_SEED;

    // Simulated annealing restarts (parallel).
    let mut outcomes: Vec<RestartOutcome> = simulated_annealing_restarts(
        &evaluate,
        26,
        &seeds,
        ctx.config.substitution_restarts.max(1),
        ctx.config.substitution_sa_iters,
        ctx.config.sa_calibration_moves,
        ctx.config.substitution_t0_factor,
        ctx.config.substitution_t_min_ratio,
        base_seed,
        deadline,
    );

    // Hill-climbing restarts (parallel), first seeded with ETAOIN key.
    let hc_restarts = 4usize.min(ctx.config.substitution_restarts.max(1));
    if hc_restarts > 0 {
        let hc = hill_climb_restarts(
            &evaluate,
            26,
            std::slice::from_ref(&seed_key),
            hc_restarts,
            (ctx.config.substitution_sa_iters / 3).max(500),
            200,
            ctx.config.substitution_hc_passes,
            base_seed ^ 0x4843_4C49_4D42_0001,
            deadline,
        );
        outcomes.extend(hc);
    }

    // Deduplicate by key, keep best outcomes.
    sort_outcomes_desc(&mut outcomes);
    let mut unique: Vec<RestartOutcome> = Vec::new();
    for out in outcomes {
        if !unique.iter().any(|u| u.key == out.key) {
            unique.push(out);
        }
        if unique.len() >= 6 {
            break;
        }
    }

    // Steepest-ascent polish on the best few outcomes.
    let polished: Vec<RestartOutcome> = unique
        .into_par_iter()
        .take(3)
        .map(|out| {
            let (key, score, evals) =
                steepest_ascent(&evaluate, out.key, ctx.config.substitution_hc_passes, deadline);
            RestartOutcome {
                key,
                score,
                evaluations: evals + out.evaluations,
            }
        })
        .collect();
    let mut outcomes = polished;
    sort_outcomes_desc(&mut outcomes);

    // Deduplicate again after polishing.
    let mut final_outcomes: Vec<RestartOutcome> = Vec::new();
    for out in outcomes {
        if !final_outcomes.iter().any(|u| u.key == out.key) {
            final_outcomes.push(out);
        }
    }
    if final_outcomes.is_empty() {
        return Err(Error::NoSolution("Substitution: search produced no outcomes".into()));
    }

    let best_prefix_score = final_outcomes[0].score;
    let best_quality = scorer.quality(best_prefix_score).clamp(0.0, 1.0);
    let top_n = ctx.config.nlm_top_k.max(5).min(final_outcomes.len());
    let raw: Vec<RawCandidate> = final_outcomes
        .into_iter()
        .take(top_n)
        .map(|out| {
            let mut mapping = [0u8; 26];
            mapping.copy_from_slice(&out.key[..26]);
            let key_str: String = mapping.iter().map(|&p| (b'A' + p) as char).collect();
            RawCandidate {
                plaintext: map_letters_preserve_case(text, &mapping),
                key: format!("key={key_str}"),
                key_confidence: if out.score >= best_prefix_score - 0.05 {
                    best_quality
                } else {
                    scorer.quality(out.score).clamp(0.0, 1.0)
                },
            }
        })
        .collect();

    single_layer_result(
        CipherType::Monoalphabetic {
            variant: MonoVariant::Substitution,
        },
        raw,
        "Monoalphabetic/Substitution",
        ctx,
    )
}

/// Convenience: run one stochastic hill climb from the frequency seed
/// (used in tests and as a building block).
pub fn hill_climb_from_seed(text: &str, ctx: &SolveContext<'_>, iters: usize) -> Vec<u8> {
    let codes = letter_codes_window(text, ctx.config.max_eval_chars);
    let eval_n = codes.len().min(300);
    let scorer = ctx.scorer;
    let evaluate = move |key: &[u8]| -> f32 {
        let mut buf = [0u8; 300];
        for i in 0..eval_n {
            buf[i] = key[codes[i] as usize];
        }
        scorer.score_letter_codes(&buf[..eval_n])
    };
    let seed = frequency_seed_key(text);
    let mut rng = stream_rng(SEARCH_SEED, 0xDEAD);
    let (key, _score, _evals) = hill_climb(&evaluate, seed, iters, 200, &mut rng, None);
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;

    fn ctx_holder() -> (AdaptiveScorer<'static>, Config) {
        let t = table(4).unwrap();
        (AdaptiveScorer::new(t, false), Config::default())
    }

    fn caesar(text: &str, shift: u8) -> String {
        let mut map = [0u8; 26];
        for p in 0..26u8 {
            map[p as usize] = (p + shift) % 26;
        }
        map_letters_preserve_case(text, &map)
    }

    const PLAIN: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";

    #[test]
    fn caesar_recovers_shift() {
        let (scorer, config) = ctx_holder();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        for shift in [1u8, 3, 7, 11, 13, 25] {
            let ct = caesar(PLAIN, shift);
            let res = solve_caesar(&ct, &ctx).unwrap();
            assert_eq!(res.best.plaintext, PLAIN, "shift {shift}");
            assert_eq!(res.best.key, format!("shift={shift}"));
            assert!(res.best.confidence > 0.8, "confidence {}", res.best.confidence);
        }
    }

    #[test]
    fn affine_recovers_key() {
        let (scorer, config) = ctx_holder();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        let a = 5u8;
        let b = 8u8;
        let mut enc = [0u8; 26];
        for p in 0..26u8 {
            enc[p as usize] = (a * p + b) % 26;
        }
        let ct = map_letters_preserve_case(PLAIN, &enc);
        let res = solve_affine(&ct, &ctx).unwrap();
        assert_eq!(res.best.plaintext, PLAIN);
        assert_eq!(res.best.key, format!("a={a},b={b}"));
    }

    #[test]
    fn substitution_recovers_frequency_seed_and_sa() {
        use crate::config::PLAINTEXT_QUALITY_THRESHOLD;
        let (scorer, config) = ctx_holder();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        // A non-trivial fixed permutation (encryption plain -> cipher).
        let enc: [u8; 26] = [
            17, 4, 22, 9, 0, 15, 13, 2, 19, 25, 7, 11, 3, 20, 8, 1, 24, 5, 14, 6, 21, 12, 23, 10,
            16, 18,
        ];
        let ct = map_letters_preserve_case(PLAIN, &enc);
        assert!(!ct.starts_with("It is"));
        let res = solve_substitution(&ct, &ctx).unwrap();
        let res_plain: String = res
            .best
            .plaintext
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .collect::<String>()
            .to_ascii_lowercase();
        let want: String = PLAIN
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .collect::<String>()
            .to_ascii_lowercase();
        assert_eq!(res_plain, want, "best key {}", res.best.key);
        assert!(res.best.ngram_quality > PLAINTEXT_QUALITY_THRESHOLD);
        assert!(!res.low_confidence);
    }
}
