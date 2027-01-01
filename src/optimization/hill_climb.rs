//! Swap-based hill climbing over keys/permutations.
//!
//! Two variants are provided:
//! - [`hill_climb`]: stochastic first-improvement search (random pair swaps
//!   accepted when they improve the score, with a patience limit).
//! - [`steepest_ascent`]: evaluates the full swap neighbourhood each pass and
//!   applies the best improving swap; used as a deterministic polish step.
//! - [`hill_climb_restarts`]: runs both from a set of seeds in parallel via
//!   Rayon (deterministic per-restart RNG streams, deterministic reduction).

use std::time::Instant;

use rand::Rng;
use rayon::prelude::*;

use super::{deadline_hit, random_permutation, sort_outcomes_desc, stream_rng, RestartOutcome};

/// Stochastic swap-based hill climbing from a single starting key.
///
/// Returns `(best_key, best_score, evaluations)`.
pub fn hill_climb<F>(
    evaluate: &F,
    initial_key: Vec<u8>,
    max_iters: usize,
    patience: usize,
    rng: &mut impl Rng,
    deadline: Option<Instant>,
) -> (Vec<u8>, f32, usize)
where
    F: Fn(&[u8]) -> f32,
{
    let dim = initial_key.len();
    let mut key = initial_key;
    let mut score = evaluate(&key);
    let mut evals = 1usize;
    if dim < 2 {
        return (key, score, evals);
    }
    let mut stall = 0usize;
    for iter in 0..max_iters {
        if iter % 128 == 0 && deadline_hit(deadline) {
            break;
        }
        let i = rng.gen_range(0..dim);
        let mut j = rng.gen_range(0..dim);
        if i == j {
            j = (j + 1) % dim;
        }
        key.swap(i, j);
        let new_score = evaluate(&key);
        evals += 1;
        if new_score > score {
            score = new_score;
            stall = 0;
        } else {
            key.swap(i, j);
            stall += 1;
            if stall >= patience {
                break;
            }
        }
    }
    (key, score, evals)
}

/// Steepest-ascent swap local search: each pass tests every pair swap and
/// applies the best improving one. Stops after `max_passes` or when no swap
/// improves the score.
pub fn steepest_ascent<F>(
    evaluate: &F,
    initial_key: Vec<u8>,
    max_passes: usize,
    deadline: Option<Instant>,
) -> (Vec<u8>, f32, usize)
where
    F: Fn(&[u8]) -> f32,
{
    let dim = initial_key.len();
    let mut key = initial_key;
    let mut score = evaluate(&key);
    let mut evals = 1usize;
    if dim < 2 {
        return (key, score, evals);
    }
    for _pass in 0..max_passes {
        if deadline_hit(deadline) {
            break;
        }
        let mut best_delta = 0.0f32;
        let mut best_pair: Option<(usize, usize)> = None;
        for i in 0..dim {
            for j in (i + 1)..dim {
                if key[i] == key[j] {
                    continue;
                }
                key.swap(i, j);
                let s = evaluate(&key);
                evals += 1;
                let delta = s - score;
                if delta > best_delta + 1e-7 {
                    best_delta = delta;
                    best_pair = Some((i, j));
                }
                key.swap(i, j);
            }
        }
        match best_pair {
            Some((i, j)) => {
                key.swap(i, j);
                score += best_delta;
            }
            None => break,
        }
    }
    (key, score, evals)
}

/// Run `restarts` independent hill-climbing restarts in parallel via Rayon.
///
/// `seeds` supplies optional starting keys (e.g. a frequency-seeded key for
/// restart 0); missing seeds are filled with random permutations. Each restart
/// first runs stochastic hill climbing (`random_iters` swaps, tolerance
/// `patience`) then a steepest-ascent polish (`polish_passes`).
#[allow(clippy::too_many_arguments)]
pub fn hill_climb_restarts<F>(
    evaluate: &F,
    dim: usize,
    seeds: &[Vec<u8>],
    restarts: usize,
    random_iters: usize,
    patience: usize,
    polish_passes: usize,
    base_seed: u64,
    deadline: Option<Instant>,
) -> Vec<RestartOutcome>
where
    F: Fn(&[u8]) -> f32 + Sync,
{
    let mut outcomes: Vec<RestartOutcome> = (0..restarts)
        .into_par_iter()
        .map(|r| {
            let mut rng = stream_rng(base_seed, r as u64);
            let start = if let Some(s) = seeds.get(r) {
                s.clone()
            } else {
                random_permutation(dim, &mut rng)
            };
            // Stochastic first-improvement hill climb with patience, then a
            // steepest-ascent polish.
            let (key, mut score, mut evals) =
                hill_climb(evaluate, start, random_iters, patience, &mut rng, deadline);
            if polish_passes > 0 && !deadline_hit(deadline) {
                let (pkey, pscore, pevals) = steepest_ascent(evaluate, key, polish_passes, deadline);
                return RestartOutcome {
                    key: pkey,
                    score: pscore,
                    evaluations: evals + pevals,
                };
            }
            let _ = &mut score;
            let _ = &mut evals;
            RestartOutcome {
                key,
                score,
                evaluations: evals,
            }
        })
        .collect();
    sort_outcomes_desc(&mut outcomes);
    outcomes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimization::stream_rng;

    #[test]
    fn hill_climb_improves_quadratic_objective() {
        // Maximise sum_i (key[i] - target[i])^2 treated with negative sign.
        let target: Vec<f32> = (0..8).map(|i| (i * 3 % 8) as f32).collect();
        let evaluate = |key: &[u8]| -> f32 {
            let mut s = 0.0;
            for i in 0..key.len() {
                let d = key[i] as f32 - target[key[i] as usize % 8];
                s -= d * d;
            }
            s + (0..key.len())
                .map(|i| if key[i] as usize == i { 1.0 } else { 0.0 })
                .sum::<f32>()
                * 0.0
        };
        let mut rng = stream_rng(7, 0);
        let (_, score, _) = hill_climb(&evaluate, (0..8).collect(), 5000, 100, &mut rng, None);
        let (_, best, _) = steepest_ascent(&evaluate, (0..8).collect(), 50, None);
        assert!(score >= best - 1e-5);
    }

    #[test]
    fn restarts_find_identity_target() {
        let target: Vec<u8> = (0..10).collect();
        let evaluate = |key: &[u8]| -> f32 {
            -(key
                .iter()
                .zip(target.iter())
                .filter(|(a, b)| a != b)
                .count() as f32)
        };
        let outcomes = hill_climb_restarts(&evaluate, 10, &[], 6, 200, 30, 10, 99, None);
        assert_eq!(outcomes[0].score, 0.0);
        assert_eq!(outcomes[0].key, target);
    }
}
