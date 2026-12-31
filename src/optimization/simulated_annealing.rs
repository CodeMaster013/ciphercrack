//! Simulated annealing over keys/permutations with Metropolis acceptance,
//! exponential cooling and automatic temperature calibration.
//!
//! Temperature calibration follows the `homophone` approach used in classical
//! substitution solvers: before the main run, try a number of random swaps
//! from the starting key, measure the mean score loss of the worsening moves,
//! and set `t0 = factor × mean_loss` (default factor 0.35).
//!
//! The geometric cooling factor is `exp(ln(t_min / t0) / total_iterations)`,
//! so the temperature reaches `t_min` after exactly `total_iterations` steps.

use std::time::Instant;

use rand::Rng;
use rayon::prelude::*;

use super::{deadline_hit, random_permutation, sort_outcomes_desc, stream_rng, RestartOutcome};

/// Calibrate the initial temperature by sampling random swaps.
///
/// Returns `(t0, t_min)` where `t0 = factor * mean_worsening_loss` and
/// `t_min = t0 * t_min_ratio`. If no worsening move is observed (unlikely for
/// a non-trivial objective), falls back to `0.05 * |score|` scaled by factor.
pub fn calibrate_temperatures<F>(
    evaluate: &F,
    initial_key: &[u8],
    moves: usize,
    t0_factor: f64,
    t_min_ratio: f64,
    rng: &mut impl Rng,
) -> (f64, f64)
where
    F: Fn(&[u8]) -> f32,
{
    let dim = initial_key.len();
    let mut key = initial_key.to_vec();
    let mut score = evaluate(&key) as f64;
    let mut total_loss = 0.0f64;
    let mut loss_count = 0usize;
    let mut total_abs_delta = 0.0f64;
    let mut move_count = 0usize;
    if dim >= 2 {
        for _ in 0..moves {
            let i = rng.gen_range(0..dim);
            let mut j = rng.gen_range(0..dim);
            if i == j {
                j = (j + 1) % dim;
            }
            key.swap(i, j);
            let new_score = evaluate(&key) as f64;
            let delta = new_score - score;
            total_abs_delta += delta.abs();
            move_count += 1;
            if delta < 0.0 {
                total_loss += -delta;
                loss_count += 1;
                key.swap(i, j); // revert worsening move
            } else {
                score = new_score; // keep improving move
            }
        }
    }
    let mean_loss = if loss_count > 0 {
        total_loss / loss_count as f64
    } else if move_count > 0 && total_abs_delta > 0.0 {
        total_abs_delta / move_count as f64
    } else {
        0.05
    };
    let t0 = (t0_factor * mean_loss).max(1e-6);
    let t_min = (t0 * t_min_ratio.clamp(1e-4, 0.9)).max(1e-9);
    (t0, t_min)
}

/// Simulated annealing from a single starting key.
///
/// Proposes a swap of two random positions, accepts improving moves and
/// worsening moves with probability `exp(delta / T)`, and cools geometrically
/// from `t0` to `t_min` over `total_iters` iterations.
pub fn simulated_annealing<F>(
    evaluate: &F,
    initial_key: Vec<u8>,
    t0: f64,
    t_min: f64,
    total_iters: usize,
    rng: &mut impl Rng,
    deadline: Option<Instant>,
) -> (Vec<u8>, f32, usize)
where
    F: Fn(&[u8]) -> f32,
{
    let dim = initial_key.len();
    let mut current = initial_key;
    let mut current_score = evaluate(&current);
    let mut best = current.clone();
    let mut best_score = current_score;
    let mut evals = 1usize;
    if dim < 2 || total_iters == 0 {
        return (best, best_score, evals);
    }
    let mut temp = t0.max(t_min);
    let cooling_factor = if total_iters > 0 && t0 > t_min && t0 > 0.0 && t_min > 0.0 {
        ((t_min / t0).ln() / total_iters as f64).exp()
    } else {
        1.0
    };
    for iter in 0..total_iters {
        if iter % 128 == 0 && deadline_hit(deadline) {
            break;
        }
        let i = rng.gen_range(0..dim);
        let mut j = rng.gen_range(0..dim);
        if i == j {
            j = (j + 1) % dim;
        }
        current.swap(i, j);
        let new_score = evaluate(&current);
        evals += 1;
        let delta = new_score - current_score;
        let accept = if delta > 0.0 {
            true
        } else {
            let exponent = delta as f64 / temp;
            exponent.exp() > rng.gen::<f64>()
        };
        if accept {
            current_score = new_score;
            if new_score > best_score {
                best_score = new_score;
                best = current.clone();
            }
        } else {
            current.swap(i, j);
        }
        temp *= cooling_factor;
    }
    (best, best_score, evals)
}

/// Run `restarts` independent simulated-annealing restarts in parallel via
/// Rayon. Each restart calibrates its own temperature from its starting key
/// (calibration RNG stream `2*r`) and anneals with RNG stream `2*r + 1`.
///
/// Returns outcomes sorted best-first (ties by key).
#[allow(clippy::too_many_arguments)]
pub fn simulated_annealing_restarts<F>(
    evaluate: &F,
    dim: usize,
    seeds: &[Vec<u8>],
    restarts: usize,
    total_iters: usize,
    calibration_moves: usize,
    t0_factor: f64,
    t_min_ratio: f64,
    base_seed: u64,
    deadline: Option<Instant>,
) -> Vec<RestartOutcome>
where
    F: Fn(&[u8]) -> f32 + Sync,
{
    let mut outcomes: Vec<RestartOutcome> = (0..restarts)
        .into_par_iter()
        .map(|r| {
            let mut init_rng = stream_rng(base_seed, (r as u64) * 2);
            let start = if let Some(s) = seeds.get(r) {
                s.clone()
            } else {
                random_permutation(dim, &mut init_rng)
            };
            let mut cal_rng = stream_rng(base_seed, (r as u64) * 2 + 1);
            let (t0, t_min) = calibrate_temperatures(
                evaluate,
                &start,
                calibration_moves,
                t0_factor,
                t_min_ratio,
                &mut cal_rng,
            );
            let mut anneal_rng = stream_rng(base_seed, 1_000_003 + r as u64);
            let (key, score, evals) = simulated_annealing(
                evaluate,
                start,
                t0,
                t_min,
                total_iters,
                &mut anneal_rng,
                deadline,
            );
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
    fn calibration_is_positive_and_ordered() {
        let target: Vec<u8> = (0..12).collect();
        let evaluate = |key: &[u8]| -> f32 {
            let mut s = 0.0f32;
            for i in 0..key.len() {
                s -= (key[i] as f32 - target[i] as f32).abs();
            }
            s
        };
        let start = vec![11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
        let mut rng = stream_rng(1, 0);
        let (t0, t_min) = calibrate_temperatures(&evaluate, &start, 400, 0.35, 0.02, &mut rng);
        assert!(t0 > 0.0);
        assert!(t_min < t0);
    }

    #[test]
    fn annealing_improves_reversed_key() {
        // Linear assignment-like objective maximised by the identity permutation.
        let evaluate = |key: &[u8]| -> f32 {
            let mut s = 0.0f32;
            for (i, &k) in key.iter().enumerate() {
                s -= (k as f32 - i as f32).abs();
            }
            s
        };
        let start: Vec<u8> = (0..12).rev().collect();
        let mut rng = stream_rng(5, 0);
        let (_, score, _) = simulated_annealing(&evaluate, start, 5.0, 0.05, 4000, &mut rng, None);
        assert!(score > -10.0, "score {score}");
    }

    #[test]
    fn parallel_restarts_are_deterministic() {
        let evaluate = |key: &[u8]| -> f32 {
            -(key.iter().enumerate().map(|(i, &k)| ((k as i32 - i as i32).abs()) as f32).sum::<f32>())
        };
        let a = simulated_annealing_restarts(&evaluate, 10, &[], 4, 500, 50, 0.35, 0.02, 42, None);
        let b = simulated_annealing_restarts(&evaluate, 10, &[], 4, 500, 50, 0.35, 0.02, 42, None);
        assert_eq!(a, b);
    }
}
