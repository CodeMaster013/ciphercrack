//! Shared search infrastructure: deterministic RNG streams, permutation
//! helpers and result types used by hill climbing and simulated annealing.
//!
//! All search state is owned by the individual restart closures; restarts run
//! in parallel through Rayon and are reduced deterministically (sorted by
//! score, then lexicographically by key).

pub mod hill_climb;
pub mod simulated_annealing;

use std::time::Instant;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::config::SEARCH_SEED;

/// One completed restart of a permutation/key search.
#[derive(Debug, Clone, PartialEq)]
pub struct RestartOutcome {
    pub key: Vec<u8>,
    pub score: f32,
    /// Number of objective evaluations performed.
    pub evaluations: usize,
}

/// Deterministically derive an RNG stream for `(seed, stream)`.
pub fn stream_rng(seed: u64, stream: u64) -> StdRng {
    let mut z = seed ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    StdRng::seed_from_u64(z)
}

/// The crate-wide deterministic base seed.
pub fn base_seed() -> u64 {
    SEARCH_SEED
}

/// Random permutation of `0..n`.
pub fn random_permutation(n: usize, rng: &mut impl rand::Rng) -> Vec<u8> {
    let mut p: Vec<u8> = (0..n as u8).collect();
    p.shuffle(rng);
    p
}

/// True when the wall-clock deadline (if any) has passed.
#[inline]
pub fn deadline_hit(deadline: Option<Instant>) -> bool {
    match deadline {
        Some(d) => Instant::now() >= d,
        None => false,
    }
}

/// Deterministic reduction of restart outcomes: best score first, ties broken
/// by lexicographically smaller key.
pub fn sort_outcomes_desc(outcomes: &mut [RestartOutcome]) {
    outcomes.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.key.cmp(&b.key))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_streams_are_deterministic_and_distinct() {
        let mut a = stream_rng(42, 0);
        let mut b = stream_rng(42, 0);
        let mut c = stream_rng(42, 1);
        let pa = random_permutation(26, &mut a);
        let pb = random_permutation(26, &mut b);
        let pc = random_permutation(26, &mut c);
        assert_eq!(pa, pb);
        assert_ne!(pa, pc);
    }
}
