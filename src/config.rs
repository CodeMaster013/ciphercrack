//! Central configuration: thresholds, model/data locations and performance knobs.
//!
//! Everything here is deterministic: there are no environment-dependent or
//! time-dependent values except the emergency wall-clock guards, which only
//! fire if the deterministic iteration budgets are somehow exceeded.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Embedded asset paths (used with include_bytes! / include_str! at compile time)
// ---------------------------------------------------------------------------

pub const CLASSIFIER_MODEL_PATH: &str = "models/cipher_classifier.onnx";
pub const CHAR_LM_MODEL_PATH: &str = "models/char_lm.onnx";
pub const QUADGRAM_TABLE_PATH: &str = "data/quadgrams.bin";
pub const QUINTGRAM_TABLE_PATH: &str = "data/quintgrams.bin";
pub const QUADGRAM_TEXT_PATH: &str = "data/english_quadgrams.txt";

// ---------------------------------------------------------------------------
// Fixed model / feature dimensions
// ---------------------------------------------------------------------------

/// Dimensionality of the cipher classifier feature vector.
pub const FEATURE_DIM: usize = 48;

/// Classifier classes (order must match `scripts/train_classifier.py`).
pub const CLASSIFIER_CLASSES: [&str; 10] = [
    "Plaintext",
    "Caesar",
    "Affine",
    "Substitution",
    "Vigenere",
    "RailFence",
    "Columnar",
    "Playfair",
    "Hill",
    "Xor",
];

/// NLM vocabulary size: 26 letters + space + other + BOS/pad.
pub const NLM_VOCAB_SIZE: usize = 29;
/// NLM context window (characters of history fed to the model).
pub const NLM_CONTEXT_LEN: usize = 6;
/// NLM BOS / padding token id.
pub const NLM_BOS_ID: usize = 28;

// ---------------------------------------------------------------------------
// Fingerprinting thresholds
// ---------------------------------------------------------------------------

/// Inputs shorter than this skip the ML classifier path (accuracy is too low).
pub const ML_MIN_CHARS: usize = 100;
/// Minimum classifier softmax confidence to trust the ML label over statistics.
pub const ML_CONFIDENCE_THRESHOLD: f32 = 0.75;
/// If both statistical and ML confidences are below this, fingerprinting fails
/// with the raw statistical features (stopping rule).
pub const MIN_FINGERPRINT_CONFIDENCE: f32 = 0.5;

/// Number of Kasiski offsets returned.
pub const KASISKI_TOP_K: usize = 5;
/// Maximum number of letters analysed by the Kasiski scan (keeps it O(1) fast).
pub const KASISKI_MAX_LETTERS: usize = 600;

/// Quality (0..1) above which a decrypted candidate is considered plain English.
pub const PLAINTEXT_QUALITY_THRESHOLD: f32 = 0.80;
/// Quality below which a result is flagged low-confidence.
pub const LOW_CONFIDENCE_QUALITY_THRESHOLD: f32 = 0.30;
/// If raw text quality is above this it is reported as already plaintext.
pub const RAW_PLAINTEXT_QUALITY_THRESHOLD: f32 = 0.85;

// ---------------------------------------------------------------------------
// Search configuration
// ---------------------------------------------------------------------------

/// Deterministic master seed for all optimization searches.
pub const SEARCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Static English letter frequencies (A..Z), used for chi-squared and seeds.
pub const ENGLISH_LETTER_FREQ: [f64; 26] = [
    0.08167, 0.01492, 0.02782, 0.04253, 0.12702, 0.02228, 0.02015, 0.06094, 0.06966, 0.00153,
    0.00772, 0.04025, 0.02406, 0.06749, 0.07507, 0.01929, 0.00095, 0.05987, 0.06327, 0.09056,
    0.02758, 0.00978, 0.02360, 0.00150, 0.01974, 0.00074,
];

/// English letters ordered by frequency (used for frequency-seeded keys).
pub const ETAOIN: [u8; 26] = [
    4, 19, 0, 14, 8, 13, 18, 7, 17, 3, 11, 2, 20, 12, 22, 5, 6, 24, 15, 1, 25, 21, 10, 9, 23, 16,
];

/// Tunable knobs for the solver pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    /// Skip the ONNX classifier and NLM verifier (statistical path only).
    pub no_ml: bool,
    /// Override the adaptive n-gram order (must be 4 or 5).
    pub ngram_order_override: Option<u8>,
    /// Intra-op threads for the tiny classifier model.
    pub classifier_intra_threads: usize,
    /// Intra-op threads for the NLM verifier.
    pub nlm_intra_threads: usize,
    /// Multiply n-gram score by the text's Shannon entropy (AZdecrypt-style).
    pub use_entropy_term: bool,

    /// Number of top candidates sent to the NLM verifier.
    pub nlm_top_k: usize,

    /// Number of ciphertext chars evaluated per optimization move (substitution /
    /// Playfair / transposition). Keeps per-move cost constant for long inputs.
    pub max_eval_chars: usize,

    // --- substitution ---------------
    pub substitution_restarts: usize,
    pub substitution_sa_iters: usize,
    pub substitution_hc_passes: usize,
    /// Final temperature as a fraction of the calibrated initial temperature.
    pub substitution_t_min_ratio: f64,
    /// t0 = factor × mean worsening loss over random calibration moves.
    pub substitution_t0_factor: f64,

    // --- playfair -------------------
    pub playfair_restarts: usize,
    pub playfair_sa_iters: usize,
    pub playfair_hc_passes: usize,
    pub playfair_t_min_ratio: f64,
    pub playfair_t0_factor: f64,

    // --- columnar -------------------
    pub columnar_max_width: usize,
    pub columnar_restarts: usize,
    pub columnar_iters: usize,

    // --- polyalphabetic -------------
    pub poly_max_key_length: usize,
    pub poly_refine_candidates: usize,

    // --- brute force pruning --------
    /// Prefix (in letters) used to rank the full Hill key space before rescoring.
    pub hill_prune_prefix_chars: usize,
    /// Number of prefix-best Hill keys rescored on the full text.
    pub hill_keep_top: usize,

    // --- calibration ----------------
    pub sa_calibration_moves: usize,

    // --- stopping-rule guards (seconds) ---
    pub single_layer_seconds: f64,
    pub composite_seconds: f64,

    // --- composite policy -----------
    pub composite_try_below_confidence: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            no_ml: false,
            ngram_order_override: None,
            classifier_intra_threads: 1,
            nlm_intra_threads: 1,
            use_entropy_term: false,
            nlm_top_k: 5,
            max_eval_chars: 300,

            substitution_restarts: 16,
            substitution_sa_iters: 7_000,
            substitution_hc_passes: 8,
            substitution_t_min_ratio: 0.02,
            substitution_t0_factor: 0.35,

            playfair_restarts: 14,
            playfair_sa_iters: 9_000,
            playfair_hc_passes: 8,
            playfair_t_min_ratio: 0.02,
            playfair_t0_factor: 0.35,

            columnar_max_width: 12,
            columnar_restarts: 8,
            columnar_iters: 1_500,

            poly_max_key_length: 24,
            poly_refine_candidates: 4,

            hill_prune_prefix_chars: 600,
            hill_keep_top: 64,

            sa_calibration_moves: 400,

            single_layer_seconds: 4.5,
            composite_seconds: 28.0,
            composite_try_below_confidence: 0.80,
        }
    }
}
