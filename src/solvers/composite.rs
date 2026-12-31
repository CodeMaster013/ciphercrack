//! Composite (multi-layer) cipher peeling.
//!
//! Two entry points:
//! - [`solve`]: explicit `CipherType::Composite { inner }` where `inner` is the
//!   outermost layer. After peeling it, further layers are discovered by
//!   fingerprint-guided search with the remaining depth.
//! - [`search`]: automatic multi-layer search used by the pipeline when a
//!   single-layer solution has low confidence and `--max-depth >= 2`.
//!
//! Search is a deterministic depth-first traversal with a fixed node budget
//! and bounded candidate outputs per layer. Each layer solver is invoked with
//! NLM verification effectively disabled for non-English intermediates (see
//! `finalize_solutions`), so only final plaintexts are sent to the NLM.

use std::time::Instant;

use crate::config::PLAINTEXT_QUALITY_THRESHOLD;
use crate::dispatch::{self, CipherType, MonoVariant, TranspoVariant};
use crate::error::{Error, Result};
use crate::fingerprint::{
    fingerprint, statistical::statistical_fingerprint, FingerprintContext,
};

use super::{
    ascii_printable_ratio, blend_confidence, LayerRecord, Solution, SolveContext, SolveResult,
};

/// Maximum number of layer nodes visited by one composite search.
const MAX_SEARCH_NODES: usize = 64;
/// Maximum distinct fingerprint candidate types tried at one node.
const MAX_TYPES_PER_NODE: usize = 3;
/// Maximum children explored from the first-layer candidate list in explicit
/// composite solving.
const MAX_FIRST_LAYER_CANDIDATES: usize = 3;
/// Minimum printable ratio for recursing into a layer's output.
const MIN_INTERMEDIATE_PRINTABLE: f32 = 0.90;

#[derive(Debug, Clone)]
struct ChainLayer {
    cipher_type: CipherType,
    record: LayerRecord,
}

#[derive(Debug, Clone)]
struct Chain {
    plaintext: String,
    layers: Vec<ChainLayer>,
    ngram_score: f32,
    ngram_quality: f32,
    key_confidence: f32,
}

fn chain_layer_from_solution(cipher_type: &CipherType, sol: &Solution) -> ChainLayer {
    ChainLayer {
        cipher_type: cipher_type.clone(),
        record: LayerRecord {
            cipher: sol.cipher.clone(),
            key: sol.key.clone(),
            key_confidence: sol.key_confidence,
            text_quality: sol.ngram_quality,
        },
    }
}

fn chain_key_confidence(layers: &[ChainLayer]) -> f32 {
    layers
        .iter()
        .map(|l| l.record.key_confidence)
        .fold(1.0f32, f32::min)
}

fn chain_cipher_name(layers: &[ChainLayer]) -> String {
    layers
        .iter()
        .map(|l| l.record.cipher.clone())
        .collect::<Vec<_>>()
        .join(" > ")
}

fn chain_key_string(layers: &[ChainLayer]) -> String {
    layers
        .iter()
        .map(|l| l.record.key.clone())
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Layer solvers consume at most this many of a solver's candidate outputs.
fn max_outputs(ct: &CipherType) -> usize {
    match ct {
        CipherType::Xor => 5,
        CipherType::Polyalphabetic { .. } => 3,
        CipherType::Transposition { variant } => match variant {
            TranspoVariant::RailFence => 3,
            TranspoVariant::Columnar => 2,
            TranspoVariant::Playfair => 2,
        },
        CipherType::Monoalphabetic { variant } => match variant {
            MonoVariant::Caesar => 2,
            MonoVariant::Affine => 2,
            MonoVariant::Substitution => 2,
        },
        CipherType::Hill => 2,
        CipherType::Composite { .. } => 1,
    }
}

/// Expensive search-based solvers are only attempted when they are the
/// fingerprint's primary candidate.
fn is_expensive(ct: &CipherType) -> bool {
    match ct {
        CipherType::Monoalphabetic { variant } => matches!(variant, MonoVariant::Substitution),
        CipherType::Transposition { variant } => {
            matches!(variant, TranspoVariant::Playfair | TranspoVariant::Columnar)
        }
        CipherType::Hill => true,
        CipherType::Polyalphabetic { .. } => false,
        CipherType::Xor => false,
        CipherType::Composite { .. } => false,
    }
}

/// Cheap fallback cipher types for a node whose dual-path fingerprint failed.
fn fallback_types(text: &str) -> Vec<CipherType> {
    let stat = statistical_fingerprint(text);
    match stat.suggested {
        crate::fingerprint::statistical::StatisticalClass::Xor => vec![CipherType::Xor],
        crate::fingerprint::statistical::StatisticalClass::Polyalphabetic => vec![
            CipherType::Polyalphabetic {
                key_length_hint: stat.suggested_key_length,
            },
            CipherType::Monoalphabetic {
                variant: MonoVariant::Caesar,
            },
        ],
        crate::fingerprint::statistical::StatisticalClass::Transposition => vec![
            CipherType::Transposition {
                variant: TranspoVariant::RailFence,
            },
            CipherType::Polyalphabetic {
                key_length_hint: None,
            },
        ],
        crate::fingerprint::statistical::StatisticalClass::Monoalphabetic => vec![
            CipherType::Monoalphabetic {
                variant: MonoVariant::Caesar,
            },
            CipherType::Monoalphabetic {
                variant: MonoVariant::Affine,
            },
            CipherType::Polyalphabetic {
                key_length_hint: None,
            },
        ],
        _ => {
            if ascii_printable_ratio(text) < 0.9 {
                vec![CipherType::Xor]
            } else {
                vec![
                    CipherType::Polyalphabetic {
                        key_length_hint: None,
                    },
                    CipherType::Transposition {
                        variant: TranspoVariant::RailFence,
                    },
                    CipherType::Monoalphabetic {
                        variant: MonoVariant::Caesar,
                    },
                ]
            }
        }
    }
}

fn candidate_types(text: &str, ctx: &SolveContext<'_>) -> Vec<CipherType> {
    let fp_ctx = FingerprintContext {
        classifier: ctx.classifier,
        scorer: ctx.scorer,
    };
    match fingerprint(text, &fp_ctx) {
        Ok(fp) => {
            let mut out: Vec<CipherType> = Vec::new();
            for ct in fp.candidates.into_iter().take(MAX_TYPES_PER_NODE) {
                if !out.contains(&ct) {
                    out.push(ct);
                }
            }
            if out.is_empty() {
                fallback_types(text);
            }
            out
        }
        Err(_) => fallback_types(text),
    }
}

struct SearchState {
    leaves: Vec<Chain>,
    nodes: usize,
    max_nodes: usize,
}

fn push_leaf(ctx: &SolveContext<'_>, state: &mut SearchState, plaintext: String, layers: &[ChainLayer]) {
    let ngram_score = ctx.scorer.score(&plaintext);
    let ngram_quality = ctx.scorer.quality(ngram_score);
    let mut layers = layers.to_vec();
    if let Some(last) = layers.last_mut() {
        last.record.text_quality = ngram_quality;
    }
    let key_confidence = chain_key_confidence(&layers);
    state.leaves.push(Chain {
        plaintext,
        layers,
        ngram_score,
        ngram_quality,
        key_confidence,
    });
}

/// Depth-first composite search.
///
/// `depth_left` is the number of cipher layers that may still be peeled.
/// `prefix` holds layers already peeled (outermost first).
fn dfs(
    ctx: &SolveContext<'_>,
    state: &mut SearchState,
    text: &str,
    depth_left: u8,
    prefix: &mut Vec<ChainLayer>,
) {
    if depth_left == 0 || state.nodes >= state.max_nodes {
        return;
    }
    if let Some(deadline) = ctx.deadline {
        if Instant::now() >= deadline {
            return;
        }
    }
    // If this text is already English, record the chain (when at least one
    // layer has been peeled).
    let text_score = ctx.scorer.score(text);
    let text_quality = ctx.scorer.quality(text_score);
    if text_quality >= PLAINTEXT_QUALITY_THRESHOLD {
        if !prefix.is_empty() {
            push_leaf(ctx, state, text.to_string(), prefix);
        }
        return;
    }
    state.nodes += 1;

    let types = candidate_types(text, ctx);
    let mut found_strong = false;
    for (type_idx, ct) in types.iter().enumerate() {
        if state.nodes >= state.max_nodes {
            break;
        }
        if found_strong {
            break;
        }
        if type_idx > 0 && is_expensive(ct) {
            // Expensive solvers only when they are the primary hypothesis.
            continue;
        }
        let res = match dispatch::solve(text, ct, ctx, depth_left) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let cap = max_outputs(ct).min(res.candidates.len());
        for cand in res.candidates.iter().take(cap) {
            if cand.ngram_quality >= PLAINTEXT_QUALITY_THRESHOLD {
                let layer = chain_layer_from_solution(ct, cand);
                prefix.push(layer);
                push_leaf(ctx, state, cand.plaintext.clone(), prefix);
                prefix.pop();
                if cand.ngram_quality >= 0.88 {
                    found_strong = true;
                }
                continue;
            }
            if depth_left > 1 && cand.plaintext != text {
                if ascii_printable_ratio(&cand.plaintext) < MIN_INTERMEDIATE_PRINTABLE {
                    continue;
                }
                let layer = chain_layer_from_solution(ct, cand);
                prefix.push(layer);
                dfs(ctx, state, &cand.plaintext, depth_left - 1, prefix);
                prefix.pop();
            }
        }
    }
}

/// Score and finalize a set of composite leaf chains.
fn finalize_chains(leaves: Vec<Chain>, ctx: &SolveContext<'_>) -> Option<SolveResult> {
    if leaves.is_empty() {
        return None;
    }
    // Deduplicate by plaintext, keeping the highest key-confidence chain
    // (ties: fewer layers, then lexicographic key string).
    let mut unique: Vec<Chain> = Vec::new();
    for leaf in leaves {
        if let Some(existing) = unique.iter_mut().find(|c| c.plaintext == leaf.plaintext) {
            let better = leaf.key_confidence > existing.key_confidence + 1e-6
                || ((leaf.key_confidence - existing.key_confidence).abs() <= 1e-6
                    && (leaf.layers.len() < existing.layers.len()
                        || (leaf.layers.len() == existing.layers.len()
                            && chain_key_string(&leaf.layers)
                                < chain_key_string(&existing.layers))));
            if better {
                *existing = leaf;
            }
        } else {
            unique.push(leaf);
        }
    }
    // Sort by n-gram quality first (then score, key confidence, key string).
    unique.sort_by(|a, b| {
        b.ngram_quality
            .partial_cmp(&a.ngram_quality)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.ngram_score
                    .partial_cmp(&a.ngram_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.key_confidence
                    .partial_cmp(&a.key_confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| chain_key_string(&a.layers).cmp(&chain_key_string(&b.layers)))
            .then_with(|| a.plaintext.cmp(&b.plaintext))
    });

    // Only evaluate NLM for the top few leaves.
    let top_n = ctx.config.nlm_top_k.max(5).min(unique.len());
    let mut solutions: Vec<(Chain, Solution)> = unique
        .into_iter()
        .enumerate()
        .map(|(i, chain)| {
            let cipher = chain_cipher_name(&chain.layers);
            let key = chain_key_string(&chain.layers);
            let mut nlm_score = None;
            let mut nlm_quality = None;
            if i < top_n {
                if let Some(nlm) = ctx.nlm {
                    if let Ok(s) = nlm.score(&chain.plaintext) {
                        nlm_score = Some(s);
                        nlm_quality = Some(nlm.quality(s));
                    }
                }
            }
            let blend = blend_confidence(chain.ngram_quality, nlm_quality);
            let confidence = blend.min(chain.key_confidence).clamp(0.0, 1.0);
            let low_confidence = chain.ngram_quality
                < crate::config::LOW_CONFIDENCE_QUALITY_THRESHOLD
                || chain.ngram_score < ctx.scorer.low_confidence_score();
            let sol = Solution {
                cipher,
                key,
                plaintext: chain.plaintext.clone(),
                ngram_score: chain.ngram_score,
                ngram_quality: chain.ngram_quality,
                nlm_score,
                nlm_quality,
                confidence,
                key_confidence: chain.key_confidence,
                low_confidence,
            };
            (chain, sol)
        })
        .collect();

    // Order verified top candidates by confidence, then ngram score.
    solutions.sort_by(|a, b| {
        b.1.confidence
            .partial_cmp(&a.1.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.1.ngram_score
                    .partial_cmp(&a.1.ngram_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.1.key.cmp(&b.1.key))
            .then_with(|| a.1.plaintext.cmp(&b.1.plaintext))
    });

    let (best_chain, best_sol) = solutions.first()?.clone();
    let layers: Vec<LayerRecord> = best_chain
        .layers
        .iter()
        .map(|l| l.record.clone())
        .collect();
    let cipher_type = match best_chain.layers.first() {
        Some(first) => CipherType::Composite {
            inner: Box::new(first.cipher_type.clone()),
        },
        None => CipherType::Composite {
            inner: Box::new(CipherType::Xor),
        },
    };
    let candidates: Vec<Solution> = solutions.into_iter().map(|(_, s)| s).collect();
    let low_confidence = best_sol.low_confidence;
    Some(SolveResult {
        cipher_type,
        best: best_sol,
        candidates,
        layers,
        low_confidence,
        warnings: Vec::new(),
    })
}

/// Automatic composite search up to `max_depth` layers.
pub fn search(text: &str, ctx: &SolveContext<'_>, max_depth: u8) -> Result<SolveResult> {
    if max_depth < 2 {
        return Err(Error::NoSolution(
            "composite search needs --max-depth >= 2".into(),
        ));
    }
    let mut state = SearchState {
        leaves: Vec::new(),
        nodes: 0,
        max_nodes: MAX_SEARCH_NODES,
    };
    let mut prefix = Vec::new();
    dfs(ctx, &mut state, text, max_depth, &mut prefix);
    finalize_chains(state.leaves, ctx)
        .ok_or_else(|| Error::NoSolution("composite search found no English plaintext".into()))
}

/// Explicit composite solve: `inner` is the outermost layer to peel first.
pub fn solve(
    text: &str,
    inner: &CipherType,
    ctx: &SolveContext<'_>,
    max_depth: u8,
) -> Result<SolveResult> {
    if max_depth == 0 {
        return Err(Error::DepthExceeded);
    }
    // Peel the declared outermost layer first; nested composite hints get one
    // less level of depth.
    let inner_depth = if matches!(inner, CipherType::Composite { .. }) {
        max_depth.saturating_sub(1).max(1)
    } else {
        1
    };
    let first = dispatch::solve(text, inner, ctx, inner_depth)?;
    if max_depth <= 1 {
        return Ok(first);
    }
    if first.best.ngram_quality >= PLAINTEXT_QUALITY_THRESHOLD {
        // Single layer was already enough; wrap it as a composite result.
        let layers = first.layers.clone();
        let chain = Chain {
            plaintext: first.best.plaintext.clone(),
            layers: layers
                .iter()
                .map(|r| ChainLayer {
                    cipher_type: inner.clone(),
                    record: r.clone(),
                })
                .collect(),
            ngram_score: first.best.ngram_score,
            ngram_quality: first.best.ngram_quality,
            key_confidence: layers
                .iter()
                .map(|l| l.key_confidence)
                .fold(1.0f32, f32::min),
        };
        if let Some(mut res) = finalize_chains(vec![chain], ctx) {
            res.cipher_type = CipherType::Composite {
                inner: Box::new(inner.clone()),
            };
            return Ok(res);
        }
        return Ok(first);
    }

    // Explore further layers starting from the first solver's top candidates.
    let mut state = SearchState {
        leaves: Vec::new(),
        nodes: 0,
        max_nodes: MAX_SEARCH_NODES,
    };
    let remaining = max_depth - 1;
    for cand in first.candidates.iter().take(MAX_FIRST_LAYER_CANDIDATES) {
        if cand.ngram_quality >= PLAINTEXT_QUALITY_THRESHOLD {
            let layer = chain_layer_from_solution(inner, cand);
            let mut prefix = vec![layer];
            push_leaf(ctx, &mut state, cand.plaintext.clone(), &prefix);
            prefix.clear();
            continue;
        }
        if ascii_printable_ratio(&cand.plaintext) < MIN_INTERMEDIATE_PRINTABLE {
            continue;
        }
        let mut prefix = vec![chain_layer_from_solution(inner, cand)];
        if remaining == 0 {
            // Cannot peel further; keep as a (low-confidence) candidate only.
            continue;
        }
        dfs(ctx, &mut state, &cand.plaintext, remaining, &mut prefix);
    }
    if let Some(mut res) = finalize_chains(state.leaves, ctx) {
        res.cipher_type = CipherType::Composite {
            inner: Box::new(inner.clone()),
        };
        return Ok(res);
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;
    use crate::solvers::polyalphabetic::vigenere_encrypt;
    use crate::solvers::transposition::{rail_fence_decrypt, rail_fence_encrypt};
    use crate::solvers::xor::{text_to_bytes, xor_bytes, xor_encrypt};

    const PLAIN: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";

    #[test]
    fn explicit_composite_peels_two_layers() {
        let t = table(5).unwrap();
        let scorer = AdaptiveScorer::new(t, false);
        let config = Config::default();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        // Caesar(3) inside RailFence(5).
        let shifted: String = PLAIN
            .chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    let base = if c.is_ascii_uppercase() { b'A' } else { b'a' };
                    (base + (c as u8 - base + 3) % 26) as char
                } else {
                    c
                }
            })
            .collect();
        let ct = rail_fence_encrypt(&shifted, 5);
        let res = solve(
            &ct,
            &CipherType::Transposition {
                variant: TranspoVariant::RailFence,
            },
            &ctx,
            3,
        )
        .unwrap();
        assert_eq!(res.best.plaintext, PLAIN);
        assert!(res.layers.len() >= 2, "layers {:?}", res.layers);
    }

    #[test]
    fn auto_search_peels_xor_vigenere_railfence() {
        let t = table(5).unwrap();
        let scorer = AdaptiveScorer::new(t, false);
        let config = Config::default();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        let plain = PLAIN;
        let rf = rail_fence_encrypt(plain, 5);
        let vig = vigenere_encrypt(&rf, "LEMON");
        let ct = xor_encrypt(&vig, 0x5A);
        // Sanity: decryption chain is exact.
        assert_eq!(xor_bytes(&text_to_bytes(&ct), 0x5A), vig.as_bytes());
        assert_eq!(
            rail_fence_decrypt(
                &crate::solvers::polyalphabetic::vigenere_decrypt(&vig, "LEMON"),
                5
            ),
            plain
        );
        let res = search(&ct, &ctx, 3).unwrap();
        assert_eq!(res.layers.len(), 3, "layers {:?}", res.layers);
        assert_eq!(res.best.plaintext, plain);
    }
}
