//! Deterministic, offline classical cipher cracking library.
//!
//! Pipeline: lossless input handling → recursive encoding decode → adaptive
//! n-gram scoring table → dual-path fingerprint (statistics + ONNX ML) →
//! enum-dispatched single-layer solvers with deterministic parallel search →
//! composite peeling (bounded depth) → ONNX NLM verification of top candidates.

pub mod cli;
pub mod config;
pub mod dispatch;
pub mod encoding;
pub mod error;
pub mod fingerprint;
pub mod optimization;
pub mod ort_env;
pub mod scoring;
pub mod solvers;

use std::io::Read;

use clap::Parser;
use serde::Serialize;

use cli::Cli;
use config::{
    Config, LOW_CONFIDENCE_QUALITY_THRESHOLD, PLAINTEXT_QUALITY_THRESHOLD,
};
use dispatch::{CipherType, MonoVariant, TranspoVariant};
use encoding::EncodingType;
use error::{Error, Result};
use fingerprint::ml_classifier::CipherClassifier;
use fingerprint::statistical::{KasiskiCandidate, StatisticalClass};
use fingerprint::{fingerprint, Fingerprint, FingerprintContext, FingerprintSource};
use scoring::nlm_verifier::NlmVerifier;
use scoring::ngram_table::table;
use scoring::{
    order_override_was_clamped, select_order, validate_order_override, AdaptiveScorer, NgramScorer,
};
use solvers::composite;
use solvers::{blend_confidence, LayerRecord, SolveContext, SolveResult};

/// Statistical/ML fingerprint summary embedded in reports.
#[derive(Debug, Clone, Serialize)]
pub struct FingerprintReport {
    pub source: FingerprintSource,
    pub confidence: f32,
    pub candidates: Vec<String>,
    pub suggested: StatisticalClass,
    pub ioc: f64,
    pub entropy: f64,
    pub chi_squared: f64,
    pub kasiski: Vec<KasiskiCandidate>,
    pub kasiski_key_length_hint: Option<usize>,
    pub friedman_k: f64,
    pub friedman_key_length: Option<f64>,
    pub suggested_key_length: Option<usize>,
    pub bigram_ioc: f64,
    pub ml_label: Option<String>,
    pub ml_confidence: Option<f32>,
    pub ml_runner_up: Option<String>,
    pub raw_score: f32,
    pub raw_quality: f32,
    pub looks_like_plaintext: bool,
    pub disagreement: bool,
}

/// Full result of cracking one input, suitable for text or JSON output.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub plaintext: String,
    pub cipher: String,
    pub cipher_type: Option<CipherType>,
    pub key: String,
    pub confidence: f32,
    pub low_confidence: bool,
    pub ngram_order: u8,
    pub ngram_score: f32,
    pub ngram_quality: f32,
    pub nlm_score: Option<f32>,
    pub nlm_quality: Option<f32>,
    pub layers: Vec<LayerRecord>,
    pub layer_count: usize,
    pub encodings: Vec<EncodingType>,
    pub fingerprint: FingerprintReport,
    pub warnings: Vec<String>,
    pub no_ml: bool,
    pub max_depth: u8,
}

fn fingerprint_report(fp: &Fingerprint) -> FingerprintReport {
    FingerprintReport {
        source: fp.source,
        confidence: fp.confidence,
        candidates: fp.candidates.iter().map(|c| c.describe()).collect(),
        suggested: fp.statistical.suggested,
        ioc: fp.statistical.ioc,
        entropy: fp.statistical.entropy,
        chi_squared: fp.statistical.chi_squared,
        kasiski: fp.statistical.kasiski.clone(),
        kasiski_key_length_hint: fp.statistical.kasiski_key_length_hint,
        friedman_k: fp.statistical.friedman_k,
        friedman_key_length: fp.statistical.friedman_key_length,
        suggested_key_length: fp.statistical.suggested_key_length,
        bigram_ioc: fp.statistical.bigram_ioc,
        ml_label: fp.ml.as_ref().map(|m| m.class.name().to_string()),
        ml_confidence: fp.ml.as_ref().map(|m| m.confidence),
        ml_runner_up: fp.ml.as_ref().map(|m| m.runner_up.name().to_string()),
        raw_score: fp.raw_score,
        raw_quality: fp.raw_quality,
        looks_like_plaintext: fp.looks_like_plaintext,
        disagreement: fp.disagreement,
    }
}

fn is_printable_ascii_or_ws(ch: char) -> bool {
    ch.is_ascii_graphic() || ch.is_ascii_whitespace()
}

fn is_printable_ascii_or_ws_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_printable_ascii_or_ws)
}

/// Prepare raw input text for analysis: peel recursive encodings when the
/// input is ASCII-printable, trim textual whitespace, and otherwise preserve
/// bytes losslessly (so raw XOR ciphertexts are never corrupted).
pub fn prepare_input(input: &str) -> (String, Vec<EncodingType>) {
    if !is_printable_ascii_or_ws_str(input) {
        return (input.to_string(), Vec::new());
    }
    // Trim trailing whitespace (e.g. the newline at the end of a text file)
    // but preserve leading whitespace: transposition ciphers operate on every
    // character, so a leading space can be a genuine ciphertext character.
    let trimmed_end = input.trim_end();
    if encoding::detect_one(trimmed_end).is_some() {
        let (decoded, stack) = encoding::decode_recursively(input);
        if is_printable_ascii_or_ws_str(&decoded) {
            (decoded.trim_end().to_string(), stack)
        } else {
            (decoded, stack)
        }
    } else if is_printable_ascii_or_ws_str(trimmed_end) {
        (trimmed_end.to_string(), Vec::new())
    } else {
        (input.to_string(), Vec::new())
    }
}

/// Stable cost ordering used by the pipeline to try cheap exhaustive solvers
/// before expensive stochastic ones (within the fingerprint's candidate set).
fn solver_cost_rank(ct: &CipherType) -> u8 {
    match ct {
        CipherType::Xor => 0,
        CipherType::Monoalphabetic { variant } => match variant {
            MonoVariant::Caesar => 1,
            MonoVariant::Affine => 2,
            MonoVariant::Substitution => 8,
        },
        CipherType::Transposition { variant } => match variant {
            TranspoVariant::RailFence => 3,
            TranspoVariant::Columnar => 5,
            TranspoVariant::Playfair => 7,
        },
        CipherType::Polyalphabetic { .. } => 4,
        CipherType::Hill => 6,
        CipherType::Composite { .. } => 9,
    }
}

/// Analyze prepared text with the full pipeline.
pub fn analyze_prepared(
    text: &str,
    encodings: Vec<EncodingType>,
    config: &Config,
    max_depth: u8,
    mut warnings: Vec<String>,
) -> Result<Report> {
    if text.trim().is_empty() {
        return Err(Error::EmptyInput);
    }
    let order_override = validate_order_override(config.ngram_order_override)?;
    if order_override_was_clamped(config.ngram_order_override) {
        warnings.push(
            "6-gram tables are a deferred enhancement; using 5-gram scoring instead".to_string(),
        );
    }
    let order = select_order(text.chars().count(), order_override);
    let score_table = table(order)?;
    let scorer = AdaptiveScorer::new(score_table, config.use_entropy_term);

    let ml_disabled = cfg!(feature = "no-ml") || config.no_ml;
    let classifier = if ml_disabled {
        warnings.push(
            "ML paths disabled (--no-ml): statistical fingerprint and n-gram scoring only"
                .to_string(),
        );
        None
    } else {
        Some(CipherClassifier::load_embedded()?)
    };
    let nlm = if ml_disabled {
        None
    } else {
        Some(NlmVerifier::load_embedded()?)
    };

    let fp_ctx = FingerprintContext {
        classifier: classifier.as_ref(),
        scorer: &scorer,
    };
    let fp = fingerprint(text, &fp_ctx)?;
    warnings.extend(fp.warnings.clone());

    if fp.looks_like_plaintext {
        let nlm_score = nlm.as_ref().and_then(|n| n.score(text).ok());
        let nlm_quality = nlm_score.map(|s| nlm.as_ref().unwrap().quality(s));
        let confidence = blend_confidence(fp.raw_quality, nlm_quality).clamp(0.0, 1.0);
        return Ok(Report {
            plaintext: text.to_string(),
            cipher: "Plaintext".to_string(),
            cipher_type: None,
            key: "none".to_string(),
            confidence,
            low_confidence: fp.raw_quality < LOW_CONFIDENCE_QUALITY_THRESHOLD,
            ngram_order: scorer.order(),
            ngram_score: fp.raw_score,
            ngram_quality: fp.raw_quality,
            nlm_score,
            nlm_quality,
            layers: Vec::new(),
            layer_count: 0,
            encodings,
            fingerprint: fingerprint_report(&fp),
            warnings,
            no_ml: ml_disabled,
            max_depth,
        });
    }

    let ctx = SolveContext {
        scorer: &scorer,
        nlm: nlm.as_ref(),
        classifier: classifier.as_ref(),
        config,
        deadline: None,
    };

    // Try fingerprint candidates cheap-first; stop once a confident plaintext
    // solution is found.
    let mut candidates = fp.candidates.clone();
    candidates.sort_by_key(solver_cost_rank);
    let mut best_result: Option<SolveResult> = None;
    let mut best_rank: (f32, f32) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for ct in &candidates {
        match dispatch::solve(text, ct, &ctx, max_depth) {
            Ok(res) => {
                let rank = (res.best.confidence, res.best.ngram_quality);
                let stop = res.best.ngram_quality >= PLAINTEXT_QUALITY_THRESHOLD
                    && res.best.confidence >= config.composite_try_below_confidence
                    && !res.low_confidence;
                if best_result.is_none() || rank > best_rank {
                    best_rank = rank;
                    best_result = Some(res);
                }
                if stop {
                    break;
                }
            }
            Err(e) => {
                warnings.push(format!("{} solver: {e}", ct.describe()));
            }
        }
    }

    // Composite search when the single-layer answer is missing or weak.
    let single_conf = best_result
        .as_ref()
        .map(|r| r.best.confidence)
        .unwrap_or(0.0);
    let try_composite =
        max_depth >= 2 && (best_result.is_none() || single_conf < config.composite_try_below_confidence);
    if try_composite {
        match composite::search(text, &ctx, max_depth) {
            Ok(comp) => {
                let use_comp = match &best_result {
                    None => true,
                    Some(b) => {
                        comp.best.confidence > b.best.confidence + 0.02
                            || comp.best.ngram_quality > b.best.ngram_quality + 0.15
                    }
                };
                if use_comp {
                    best_result = Some(comp);
                }
            }
            Err(e) => {
                if best_result.is_none() {
                    warnings.push(format!("composite search: {e}"));
                }
            }
        }
    }

    let result = best_result.ok_or_else(|| {
        Error::NoSolution(format!(
            "no solver produced a result (candidates tried: {:?})",
            candidates
        ))
    })?;
    warnings.extend(result.warnings.clone());
    let best = result.best.clone();
    Ok(Report {
        plaintext: best.plaintext,
        cipher: best.cipher.clone(),
        cipher_type: Some(result.cipher_type.clone()),
        key: best.key.clone(),
        confidence: best.confidence,
        low_confidence: result.low_confidence || best.low_confidence,
        ngram_order: scorer.order(),
        ngram_score: best.ngram_score,
        ngram_quality: best.ngram_quality,
        nlm_score: best.nlm_score,
        nlm_quality: best.nlm_quality,
        layers: result.layers.clone(),
        layer_count: result.layers.len(),
        encodings,
        fingerprint: fingerprint_report(&fp),
        warnings,
        no_ml: ml_disabled,
        max_depth,
    })
}

/// Crack a string input (encoding detection included), returning a report.
pub fn crack(input: &str, config: &Config, max_depth: u8) -> Result<Report> {
    let (prepared, encodings) = prepare_input(input);
    analyze_prepared(&prepared, encodings, config, max_depth, Vec::new())
}

/// Print a report in text or JSON form.
pub fn print_report(report: &Report, verbose: u8, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }
    let conf_label = if report.confidence >= 0.85 {
        "high"
    } else if report.confidence >= 0.6 {
        "medium"
    } else {
        "low"
    };
    println!("Cipher: {}", report.cipher);
    println!("Key: {}", report.key);
    println!(
        "Confidence: {:.3} ({conf_label})",
        report.confidence
    );
    println!(
        "Low confidence: {}",
        if report.low_confidence { "yes" } else { "no" }
    );
    println!("Layers: {}", report.layer_count);
    for (i, layer) in report.layers.iter().enumerate() {
        println!(
            "  {}. {} | {} | key_confidence={:.3} | text_quality={:.3}",
            i + 1,
            layer.cipher,
            layer.key,
            layer.key_confidence,
            layer.text_quality
        );
    }
    if report.encodings.is_empty() {
        println!("Encodings: none");
    } else {
        let names: Vec<&str> = report.encodings.iter().map(|e| e.name()).collect();
        println!("Encodings: {}", names.join(" -> "));
    }
    println!(
        "N-gram: order={} score={:.4} quality={:.3}",
        report.ngram_order, report.ngram_score, report.ngram_quality
    );
    match (report.nlm_score, report.nlm_quality) {
        (Some(s), Some(q)) => println!("NLM: score={s:.4} quality={q:.3}"),
        _ => println!("NLM: not run"),
    }
    println!(
        "Fingerprint: source={:?} confidence={:.3} candidates=[{}]",
        report.fingerprint.source,
        report.fingerprint.confidence,
        report.fingerprint.candidates.join(", ")
    );
    if verbose >= 1 {
        let f = &report.fingerprint;
        println!("  raw n-gram score={:.4} quality={:.3}", f.raw_score, f.raw_quality);
        println!(
            "  IoC={:.4} entropy={:.3} chi_squared={:.1} bigram_ioc={:.5}",
            f.ioc, f.entropy, f.chi_squared, f.bigram_ioc
        );
        println!(
            "  Friedman K={:.3} key_length={:?} suggested_key_length={:?} kasiski_hint={:?}",
            f.friedman_k,
            f.friedman_key_length,
            f.suggested_key_length,
            f.kasiski_key_length_hint
        );
        if !f.kasiski.is_empty() {
            let k: Vec<String> = f
                .kasiski
                .iter()
                .map(|c| format!("{}x{}", c.key_length, c.repetitions))
                .collect();
            println!("  Kasiski top: {}", k.join(", "));
        }
        println!("  statistical suggestion: {:?}", f.suggested);
        if let Some(label) = &f.ml_label {
            println!(
                "  ML classifier: {} ({:.3}), runner-up {:?}",
                label,
                f.ml_confidence.unwrap_or(0.0),
                f.ml_runner_up
            );
        } else {
            println!("  ML classifier: not run");
        }
        println!("  disagreement: {}", f.disagreement);
    }
    if !report.warnings.is_empty() && verbose > 0 {
        println!("Warnings:");
        for w in &report.warnings {
            println!("  - {w}");
        }
    } else if !report.warnings.is_empty() {
        println!("Warnings: {}", report.warnings.join("; "));
    }
    if report.no_ml {
        println!("Mode: --no-ml (statistical path only)");
    }
    println!("Plaintext:");
    println!("{}", report.plaintext);
    Ok(())
}

/// Convert an inline `--text` argument to raw bytes without losing non-UTF-8
/// input (e.g. a shell argument containing raw XOR ciphertext bytes).
fn inline_text_bytes(text: &std::ffi::OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        text.as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        text.to_string_lossy().into_owned().into_bytes()
    }
}

/// CLI entry point: parse arguments, read input, run the pipeline, print.
pub fn run(args: Vec<String>) -> Result<()> {
    let cli = match Cli::try_parse_from(&args) {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            if code == 0 {
                return Ok(());
            }
            return Err(Error::Cli(format!(
                "invalid command line (clap exit code {code})"
            )));
        }
    };
    let input_path = cli.input_path().to_string();
    let raw_bytes = if let Some(inline) = cli.text.as_deref() {
        inline_text_bytes(inline)
    } else if input_path == "-" {
        let mut buf = Vec::new();
        std::io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        std::fs::read(&input_path)?
    };
    if raw_bytes.is_empty() {
        return Err(Error::EmptyInput);
    }
    let lossless = encoding::bytes_to_lossless_string(&raw_bytes);
    let (text, encodings) = prepare_input(&lossless);
    if text.trim().is_empty() {
        return Err(Error::EmptyInput);
    }
    let config = Config {
        no_ml: cfg!(feature = "no-ml") || cli.no_ml,
        ngram_order_override: cli.ngram_order,
        use_entropy_term: cli.entropy_term,
        ..Config::default()
    };
    let report = analyze_prepared(&text, encodings, &config, cli.max_depth, Vec::new())?;
    print_report(&report, cli.verbose, cli.json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_input_peels_encodings_but_preserves_binary() {
        let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG";
        let hexed = encoding::hex::encode(text.as_bytes());
        let (prepared, stack) = prepare_input(&hexed);
        assert_eq!(prepared, text);
        assert_eq!(stack, vec![EncodingType::Hex]);

        let raw: String = (0u8..20).map(|b| (b + 0x80) as char).collect();
        let (prepared_raw, stack_raw) = prepare_input(&raw);
        assert_eq!(prepared_raw, raw);
        assert!(stack_raw.is_empty());
    }
}
