//! Criterion benchmarks for the performance-sensitive stages.
//!
//! Targets from the specification:
//!   * fingerprinting               < 5 ms
//!   * n-gram scoring               < 0.1 ms
//!   * NLM verification             < 1 ms
//!   * substitution solve           < 5 s
//!   * 3-layer composite search     < 30 s

use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion};

use ciphercrack::config::Config;
use ciphercrack::encoding::bytes_to_lossless_string;
use ciphercrack::fingerprint::ml_classifier::CipherClassifier;
use ciphercrack::fingerprint::{fingerprint, FingerprintContext};
use ciphercrack::scoring::ngram_table::table;
use ciphercrack::scoring::nlm_verifier::NlmVerifier;
use ciphercrack::scoring::AdaptiveScorer;
use ciphercrack::solvers::monoalphabetic::solve_substitution;
use ciphercrack::solvers::SolveContext;
use ciphercrack::crack;

const PLAIN: &str = include_str!("../test_plain_expected.txt");
const CAESAR_FIXTURE: &str = include_str!("../test_caesar.txt");

fn map_letters(text: &str, map: &[u8; 26]) -> String {
    text.chars()
        .map(|ch| {
            if ch.is_ascii_uppercase() {
                (b'A' + map[(ch as u8 - b'A') as usize]) as char
            } else if ch.is_ascii_lowercase() {
                (b'a' + map[(ch as u8 - b'a') as usize]) as char
            } else {
                ch
            }
        })
        .collect()
}

fn substitution_ciphertext() -> String {
    let perm: [u8; 26] = [
        17, 4, 22, 9, 0, 15, 13, 2, 19, 25, 7, 11, 3, 20, 8, 1, 24, 5, 14, 6, 21, 12, 23, 10,
        16, 18,
    ];
    map_letters(PLAIN, &perm)
}

fn bench_ngram_score(c: &mut Criterion) {
    let quad = table(4).unwrap();
    let quint = table(5).unwrap();
    let sample = &PLAIN[..300.min(PLAIN.len())];
    let mut group = c.benchmark_group("ngram_score");
    group.bench_function("quadgram_300_chars", |b| {
        b.iter(|| black_box(quad.score(black_box(sample))));
    });
    group.bench_function("quintgram_300_chars", |b| {
        b.iter(|| black_box(quint.score(black_box(sample))));
    });
    group.finish();
}

fn bench_fingerprint(c: &mut Criterion) {
    let t = table(5).unwrap();
    let scorer = AdaptiveScorer::new(t, false);
    let classifier = CipherClassifier::load_embedded().unwrap();
    let ctx = FingerprintContext {
        classifier: Some(&classifier),
        scorer: &scorer,
    };
    let mut group = c.benchmark_group("fingerprint");
    group.bench_function("dual_path_caesar_714_chars", |b| {
        b.iter(|| {
            let fp = fingerprint(black_box(CAESAR_FIXTURE), &ctx).unwrap();
            black_box(fp.confidence)
        });
    });
    group.finish();
}

fn bench_nlm_verify(c: &mut Criterion) {
    let nlm = NlmVerifier::load_embedded().unwrap();
    let sample_300: String = PLAIN.chars().take(300).collect();
    let gibberish = "QXZJ KWVB PMFGY HCLND STROI UEAQZ XWVB PMFGY HCLND STROI UEAQZ";

    let mut group = c.benchmark_group("nlm_verify");
    group.bench_function("single_candidate_300_chars", |b| {
        b.iter(|| black_box(nlm.score(black_box(&sample_300)).unwrap()));
    });
    let candidates: Vec<(String, f32)> = vec![
        (PLAIN.to_string(), -4.79),
        (sample_300.clone(), -4.80),
        (CAESAR_FIXTURE.trim_end().to_string(), -9.48),
        (gibberish.to_string(), -8.9),
        (
            "ETAOIN SHRDLU ETAOIN SHRDLU ETAOIN SHRDLU".to_string(),
            -8.5,
        ),
    ];
    group.bench_function("top5_candidates", |b| {
        b.iter(|| black_box(nlm.verify(black_box(&candidates))));
    });
    group.finish();
}

fn bench_substitution(c: &mut Criterion) {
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
    let ct = substitution_ciphertext();
    let mut group = c.benchmark_group("solver_substitution");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(10));
    group.bench_function("substitution_713_chars", |b| {
        b.iter(|| {
            let res = solve_substitution(black_box(&ct), &ctx).unwrap();
            black_box(res.best.ngram_quality)
        });
    });
    group.finish();
}

fn bench_composite(c: &mut Criterion) {
    let input = bytes_to_lossless_string(include_bytes!("../test_composite.txt"));
    let config = Config::default();
    let mut group = c.benchmark_group("composite_search");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(30));
    group.bench_function("xor_vigenere_railfence_713_chars", |b| {
        b.iter(|| {
            let report = crack(black_box(&input), &config, 3).unwrap();
            black_box((report.confidence, report.layer_count))
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_ngram_score,
    bench_fingerprint,
    bench_nlm_verify,
    bench_substitution,
    bench_composite
);
criterion_main!(benches);
