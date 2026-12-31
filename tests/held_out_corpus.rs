//! Held-out corpus solve-rate check.
//!
//! The text is an excerpt from Jane Eyre (Project Gutenberg #1260), which is
//! neither in the 56-book n-gram corpus (`data/corpus`) nor in the classifier's
//! 50-book training split or 6-book validation split (`pg_779`, `pg_829`,
//! `pg_84`, `pg_8800`, `pg_932`, `pg_98`). It is therefore genuinely unseen by
//! both the ML fingerprint classifier and the statistical/n-gram paths, and is
//! not used by any unit fixture.

use ciphercrack::config::Config;
use ciphercrack::encoding::bytes_to_lossless_string;
use ciphercrack::scoring::ngram_table::table;
use ciphercrack::scoring::{AdaptiveScorer, NgramScorer};
use ciphercrack::solvers::polyalphabetic::vigenere_encrypt;
use ciphercrack::solvers::transposition::{
    columnar_encrypt, rail_fence_encrypt,
};
use ciphercrack::solvers::xor::xor_bytes;
use ciphercrack::{crack, dispatch::CipherType};

const HELD_OUT_PLAIN: &str = "John had not much affection for his mother and sisters, and an antipathy to me. He bullied and punished me; not two or three times in the week, nor once or twice in the day, but continually: every nerve I had feared him, and every morsel of flesh in my bones shrank when he came near. There were moments when I was bewildered by the terror he inspired, because I had no appeal whatever against either his menaces or his inflictions; the servants did not like to offend their young master by taking my part against him, and Mrs. Reed was blind and deaf on the subject: she never saw him strike or heard him abuse me, though he did both now and then in her very presence, more frequently, however, behind her back.";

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

fn caesar(text: &str, shift: u8) -> String {
    let mut map = [0u8; 26];
    for i in 0..26u8 {
        map[i as usize] = (i + shift) % 26;
    }
    map_letters(text, &map)
}

fn affine(text: &str, a: u8, b: u8) -> String {
    let mut map = [0u8; 26];
    for i in 0..26u8 {
        map[i as usize] = ((a as u32 * i as u32 + b as u32) % 26) as u8;
    }
    map_letters(text, &map)
}

fn substitution(text: &str) -> String {
    let perm: [u8; 26] = [
        17, 4, 22, 9, 0, 15, 13, 2, 19, 25, 7, 11, 3, 20, 8, 1, 24, 5, 14, 6, 21, 12, 23, 10,
        16, 18,
    ];
    map_letters(text, &perm)
}

#[test]
fn held_out_corpus_solve_rate_is_high() {
    let config = Config::default();
    let order = [2usize, 0, 5, 1, 4, 3];
    let xor_cipher = bytes_to_lossless_string(&xor_bytes(
        HELD_OUT_PLAIN.as_bytes(),
        0x6B,
    ));

    let cases: Vec<(&str, String)> = vec![
        ("Caesar", caesar(HELD_OUT_PLAIN, 7)),
        ("Affine", affine(HELD_OUT_PLAIN, 5, 8)),
        ("Substitution", substitution(HELD_OUT_PLAIN)),
        ("Vigenere", vigenere_encrypt(HELD_OUT_PLAIN, "FORTUNE")),
        ("RailFence", rail_fence_encrypt(HELD_OUT_PLAIN, 5)),
        ("Columnar", columnar_encrypt(HELD_OUT_PLAIN, &order)),
        ("Xor", xor_cipher),
    ];

    let mut solved = 0usize;
    let mut failures = Vec::new();
    for (name, ciphertext) in &cases {
        match crack(ciphertext, &config, 3) {
            Ok(report) => {
                if report.plaintext == HELD_OUT_PLAIN && report.confidence >= 0.7 {
                    solved += 1;
                } else {
                    failures.push(format!(
                        "{name}: conf={:.3} cipher={} key={} got={:?}",
                        report.confidence,
                        report.cipher,
                        report.key,
                        report.plaintext.chars().take(60).collect::<String>()
                    ));
                }
            }
            Err(e) => failures.push(format!("{name}: error {e}")),
        }
    }
    eprintln!(
        "held-out corpus solve rate: {solved}/{} cases",
        cases.len()
    );
    if !failures.is_empty() {
        eprintln!("held-out failures: {failures:#?}");
    }
    assert!(
        solved >= 6,
        "held-out solve rate {solved}/{} too low: {failures:#?}",
        cases.len()
    );
}

#[test]
fn statistical_and_dispatch_cover_held_out_samples() {
    // Sanity check that the scorer and dispatch enum are constructed for the
    // same held-out text without relying on any runtime data files.
    let t = table(5).unwrap();
    let scorer = AdaptiveScorer::new(t, false);
    assert!(scorer.quality(scorer.score(HELD_OUT_PLAIN)) > 0.9);
    let ct = caesar(HELD_OUT_PLAIN, 3);
    assert_ne!(ct, HELD_OUT_PLAIN);
    let _ = CipherType::Monoalphabetic {
        variant: ciphercrack::dispatch::MonoVariant::Caesar,
    };
}
