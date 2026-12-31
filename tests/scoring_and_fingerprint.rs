//! Integration tests for n-gram tables, adaptive order policy, NLM
//! verification, statistical features, ML classification and fingerprinting.

use ciphercrack::config::Config;
use ciphercrack::dispatch::{CipherType, MonoVariant};
use ciphercrack::encoding::hex;
use ciphercrack::fingerprint::ml_classifier::{CipherClassifier, MlClass};
use ciphercrack::fingerprint::statistical::statistical_fingerprint;
use ciphercrack::fingerprint::{fingerprint, FingerprintContext};
use ciphercrack::scoring::ngram_table::table;
use ciphercrack::scoring::nlm_verifier::NlmVerifier;
use ciphercrack::scoring::{
    order_override_was_clamped, select_order, validate_order_override, AdaptiveScorer, NgramScorer,
};

const PLAIN: &str = include_str!("../test_plain_expected.txt");

#[test]
fn adaptive_order_policy_and_override_validation() {
    assert_eq!(select_order(0, None), 4);
    assert_eq!(select_order(99, None), 4);
    assert_eq!(select_order(100, None), 5);
    assert_eq!(select_order(713, None), 5);
    assert_eq!(select_order(713, Some(4)), 4);
    assert_eq!(select_order(50, Some(5)), 5);
    assert_eq!(select_order(713, Some(6)), 5);

    assert_eq!(validate_order_override(None).unwrap(), None);
    assert_eq!(validate_order_override(Some(4)).unwrap(), Some(4));
    assert_eq!(validate_order_override(Some(5)).unwrap(), Some(5));
    assert_eq!(validate_order_override(Some(6)).unwrap(), Some(5));
    assert!(order_override_was_clamped(Some(6)));
    assert!(!order_override_was_clamped(Some(5)));
    assert!(validate_order_override(Some(3)).is_err());
    assert!(validate_order_override(Some(7)).is_err());
}

#[test]
fn ngram_tables_rank_english_above_random() {
    let random = "QXZJKWVBPMFGYHCLNDSTROIUEAQZXWVBPMFGYHCLNDSTROIUEAQZ";
    for order in [4u8, 5] {
        let t = table(order).unwrap();
        assert_eq!(t.order(), order);
        let eng = t.score(PLAIN);
        let rnd = t.score(random);
        assert!(
            eng > rnd + 1.5,
            "order {order}: english={eng} random={rnd}"
        );
        assert!(t.quality(eng) > 0.8);
        assert!(t.quality(rnd) < 0.4);
        assert_eq!(t.score("ABC"), t.floor());

        let codes: Vec<u8> = PLAIN
            .bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .map(|b| b.to_ascii_uppercase() - b'A')
            .collect();
        assert!((t.score(PLAIN) - t.score_letter_codes(&codes)).abs() < 1e-6);
    }
    assert!(table(3).is_err());
}

#[test]
fn entropy_term_scorer_preserves_quality_calibration() {
    let t = table(5).unwrap();
    let plain_scorer = AdaptiveScorer::new(t, false);
    let entropy_scorer = AdaptiveScorer::new(t, true);
    assert!(!plain_scorer.entropy_term_enabled());
    assert!(entropy_scorer.entropy_term_enabled());

    let raw = plain_scorer.score(PLAIN);
    let ent = entropy_scorer.score(PLAIN);
    assert!((ent - raw * ciphercrack::scoring::shannon_entropy_bits(PLAIN)).abs() < 1e-3);
    assert_ne!(raw, ent);

    let q_plain = plain_scorer.quality(raw);
    let q_ent = entropy_scorer.quality(ent);
    assert!(q_plain > 0.9, "plain quality {q_plain}");
    assert!(q_ent > 0.9, "entropy quality {q_ent}");
    let rnd = "QXZJKWVBPMFGYHCLNDSTROIUEAQZXWVBPMFGYHCLNDSTROIUEAQZ";
    let q_rnd_ent = entropy_scorer.quality(entropy_scorer.score(rnd));
    assert!(q_rnd_ent < 0.4, "entropy random quality {q_rnd_ent}");
}

#[test]
fn nlm_verifier_prefers_english_and_ranks_candidates() {
    let nlm = NlmVerifier::load_embedded().unwrap();
    let gibberish = "QXZJ KWVB PMFGY HCLND STROI UEAQZ XWVB PMFGY HCLND";
    let s_eng = nlm.score(PLAIN).unwrap();
    let s_gib = nlm.score(gibberish).unwrap();
    assert!(s_eng > s_gib + 1.0, "eng={s_eng} gib={s_gib}");
    assert!(nlm.quality(s_eng) > 0.8);
    assert!(nlm.quality(s_gib) < 0.5);
    assert!(nlm.quality(nlm.english_ref()) > 0.99);
    assert!(nlm.quality(nlm.random_ref()) < 0.01);

    let cands = vec![
        (gibberish.to_string(), -9.0f32),
        (PLAIN.to_string(), -4.8f32),
    ];
    let ranked = nlm.verify(&cands);
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].plaintext, PLAIN);
    assert!(ranked[0].nlm_quality > ranked[1].nlm_quality);

    assert_eq!(
        NlmVerifier::tokenize("Ab z!"),
        vec![0, 1, 26, 25, 27]
    );
}

#[test]
fn statistical_fingerprint_detects_plaintext_caesar_and_vigenere() {
    let plain_fp = statistical_fingerprint(PLAIN);
    assert!((plain_fp.ioc - 0.066).abs() < 0.02, "ioc={}", plain_fp.ioc);
    assert!(plain_fp.letter_count > 500);
    assert!(plain_fp.all_uppercase_letters == false);
    assert!(plain_fp.bigram_ioc > 0.003);

    let caesar: String = PLAIN
        .chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                ((c as u8 - b'a' + 3) % 26 + b'a') as char
            } else if c.is_ascii_uppercase() {
                ((c as u8 - b'A' + 3) % 26 + b'A') as char
            } else {
                c
            }
        })
        .collect();
    let fp = statistical_fingerprint(&caesar);
    assert_eq!(
        fp.suggested,
        ciphercrack::fingerprint::statistical::StatisticalClass::Monoalphabetic
    );
    assert!(fp.caesar_best_chi_squared < 100.0);

    // Vigenere ciphertext has a Kasiski/Friedman key-length hint.
    let key = b"LEMON";
    let mut idx = 0usize;
    let vig: String = PLAIN
        .chars()
        .map(|c| {
            if c.is_ascii_alphabetic() {
                let base = if c.is_ascii_uppercase() { b'A' } else { b'a' };
                let p = c as u8 - base;
                let k = key[idx % key.len()] - b'A';
                idx += 1;
                (base + (p + k) % 26) as char
            } else {
                c
            }
        })
        .collect();
    let vfp = statistical_fingerprint(&vig);
    assert_eq!(
        vfp.suggested,
        ciphercrack::fingerprint::statistical::StatisticalClass::Polyalphabetic
    );
    assert_eq!(vfp.suggested_key_length, Some(5));
}

#[test]
fn ml_classifier_identifies_caesar_and_fingerprint_merges_paths() {
    let classifier = CipherClassifier::load_embedded().unwrap();
    let caesar = include_str!("../test_caesar.txt");
    let ml = classifier.classify(caesar).unwrap();
    assert_eq!(ml.class, MlClass::Caesar);
    assert!(ml.confidence > 0.5, "confidence {}", ml.confidence);
    let probs_sum: f32 = ml.probabilities.iter().sum();
    assert!((probs_sum - 1.0).abs() < 1e-4);
    assert_eq!(MlClass::from_index(ml.class.index()), Some(ml.class));

    let t = table(5).unwrap();
    let scorer = AdaptiveScorer::new(t, false);
    let ctx = FingerprintContext {
        classifier: Some(&classifier),
        scorer: &scorer,
    };
    let fp = fingerprint(caesar, &ctx).unwrap();
    assert!(!fp.looks_like_plaintext);
    assert!(fp.likely_encrypted);
    assert!(
        fp.candidates.iter().any(|c| matches!(
            c,
            CipherType::Monoalphabetic {
                variant: MonoVariant::Caesar
            }
        )),
        "candidates: {:?}",
        fp.candidates
    );
    assert!(fp.candidates.contains(&CipherType::Monoalphabetic {
        variant: MonoVariant::Caesar
    }));
    assert!(fp.raw_quality < 0.3);

    // Plain English input is recognized as already plaintext.
    let plain_fp = fingerprint(PLAIN, &ctx).unwrap();
    assert!(plain_fp.looks_like_plaintext);
    assert!(plain_fp.raw_quality > 0.8);

    // Without the classifier the statistical path alone still works.
    let stat_ctx = FingerprintContext {
        classifier: None,
        scorer: &scorer,
    };
    let stat_fp = fingerprint(caesar, &stat_ctx).unwrap();
    assert!(stat_fp.ml.is_none());
    assert!(!stat_fp.candidates.is_empty());
    assert!(stat_fp.raw_quality < 0.3);
}

#[test]
fn hex_encoding_detection_helper_is_available_to_tests() {
    // Small sanity check tying the encoding module into fingerprint setup.
    let h = hex::encode(b"HELLO");
    assert_eq!(h, "48454c4c4f");
    let cfg = Config::default();
    assert!(!cfg.no_ml);
    assert_eq!(cfg.nlm_top_k, 5);
}
