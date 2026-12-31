//! Integration tests for every solver family against known ciphertexts.

use ciphercrack::config::Config;
use ciphercrack::dispatch::{CipherType, MonoVariant};
use ciphercrack::scoring::ngram_table::table;
use ciphercrack::scoring::nlm_verifier::NlmVerifier;
use ciphercrack::scoring::AdaptiveScorer;
use ciphercrack::solvers::hill::{hill_encrypt, hill_normalize};
use ciphercrack::solvers::monoalphabetic::{
    solve_affine, solve_caesar, solve_substitution,
};
use ciphercrack::solvers::polyalphabetic::{solve as solve_polyalphabetic, vigenere_encrypt};
use ciphercrack::solvers::transposition::{
    columnar_encrypt, playfair_decrypt, playfair_encrypt, rail_fence_encrypt,
    solve_columnar, solve_playfair, solve_rail_fence, standard_playfair_square,
};
use ciphercrack::solvers::xor::{solve as solve_xor, xor_encrypt};
use ciphercrack::solvers::{SolveContext, SolveResult};

const PLAIN: &str = include_str!("../test_plain_expected.txt");

fn with_ctx<F>(nlm: Option<&NlmVerifier>, f: F)
where
    F: FnOnce(&SolveContext<'_>, &AdaptiveScorer<'_>),
{
    let t = table(5).unwrap();
    let scorer = AdaptiveScorer::new(t, false);
    let config = Config::default();
    let ctx = SolveContext {
        scorer: &scorer,
        nlm,
        classifier: None,
        config: &config,
        deadline: None,
    };
    f(&ctx, &scorer);
}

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

fn assert_good(res: &SolveResult, expected: &str) {
    assert_eq!(res.best.plaintext, expected);
    assert!(res.best.ngram_quality > 0.7, "quality {}", res.best.ngram_quality);
    assert!(!res.low_confidence);
}

#[test]
fn caesar_affine_and_substitution_recover_plaintext() {
    with_ctx(None, |ctx, _| {
        // Fixture ciphertext: Caesar shift 3 over known plaintext.
        let caesar_ct = include_str!("../test_caesar.txt").trim_end();
        let res = solve_caesar(caesar_ct, ctx).unwrap();
        assert_eq!(res.best.key, "shift=3");
        assert_good(&res, PLAIN);

        // Affine c = 5 p + 8 mod 26.
        let mut affine_map = [0u8; 26];
        for p in 0..26u8 {
            affine_map[p as usize] = (5 * p as u32 + 8) as u8 % 26;
        }
        let affine_ct = map_letters(PLAIN, &affine_map);
        let res = solve_affine(&affine_ct, ctx).unwrap();
        assert_eq!(res.best.key, "a=5,b=8");
        assert_good(&res, PLAIN);

        // General substitution: ciphertext = perm[plaintext].
        let perm: [u8; 26] = [
            17, 4, 22, 9, 0, 15, 13, 2, 19, 25, 7, 11, 3, 20, 8, 1, 24, 5, 14, 6, 21, 12, 23,
            10, 16, 18,
        ];
        let sub_ct = map_letters(PLAIN, &perm);
        assert_ne!(sub_ct, PLAIN);
        let res = solve_substitution(&sub_ct, ctx).unwrap();
        assert_good(&res, PLAIN);
        assert!(res.best.key.starts_with("key="));
    });
}

#[test]
fn vigenere_recovers_key_and_plaintext() {
    with_ctx(None, |ctx, _| {
        for key in ["LEMON", "CRYPTO"] {
            let ct = vigenere_encrypt(PLAIN, key);
            let res = solve_polyalphabetic(&ct, None, ctx).unwrap();
            assert_eq!(res.best.key, format!("key={key}"));
            assert_good(&res, PLAIN);
        }
    });
}

#[test]
fn rail_fence_and_columnar_recover_plaintext() {
    with_ctx(None, |ctx, _| {
        let ct = rail_fence_encrypt(PLAIN, 5);
        let res = solve_rail_fence(&ct, ctx).unwrap();
        assert_eq!(res.best.key, "rails=5");
        assert_good(&res, PLAIN);

        let order = [2usize, 0, 4, 1, 3];
        let ct = columnar_encrypt(PLAIN, &order);
        let res = solve_columnar(&ct, ctx).unwrap();
        assert_eq!(res.best.key, "width=5,order=2-0-4-1-3");
        assert_good(&res, PLAIN);
    });
}

#[test]
fn columnar_with_nlm_keeps_true_width_over_near_english_width10() {
    // Regression: NLM scores for the true width-5 solution and a width-10
    // multiple can differ by <0.005 when the trailing newline is absent.
    // Blended-confidence ranking must keep the true width-5 plaintext first.
    let nlm = NlmVerifier::load_embedded().unwrap();
    with_ctx(Some(&nlm), |ctx, _| {
        let order = [2usize, 0, 4, 1, 3];
        let ct = columnar_encrypt(PLAIN, &order);
        let res = solve_columnar(&ct, ctx).unwrap();
        assert_eq!(res.best.key, "width=5,order=2-0-4-1-3");
        assert_eq!(res.best.plaintext, PLAIN);
        assert!(res.best.nlm_score.is_some());
        assert_good(&res, PLAIN);
    });
}

#[test]
fn playfair_recovers_english_letters() {
    with_ctx(None, |ctx, _| {
        let square = standard_playfair_square();
        let ct = playfair_encrypt(PLAIN, &square);
        let expected_letters = playfair_decrypt(&ct, &square);
        let res = solve_playfair(&ct, ctx).unwrap();
        assert!(res.best.key.starts_with("square="));
        assert!(
            res.best
                .plaintext
                .starts_with("ITISATRUTHUNIVERSALXLYACKNOWLEDGED"),
            "got: {}",
            res.best.plaintext
        );
        assert!(res.best.ngram_quality > 0.65, "quality {}", res.best.ngram_quality);
        // The recovered plaintext must have the same length as the digraph
        // decryption and decode to readable English letters.
        assert_eq!(res.best.plaintext.len(), expected_letters.len());
        assert!(res.best.plaintext.bytes().all(|b| b.is_ascii_uppercase()));
    });
}

#[test]
fn hill_recovers_matrix_and_plaintext() {
    with_ctx(None, |ctx, _| {
        let ct = hill_encrypt(PLAIN, 3, 3, 2, 5);
        let res = solve_hill_for_test(&ct, ctx);
        assert_eq!(res.best.key, "matrix=3,3,2,5");
        let want: String = hill_normalize(PLAIN)
            .into_iter()
            .map(|c| (b'A' + c) as char)
            .collect();
        let mut got = res.best.plaintext.clone();
        if got.len() > want.len() {
            got.truncate(want.len());
        }
        assert_eq!(got, want);
        assert!(res.best.ngram_quality > 0.7);
    });
}

fn solve_hill_for_test(
    ct: &str,
    ctx: &SolveContext<'_>,
) -> SolveResult {
    // Route through the public enum dispatch to exercise dispatch::solve too.
    ciphercrack::dispatch::solve(
        ct,
        &ciphercrack::dispatch::CipherType::Hill,
        ctx,
        3,
    )
    .unwrap()
}

#[test]
fn xor_recovers_all_keys_and_lossless_bytes() {
    with_ctx(None, |ctx, _| {
        for key in [0x5Au8, 0x03, 0x80, 0xA5] {
            let ct = xor_encrypt(PLAIN, key);
            let res = solve_xor(&ct, ctx).unwrap();
            assert_eq!(res.best.key, format!("key=0x{key:02X}"));
            assert_good(&res, PLAIN);
        }
    });
}

#[test]
fn enum_dispatch_routes_and_limits_composite_depth() {
    with_ctx(None, |ctx, _| {
        let ct = include_str!("../test_caesar.txt").trim_end();
        let caesar = CipherType::Monoalphabetic {
            variant: MonoVariant::Caesar,
        };
        let res = ciphercrack::dispatch::solve(ct, &caesar, ctx, 3).unwrap();
        assert_eq!(res.best.plaintext, PLAIN);

        let composite = CipherType::Composite {
            inner: Box::new(CipherType::Xor),
        };
        let err = ciphercrack::dispatch::solve(ct, &composite, ctx, 0).unwrap_err();
        assert!(matches!(
            err,
            ciphercrack::error::Error::DepthExceeded
        ));
    });
}
