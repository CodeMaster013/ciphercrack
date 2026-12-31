//! End-to-end pipeline and CLI integration tests using the repository fixtures.

use std::path::PathBuf;

use ciphercrack::config::Config;
use ciphercrack::encoding::bytes_to_lossless_string;
use ciphercrack::{crack, Report};
use assert_cmd::Command;
use serde_json::Value;

const PLAIN: &str = include_str!("../test_plain_expected.txt");

fn manifest_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn fixture_caesar() -> String {
    std::fs::read_to_string(manifest_path("test_caesar.txt")).unwrap()
}

fn fixture_composite() -> String {
    let bytes = std::fs::read(manifest_path("test_composite.txt")).unwrap();
    bytes_to_lossless_string(&bytes)
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ciphercrack"))
}

fn json_report(output: &std::process::Output) -> Value {
    serde_json::from_slice(&output.stdout).expect("stdout must be valid JSON")
}

#[test]
fn caesar_fixture_solves_with_high_confidence() {
    let config = Config::default();
    let report: Report = crack(&fixture_caesar(), &config, 3).unwrap();
    assert!(report.confidence >= 0.9, "confidence {}", report.confidence);
    assert!(!report.low_confidence);
    assert_eq!(report.plaintext, PLAIN);
    assert!(report.cipher.contains("Caesar"), "cipher {}", report.cipher);
    assert_eq!(report.key, "shift=3");
    assert_eq!(report.layer_count, 1);
    assert!(report.encodings.is_empty());
    assert_eq!(report.ngram_order, 5);
    assert!(report.nlm_score.is_some());
    assert!(report.ngram_quality >= 0.8);
}

#[test]
fn composite_fixture_peels_three_layers() {
    let config = Config::default();
    let report = crack(&fixture_composite(), &config, 3).unwrap();
    assert!(report.confidence >= 0.9, "confidence {}", report.confidence);
    assert!(!report.low_confidence);
    assert_eq!(report.plaintext, PLAIN);
    assert_eq!(report.layer_count, 3);
    assert_eq!(report.layers.len(), 3);
    assert!(report.layers[0].cipher.contains("XOR"));
    assert!(report.layers[1].cipher.contains("Vigenere"));
    assert!(report.layers[2].cipher.contains("Rail Fence"));
    assert_eq!(report.layers[0].key, "key=0x5A");
    assert_eq!(report.layers[1].key, "key=LEMON");
    assert_eq!(report.layers[2].key, "rails=5");
    assert!(report.encodings.is_empty());
    assert!(report.nlm_score.is_some());
    assert!(report.ngram_quality >= 0.8);
}

#[test]
fn max_depth_one_refuses_three_layer_peel() {
    let config = Config::default();
    match crack(&fixture_composite(), &config, 1) {
        Ok(report) => {
            assert!(report.layer_count <= 1);
            assert_ne!(report.plaintext, PLAIN);
            assert!(report.layer_count < 3);
        }
        Err(_) => {
            // An explicit depth refusal is also acceptable at depth 1.
        }
    }
}

#[test]
fn pipeline_solves_columnar_with_ml_and_nlm() {
    // Regression for the NLM tie between width 5 and width 10 on columnar
    // ciphertexts: blended-confidence ranking must keep the true width 5.
    let ct = ciphercrack::solvers::transposition::columnar_encrypt(
        PLAIN,
        &[2usize, 0, 4, 1, 3],
    );
    let config = Config::default();
    let report = crack(&ct, &config, 3).unwrap();
    assert_eq!(report.plaintext, PLAIN);
    assert!(report.cipher.contains("Columnar"), "cipher {}", report.cipher);
    assert_eq!(report.key, "width=5,order=2-0-4-1-3");
    assert!(report.confidence >= 0.9, "confidence {}", report.confidence);
    assert!(report.nlm_score.is_some());
}

#[test]
fn entropy_term_option_still_solves_caesar() {
    let config = Config {
        use_entropy_term: true,
        ..Config::default()
    };
    let report = crack(&fixture_caesar(), &config, 3).unwrap();
    assert_eq!(report.plaintext, PLAIN);
    assert!(report.cipher.contains("Caesar"));
    assert!(report.ngram_quality >= 0.8, "quality {}", report.ngram_quality);
    assert!(report.confidence >= 0.8, "confidence {}", report.confidence);
}

#[test]
fn cli_caesar_json_and_text_output() {
    let path = manifest_path("test_caesar.txt");
    let out = cli()
        .arg("--input")
        .arg(&path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let v = json_report(&out);
    assert_eq!(v["plaintext"], PLAIN);
    assert!(v["confidence"].as_f64().unwrap() >= 0.9);
    assert!(v["cipher"].as_str().unwrap().contains("Caesar"));
    assert_eq!(v["layer_count"], 1);
    assert_eq!(v["ngram_order"], 5);
    assert_eq!(v["max_depth"], 3);
    assert_eq!(v["no_ml"], false);
    assert!(v["nlm_score"].is_number());

    // Positional input form and text output.
    let out = cli().arg(&path).arg("-v").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("Cipher: Monoalphabetic/Caesar"));
    assert!(stdout.contains("Key: shift=3"));
    assert!(stdout.contains("Plaintext:"));
    assert!(stdout.contains(PLAIN));
}

#[test]
fn cli_inline_text_flag_solves_quoted_ciphertext() {
    let caesar = fixture_caesar();

    let out = cli()
        .arg("-t")
        .arg(caesar.trim_end())
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json_report(&out);
    assert_eq!(v["plaintext"], PLAIN);
    assert_eq!(v["cipher"], "Monoalphabetic/Caesar");
    assert_eq!(v["key"], "shift=3");

    // Long form with text output.
    let out = cli()
        .arg("--text")
        .arg(caesar.trim_end())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("Cipher: Monoalphabetic/Caesar"));
    assert!(stdout.contains("Key: shift=3"));
    assert!(stdout.contains(PLAIN));

    // Inline text conflicts with positional/--input file sources.
    let out = cli()
        .arg("-t")
        .arg("KHOOR")
        .arg(manifest_path("test_caesar.txt"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!out.stderr.is_empty());
}

#[test]
fn cli_reads_stdin_and_no_ml_disables_onnx_paths() {
    let caesar = fixture_caesar();
    let assert = cli()
        .arg("--json")
        .arg("--no-ml")
        .write_stdin(caesar.as_bytes())
        .assert()
        .success();
    let out = assert.get_output();
    let v = json_report(out);
    assert_eq!(v["plaintext"], PLAIN);
    assert_eq!(v["no_ml"], true);
    assert!(v["nlm_score"].is_null());
    assert!(v["fingerprint"]["ml_label"].is_null());
    let warnings = v["warnings"].as_array().unwrap();
    assert!(warnings
        .iter()
        .any(|w| w.as_str().unwrap().contains("ML paths disabled")));
}

#[test]
fn cli_ngram_order_override_clamp_and_invalid() {
    let path = manifest_path("test_caesar.txt");
    let out = cli()
        .arg(&path)
        .arg("--ngram-order")
        .arg("6")
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success());
    let v = json_report(&out);
    assert_eq!(v["ngram_order"], 5);
    assert_eq!(v["plaintext"], PLAIN);
    assert!(v["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("deferred enhancement")));

    let out = cli()
        .arg(&path)
        .arg("--ngram-order")
        .arg("4")
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success());
    let v = json_report(&out);
    assert_eq!(v["ngram_order"], 4);
    assert_eq!(v["plaintext"], PLAIN);

    let out = cli()
        .arg(&path)
        .arg("--ngram-order")
        .arg("3")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("invalid n-gram order"), "stderr: {stderr}");
}

#[test]
fn cli_max_depth_one_on_composite_stays_at_one_layer() {
    let path = manifest_path("test_composite.txt");
    let out = cli()
        .arg(&path)
        .arg("--max-depth")
        .arg("1")
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let v = json_report(&out);
    assert!(v["layer_count"].as_u64().unwrap() <= 1);
    assert_ne!(v["layer_count"], 3);
    assert_ne!(v["plaintext"].as_str().unwrap(), PLAIN);
}

#[test]
fn cli_entropy_term_flag() {
    let path = manifest_path("test_caesar.txt");
    let out = cli()
        .arg(&path)
        .arg("--entropy-term")
        .arg("--json")
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let v = json_report(&out);
    assert_eq!(v["plaintext"], PLAIN);
    assert!(v["cipher"].as_str().unwrap().contains("Caesar"));
    assert!(v["confidence"].as_f64().unwrap() >= 0.8);
}

#[test]
fn cli_error_paths() {
    let out = cli()
        .arg(manifest_path("does_not_exist.txt"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!out.stderr.is_empty());

    // Empty stdin -> EmptyInput error.
    let assert = cli().arg("--json").write_stdin("").assert().failure();
    let stderr = String::from_utf8_lossy(&assert.get_output().stderr);
    assert!(stderr.contains("input is empty"), "stderr: {stderr}");
}
