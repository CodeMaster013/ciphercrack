//! Integration tests for encoding detection/decoding and input preparation.

use ciphercrack::encoding::{
    self, base64, binary, hex, morse, EncodingType, MAX_ENCODING_DEPTH,
};
use ciphercrack::prepare_input;

const SAMPLE: &str = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG";

#[test]
fn each_encoding_round_trips() {
    let b64 = base64::encode(SAMPLE.as_bytes());
    assert_eq!(
        base64::detect_and_decode(&b64).unwrap(),
        SAMPLE.as_bytes()
    );
    assert_eq!(
        encoding::detect_one(&b64),
        Some((SAMPLE.as_bytes().to_vec(), EncodingType::Base64))
    );

    let hx = hex::encode(SAMPLE.as_bytes());
    assert_eq!(hex::detect_and_decode(&hx).unwrap(), SAMPLE.as_bytes());
    assert_eq!(
        encoding::detect_one(&hx),
        Some((SAMPLE.as_bytes().to_vec(), EncodingType::Hex))
    );

    let bits = binary::encode(SAMPLE.as_bytes());
    assert_eq!(binary::detect_and_decode(&bits).unwrap(), SAMPLE.as_bytes());
    assert_eq!(
        encoding::detect_one(&bits),
        Some((SAMPLE.as_bytes().to_vec(), EncodingType::Binary))
    );

    let m = morse::encode("SOS HELP 123").unwrap();
    assert_eq!(morse::detect_and_decode(&m).unwrap(), b"SOS HELP 123");
    assert_eq!(
        encoding::detect_one(&m),
        Some((b"SOS HELP 123".to_vec(), EncodingType::Morse))
    );
}

#[test]
fn detection_priority_and_recursive_stack_order() {
    let inner = hex::encode(SAMPLE.as_bytes());
    let outer = base64::encode(inner.as_bytes());
    let (decoded, stack) = encoding::decode_recursively(&outer);
    assert_eq!(decoded, SAMPLE);
    assert_eq!(stack, vec![EncodingType::Base64, EncodingType::Hex]);

    let m = morse::encode("HELLO WORLD").unwrap();
    let b = binary::encode(m.as_bytes());
    let h = hex::encode(b.as_bytes());
    let (decoded, stack) = encoding::decode_recursively(&format!("{h}\n"));
    assert_eq!(decoded, "HELLO WORLD");
    assert_eq!(
        stack,
        vec![
            EncodingType::Hex,
            EncodingType::Binary,
            EncodingType::Morse
        ]
    );
    assert_eq!(stack.len(), 3);
}

#[test]
fn recursion_is_capped_at_three_layers() {
    let l1 = hex::encode(SAMPLE.as_bytes());
    let l2 = base64::encode(l1.as_bytes());
    let l3 = hex::encode(l2.as_bytes());
    let l4 = base64::encode(l3.as_bytes());
    let (decoded, stack) = encoding::decode_recursively(&l4);
    assert_eq!(MAX_ENCODING_DEPTH, 3);
    assert_eq!(stack.len(), 3);
    assert_eq!(
        stack,
        vec![
            EncodingType::Base64,
            EncodingType::Hex,
            EncodingType::Base64
        ]
    );
    // The innermost remaining layer is still the hex encoding of SAMPLE.
    assert_eq!(decoded, l1);
}

#[test]
fn plain_and_invalid_inputs_are_not_decoded() {
    let (decoded, stack) = encoding::decode_recursively("The quick brown fox.");
    assert_eq!(decoded, "The quick brown fox.");
    assert!(stack.is_empty());

    assert!(base64::detect_and_decode("THEQUICKBROWNFOX").is_none());
    assert!(base64::detect_and_decode("").is_none());
    assert!(hex::detect_and_decode("abc").is_none());
    assert!(hex::detect_and_decode("zz").is_none());
    assert!(binary::detect_and_decode("0101201").is_none());
    assert!(binary::detect_and_decode("00000000").is_none());
    assert!(morse::detect_and_decode("hello world").is_none());
    assert!(morse::detect_and_decode("........").is_none());
    assert!(encoding::detect_one("plain English text").is_none());
}

#[test]
fn prepare_input_preserves_transposition_whitespace_and_raw_bytes() {
    // Leading whitespace can be a real transposition ciphertext character;
    // only trailing file newlines are stripped.
    let (prepared, stack) = prepare_input("  hvlcldas  \n");
    assert_eq!(prepared, "  hvlcldas");
    assert!(stack.is_empty());

    // Encoding layers are peeled recursively and reported outermost-first.
    let h = hex::encode(SAMPLE.as_bytes());
    let (prepared, stack) = prepare_input(&format!("{h}\n"));
    assert_eq!(prepared, SAMPLE);
    assert_eq!(stack, vec![EncodingType::Hex]);

    // Non-printable raw bytes (e.g. XOR ciphertext) must survive untouched.
    let raw: String = "\u{1}\u{2}\u{7f}\u{0a}".to_string();
    let (prepared, stack) = prepare_input(&raw);
    assert_eq!(prepared, raw);
    assert!(stack.is_empty());
}
