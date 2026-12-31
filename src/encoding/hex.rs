//! Hexadecimal layer detection / decoding (via `data-encoding`).

use super::is_text_like_bytes;

/// Return true when `input` looks like a hex-encoded payload.
///
/// Heuristic:
/// - whitespace is ignored,
/// - length is even and at least 2,
/// - only `[0-9a-fA-F]`,
/// - the decoded bytes must be text-like, **or** the input must be at least
///   8 hex digits, contain at least one `a-f` letter and decode to non-text
///   bytes (i.e. likely a hex-encoded binary ciphertext such as XOR output).
///   The second clause prevents short English words like "cafe" from being
///   misdetected while still allowing hex-wrapped XOR ciphertexts.
pub fn detect_and_decode(input: &str) -> Option<Vec<u8>> {
    let compact: String = input.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() < 2 || compact.len() % 2 != 0 {
        return None;
    }
    if !compact.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bytes = data_encoding::HEXLOWER_PERMISSIVE
        .decode(compact.as_bytes())
        .ok()?;
    if bytes.is_empty() {
        return None;
    }
    if is_text_like_bytes(&bytes) {
        return Some(bytes);
    }
    let has_hex_letter = compact
        .bytes()
        .any(|b| matches!(b, b'a'..=b'f' | b'A'..=b'F'));
    if compact.len() >= 8 && has_hex_letter {
        Some(bytes)
    } else {
        None
    }
}

/// Lower-case hex encoding (test / tooling helper).
pub fn encode(bytes: &[u8]) -> String {
    data_encoding::HEXLOWER.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_ascii() {
        let text = b"Attack at dawn!";
        let enc = encode(text);
        assert_eq!(detect_and_decode(&enc).unwrap(), text);
        assert_eq!(detect_and_decode(&enc.to_uppercase()).unwrap(), text);
    }

    #[test]
    fn rejects_short_non_text_words() {
        assert!(detect_and_decode("cafe").is_none());
        assert!(detect_and_decode("face").is_none());
        // "deadbeef" is long enough and contains hex letters: raw bytes accepted
        assert_eq!(detect_and_decode("deadbeef").unwrap(), vec![0xde, 0xad, 0xbe, 0xef]);
    }

    #[test]
    fn rejects_plain_english() {
        assert!(detect_and_decode("Hello world").is_none());
        assert!(detect_and_decode("abc").is_none());
    }
}
