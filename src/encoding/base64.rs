//! Base64 layer detection / decoding.

use base64::Engine as _;

use super::is_text_like_bytes;

/// Return true when `input` looks like Base64 and decodes to printable text.
///
/// Heuristic (per the system specification):
/// - length (ignoring surrounding/internal whitespace) is a multiple of 4,
/// - only `[A-Za-z0-9+/=]` characters,
/// - contains at least one `+`, `/` or `=`,
/// - decodes to printable ASCII.
pub fn detect_and_decode(input: &str) -> Option<Vec<u8>> {
    let compact: String = input.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() < 8 || compact.len() % 4 != 0 {
        return None;
    }
    if !compact
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
    {
        return None;
    }
    if !compact
        .bytes()
        .any(|b| matches!(b, b'+' | b'/' | b'='))
    {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .ok()?;
    if bytes.is_empty() || !is_text_like_bytes(&bytes) {
        return None;
    }
    Some(bytes)
}

/// Standard Base64 encoding (test / tooling helper).
pub fn encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let text = b"Hello, World! This is a test.";
        let enc = encode(text);
        assert_eq!(detect_and_decode(&enc).unwrap(), text);
    }

    #[test]
    fn rejects_plain_text_without_symbols() {
        assert!(detect_and_decode("THEQUICKBROWNFOX").is_none());
    }

    #[test]
    fn rejects_non_printable_payload() {
        let enc = encode(&[0u8, 1, 2, 3, 4, 5, 6, 7]);
        assert!(detect_and_decode(&enc).is_none());
    }
}
