//! Recursive encoding detection and decoding.
//!
//! Peels off Base64 / hex / binary / Morse layers (first match wins in that
//! order), up to a recursion depth of 3. The returned stack lists the encodings
//! from outermost to innermost.

pub mod base64;
pub mod binary;
pub mod hex;
pub mod morse;

use serde::Serialize;

/// Maximum number of encoding layers peeled.
pub const MAX_ENCODING_DEPTH: usize = 3;

/// Encodings recognised by the detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum EncodingType {
    Base64,
    Hex,
    Binary,
    Morse,
}

impl EncodingType {
    pub fn name(self) -> &'static str {
        match self {
            EncodingType::Base64 => "Base64",
            EncodingType::Hex => "Hex",
            EncodingType::Binary => "Binary",
            EncodingType::Morse => "Morse",
        }
    }
}

/// True for ASCII printable bytes plus tab/newline/carriage return.
pub(crate) fn is_text_like_bytes(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|&b| (0x20..=0x7e).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
}

/// Convert arbitrary bytes to a string without losing information.
///
/// Valid UTF-8 is kept as UTF-8. Otherwise every byte is mapped to the char
/// with the same code point (0x00..=0xFF), which is reversible for the XOR
/// solver (see `solvers::xor::text_to_bytes`).
pub fn bytes_to_lossless_string(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => bytes.iter().map(|&b| b as char).collect(),
    }
}

/// Try to peel one encoding layer. Order is significant: Base64, Hex, Binary, Morse.
pub fn detect_one(input: &str) -> Option<(Vec<u8>, EncodingType)> {
    if let Some(bytes) = base64::detect_and_decode(input) {
        return Some((bytes, EncodingType::Base64));
    }
    if let Some(bytes) = hex::detect_and_decode(input) {
        return Some((bytes, EncodingType::Hex));
    }
    if let Some(bytes) = binary::detect_and_decode(input) {
        return Some((bytes, EncodingType::Binary));
    }
    if let Some(bytes) = morse::detect_and_decode(input) {
        return Some((bytes, EncodingType::Morse));
    }
    None
}

/// Recursively peel encoding layers from `input`.
///
/// Returns the innermost text and the stack of encodings that were removed
/// (outermost first). Recursion is capped at [`MAX_ENCODING_DEPTH`].
pub fn decode_recursively(input: &str) -> (String, Vec<EncodingType>) {
    let mut current = input.trim_end().to_string();
    let mut stack = Vec::new();
    for _ in 0..MAX_ENCODING_DEPTH {
        // Only pure-ASCII (or byte-string) inputs can be encodings; non-ASCII
        // text is never stripped by the detector heuristics anyway.
        match detect_one(&current) {
            Some((bytes, enc)) => {
                // Preserve the decoded payload byte-for-byte. In particular a
                // transposition ciphertext may legitimately begin or end with
                // whitespace; trimming it here would corrupt the ciphertext.
                let decoded = bytes_to_lossless_string(&bytes);
                if decoded.trim().is_empty() || decoded == current {
                    break;
                }
                stack.push(enc);
                current = decoded;
            }
            None => break,
        }
    }
    (current, stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_base64_of_hex_of_text() {
        let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG";
        let inner = hex::encode(text.as_bytes());
        let outer = base64::encode(inner.as_bytes());
        let (decoded, stack) = decode_recursively(&outer);
        assert_eq!(decoded, text);
        assert_eq!(stack, vec![EncodingType::Base64, EncodingType::Hex]);
    }

    #[test]
    fn decodes_three_layers() {
        let text = "HELLO WORLD";
        let m = morse::encode(text).unwrap();
        let b = binary::encode(m.as_bytes());
        let h = hex::encode(b.as_bytes());
        let (decoded, stack) = decode_recursively(&h);
        assert_eq!(decoded, text);
        assert_eq!(
            stack,
            vec![EncodingType::Hex, EncodingType::Binary, EncodingType::Morse]
        );
    }

    #[test]
    fn caps_at_three_layers() {
        // four layers: base64(hex(base64(hex(text))))
        let text = "HELLO WORLD";
        let l1 = hex::encode(text.as_bytes());
        let l2 = base64::encode(l1.as_bytes());
        let l3 = hex::encode(l2.as_bytes());
        let l4 = base64::encode(l3.as_bytes());
        let (decoded, stack) = decode_recursively(&l4);
        assert_eq!(stack.len(), 3);
        assert_eq!(stack[0], EncodingType::Base64);
        assert_eq!(stack[1], EncodingType::Hex);
        assert_eq!(stack[2], EncodingType::Base64);
        // still hex of the innermost text, not fully peeled
        assert!(decoded.bytes().all(|b| b.is_ascii_hexdigit()));
    }

    #[test]
    fn plain_text_untouched() {
        let text = "The quick brown fox jumps over the lazy dog.";
        let (decoded, stack) = decode_recursively(text);
        assert_eq!(decoded, text);
        assert!(stack.is_empty());
    }
}
