//! Binary (0/1 digit) layer detection / decoding.

use super::is_text_like_bytes;

fn compact_bits(input: &str) -> Option<Vec<u8>> {
    let mut bits = Vec::new();
    for c in input.chars() {
        if c.is_whitespace() {
            continue;
        }
        match c {
            '0' => bits.push(0),
            '1' => bits.push(1),
            _ => return None,
        }
    }
    if bits.is_empty() {
        None
    } else {
        Some(bits)
    }
}

fn decode_8(bits: &[u8]) -> Vec<u8> {
    bits.chunks_exact(8)
        .map(|chunk| chunk.iter().fold(0u8, |acc, &b| (acc << 1) | b))
        .collect()
}

fn decode_7(bits: &[u8]) -> Vec<u8> {
    bits.chunks_exact(7)
        .map(|chunk| chunk.iter().fold(0u8, |acc, &b| (acc << 1) | b))
        .collect()
}

/// Return true when `input` is 8-bit (or 7-bit) binary whose decoded bytes are
/// printable text.
pub fn detect_and_decode(input: &str) -> Option<Vec<u8>> {
    let bits = compact_bits(input)?;
    if bits.len() >= 8 && bits.len() % 8 == 0 {
        let bytes = decode_8(&bits);
        if !bytes.is_empty() && is_text_like_bytes(&bytes) {
            return Some(bytes);
        }
    }
    if bits.len() >= 7 && bits.len() % 7 == 0 {
        let bytes = decode_7(&bits);
        if !bytes.is_empty() && is_text_like_bytes(&bytes) {
            return Some(bytes);
        }
    }
    None
}

/// 8-bit binary encoding (test / tooling helper).
pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 9);
    for &b in bytes {
        for i in (0..8).rev() {
            out.push(if (b >> i) & 1 == 1 { '1' } else { '0' });
        }
        out.push(' ');
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_8bit() {
        let text = b"Hello";
        let enc = encode(text);
        assert_eq!(detect_and_decode(&enc).unwrap(), text);
    }

    #[test]
    fn round_trip_7bit() {
        // "HI" in 7-bit ASCII
        let bits = "10010001001001";
        assert_eq!(detect_and_decode(bits).unwrap(), b"HI");
    }

    #[test]
    fn rejects_non_printable() {
        assert!(detect_and_decode("00000000").is_none());
        assert!(detect_and_decode("00000001 00000010").is_none());
    }

    #[test]
    fn rejects_random_text() {
        assert!(detect_and_decode("0101201").is_none());
        assert!(detect_and_decode("hello").is_none());
    }
}
