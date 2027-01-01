#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = ciphercrack::encoding::bytes_to_lossless_string(data);

    // Invariant 1: valid UTF-8 input passes through unchanged
    if let Ok(utf8) = std::str::from_utf8(data) {
        assert_eq!(text, utf8);
        // Valid UTF-8 was preserved as-is, so its byte-to-char mapping is
        // not the Latin-1 fallback (multi-byte characters collapse to one
        // char). The mapping invariants below only apply to the fallback.
        return;
    }

    // Invariant 2: the fallback mapping is length-preserving
    assert_eq!(text.chars().count(), data.len());

    // Invariant 3: each non-UTF-8 byte maps to the char with the same
    // numeric value.
    for (byte, ch) in data.iter().zip(text.chars()) {
        assert_eq!(ch as u32, *byte as u32);
    }
});
