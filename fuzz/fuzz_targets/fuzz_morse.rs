#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Only feed ASCII (the Morse decoder expects ASCII input)
    if data.iter().any(|&b| b > 127) {
        return;
    }
    let text = std::str::from_utf8(data).unwrap();

    // Run the Morse decoder. Must not panic.
    let result = ciphercrack::encoding::morse::detect_and_decode(text);
    // Accept either Some(decoded) or None. No panics.
    let _ = result;
});
