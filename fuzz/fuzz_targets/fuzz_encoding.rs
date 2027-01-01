#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Convert to a lossless string (the same path the pipeline uses)
    let text = ciphercrack::encoding::bytes_to_lossless_string(data);

    // Run the full recursive encoding decode.
    // This must not panic, must not loop infinitely, and must
    // return either a valid decoded string or a clean Err.
    let (decoded, stack) = ciphercrack::encoding::decode_recursively(&text);
    // Invariants:
    // 1. decoded is a valid String (always true by construction)
    // 2. stack length <= 3 (MAX_ENCODING_DEPTH)
    // 3. decoded.len() <= text.len() * 2 (no encoding should expand by
    //    more than 2x)
    assert!(stack.len() <= 3);
    assert!(decoded.len() <= text.len() * 2);
});
