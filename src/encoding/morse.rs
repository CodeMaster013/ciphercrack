//! Morse code layer detection / decoding (26 letters + 10 digits).

/// Convert a Morse pattern (dots/dashes) to its character.
pub fn pattern_to_char(pattern: &str) -> Option<char> {
    let ch = match pattern {
        ".-" => 'A',
        "-..." => 'B',
        "-.-." => 'C',
        "-.." => 'D',
        "." => 'E',
        "..-." => 'F',
        "--." => 'G',
        "...." => 'H',
        ".." => 'I',
        ".---" => 'J',
        "-.-" => 'K',
        ".-.." => 'L',
        "--" => 'M',
        "-." => 'N',
        "---" => 'O',
        ".--." => 'P',
        "--.-" => 'Q',
        ".-." => 'R',
        "..." => 'S',
        "-" => 'T',
        "..-" => 'U',
        "...-" => 'V',
        ".--" => 'W',
        "-..-" => 'X',
        "-.--" => 'Y',
        "--.." => 'Z',
        "-----" => '0',
        ".----" => '1',
        "..---" => '2',
        "...--" => '3',
        "....-" => '4',
        "....." => '5',
        "-...." => '6',
        "--..." => '7',
        "---.." => '8',
        "----." => '9',
        _ => return None,
    };
    Some(ch)
}

/// Convert a character to its Morse pattern (letters and digits only).
pub fn char_to_pattern(ch: char) -> Option<&'static str> {
    let up = ch.to_ascii_uppercase();
    let pattern = match up {
        'A' => ".-",
        'B' => "-...",
        'C' => "-.-.",
        'D' => "-..",
        'E' => ".",
        'F' => "..-.",
        'G' => "--.",
        'H' => "....",
        'I' => "..",
        'J' => ".---",
        'K' => "-.-",
        'L' => ".-..",
        'M' => "--",
        'N' => "-.",
        'O' => "---",
        'P' => ".--.",
        'Q' => "--.-",
        'R' => ".-.",
        'S' => "...",
        'T' => "-",
        'U' => "..-",
        'V' => "...-",
        'W' => ".--",
        'X' => "-..-",
        'Y' => "-.--",
        'Z' => "--..",
        '0' => "-----",
        '1' => ".----",
        '2' => "..---",
        '3' => "...--",
        '4' => "....-",
        '5' => ".....",
        '6' => "-....",
        '7' => "--...",
        '8' => "---..",
        '9' => "----.",
        _ => return None,
    };
    Some(pattern)
}

/// Return true when `input` is valid Morse code (symbols separated by spaces,
/// words separated by `/` or extra spacing).
pub fn detect_and_decode(input: &str) -> Option<Vec<u8>> {
    if input.trim().is_empty() {
        return None;
    }
    // Only dots, dashes, slashes and whitespace are allowed.
    if !input
        .chars()
        .all(|c| matches!(c, '.' | '-' | '/' | ' ' | '\t' | '\n' | '\r'))
    {
        return None;
    }
    let mut out = String::new();
    let mut symbols = 0usize;
    let mut pending_word_break = false;

    for token in input.split_whitespace() {
        // A token may contain slashes, e.g. "---/.--" (word break without spaces).
        let mut parts = token.split('/').peekable();
        let mut first_part = true;
        while let Some(part) = parts.next() {
            if !first_part {
                pending_word_break = true;
            }
            first_part = false;
            if part.is_empty() {
                if !out.is_empty() {
                    pending_word_break = true;
                }
                continue;
            }
            let ch = pattern_to_char(part)?;
            if pending_word_break {
                if !out.ends_with(' ') {
                    out.push(' ');
                }
                pending_word_break = false;
            }
            out.push(ch);
            symbols += 1;
        }
        if token.ends_with('/') {
            pending_word_break = true;
        }
        // Words may also be separated by multiple spaces.
        if input.contains("  ") {
            pending_word_break = true;
        }
    }
    if symbols == 0 || out.is_empty() {
        return None;
    }
    Some(out.trim().to_string().into_bytes())
}

/// Encode text as Morse code (letters/digits; words separated by ` / `).
pub fn encode(text: &str) -> Option<String> {
    let mut words = Vec::new();
    for word in text.split_whitespace() {
        let mut parts = Vec::new();
        for ch in word.chars() {
            parts.push(char_to_pattern(ch)?);
        }
        words.push(parts.join(" "));
    }
    if words.is_empty() {
        None
    } else {
        Some(words.join(" / "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_sos() {
        let enc = encode("SOS HELP 123").unwrap();
        assert_eq!(
            detect_and_decode(&enc).unwrap(),
            b"SOS HELP 123".to_vec()
        );
    }

    #[test]
    fn rejects_invalid_patterns() {
        assert!(detect_and_decode(".... .... ....").is_none() == false);
        assert!(detect_and_decode("........").is_none());
        assert!(detect_and_decode("hello world").is_none());
        assert!(detect_and_decode(".-.-.-.-.-.-").is_none());
    }

    #[test]
    fn word_separator_slash() {
        assert_eq!(
            detect_and_decode(".... . .-.. .-.. --- / .-- --- .-. .-.. -..").unwrap(),
            b"HELLO WORLD".to_vec()
        );
    }
}
