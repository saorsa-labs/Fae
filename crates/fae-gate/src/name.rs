//! How a confirmation shows the name that the owner has given to an agent.

use fae_membrane::{escape_for_display, looks_latin};

/// `name` in double quotes, with everything escaped that could pass for the end of the quotes
/// or for another name.
///
/// Left as they are: printable ASCII except `"` and `\`, accented Latin letters, and Chinese,
/// Japanese and Korean ones. So are the letters and digits of other scripts in a name without
/// Latin letters, if at least one of those letters does not pass for a Latin one. Escaped is
/// all the rest:
///
/// - whatever [`escape_for_display`] escapes, such as control and bidirectional characters
/// - quotation marks, brackets, blanks and other symbols outside ASCII, and combining marks
/// - an apostrophe that is not inside a word, because two of them pass for a quotation mark
/// - other scripts beside Latin letters, or where all of their letters pass for Latin ones
///
/// The name is only there to help the owner recognise the agent id beside it.
pub fn quoted_name(name: &str) -> String {
    let other_script = !name.chars().any(is_latin)
        && name
            .chars()
            .any(|c| c.is_alphabetic() && !is_east_asian(c) && !looks_latin(c));
    let mut out = String::from('"');
    let mut before: Option<char> = None;
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        let after = chars.peek().copied();
        let keep = match c {
            '"' => false,
            '\'' | '’' => {
                before.is_some_and(char::is_alphanumeric)
                    && after.is_some_and(char::is_alphanumeric)
            }
            ' '..='~' => true,
            _ => is_latin(c) || is_east_asian(c) || (other_script && c.is_alphanumeric()),
        };
        if keep {
            // Still needed for a backslash, and for letters that are invisible, such as the
            // Hangul filler.
            out.push_str(&escape_for_display(c.encode_utf8(&mut [0; 4])));
        } else if matches!(c, '"' | '\'') {
            out.extend(['\\', c]);
        } else {
            out.extend(c.escape_unicode());
        }
        before = Some(c);
    }
    out.push('"');
    out
}

/// A Latin letter, with or without an accent, that does not pass for another one. The gap in
/// the ranges leaves out the click letters, which pass for punctuation.
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
        || (matches!(c, 'À'..='ƿ' | 'Ǆ'..='ɏ' | 'Ḁ'..='ỿ') && c.is_alphabetic() && !looks_latin(c))
}

/// Kana, Chinese characters and Hangul syllables, which often stand beside Latin letters.
fn is_east_asian(c: char) -> bool {
    matches!(c, 'ぁ'..='ヿ' | '㐀'..='䶿' | '一'..='鿿' | '가'..='힣') && c.is_alphabetic()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_names_are_shown_as_they_are() {
        for name in [
            "Ann",
            "Ann Smith (work)",
            "O'Brien",
            "O’Brien",
            "Zoë",
            "Łukasz Żółć",
            "Nguyễn",
            "Анна",
            "Јасна",
            "Ελένη",
            "Ζωή",
            "Սոնա",
            "דנה",
            "عمر ٣",
            "田中 Ken",
            "김민준",
        ] {
            assert_eq!(quoted_name(name), format!("\"{name}\""));
        }
    }

    #[test]
    fn hostile_names_are_escaped() {
        for (name, shown) in [
            // The end of the quotes, and what passes for it.
            (r#"Ann", agent 00"#, r#""Ann\", agent 00""#),
            (r"Ann\", r#""Ann\\""#),
            ("Ann”", r#""Ann\u{201d}""#),
            ("Ann″", r#""Ann\u{2033}""#),
            ("Ann＂", r#""Ann\u{ff02}""#),
            ("Ann''", r#""Ann\'\'""#),
            ("Ann’’", r#""Ann\u{2019}\u{2019}""#),
            // What moves, hides or breaks text.
            ("Ann\n[ok]", r#""Ann\u{a}[ok]""#),
            ("\u{1b}[2JAnn", r#""\u{1b}[2JAnn""#),
            ("\u{202e}nnA", r#""\u{202e}nnA""#),
            ("A\u{200b}nn", r#""A\u{200b}nn""#),
            ("Ann\u{a0}", r#""Ann\u{a0}""#),
            ("Ann\u{3164}", r#""Ann\u{3164}""#),
            ("한\u{3164}", r#""한\u{3164}""#),
            ("Ann\u{338}", r#""Ann\u{338}""#),
            // Letters that pass for others: Cyrillic, Greek, IPA, styled, and only lookalikes.
            ("Аnn", r#""\u{410}nn""#),
            ("Αnn", r#""\u{391}nn""#),
            ("Ann ɡ", r#""Ann \u{261}""#),
            ("Ann ǃ", r#""Ann \u{1c3}""#),
            ("𝐀nn", r#""\u{1d400}nn""#),
            ("Ａｎｎ", r#""\u{ff21}\u{ff4e}\u{ff4e}""#),
            ("Сосо", r#""\u{421}\u{43e}\u{441}\u{43e}""#),
            ("Со 田", r#""\u{421}\u{43e} 田""#),
            ("\u{408}ое", r#""\u{408}\u{43e}\u{435}""#),
            ("\u{4c0}а", r#""\u{4c0}\u{430}""#),
            ("\u{396}ΟΕ", r#""\u{396}\u{39f}\u{395}""#),
            ("\u{3f9}ο", r#""\u{3f9}\u{3bf}""#),
            ("\u{54d}ո", r#""\u{54d}\u{578}""#),
        ] {
            assert_eq!(quoted_name(name), shown, "{name:?}");
        }
    }
}
