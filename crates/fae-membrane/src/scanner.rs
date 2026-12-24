use std::sync::OnceLock;

use regex::Regex;

use crate::taint::{is_dangerous_display_char, narrow_fullwidth};

/// Sensitivity severity reached by the linear-time secret scanner.
///
/// Unlike `DataTier`, `Severity` is a linear scale (`Normal < SensitiveInline <
/// LikelyCredential < HighlySensitive`) used for threshold checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Normal = 0,
    SensitiveInline = 1,
    LikelyCredential = 2,
    HighlySensitive = 3,
}

/// Structured secret-scan result. Carries static rule labels only — never matched text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanResult {
    pub severity: Severity,
    pub labels: Vec<&'static str>,
}

impl ScanResult {
    /// True if any rule matched.
    pub fn contains_sensitive_content(&self) -> bool {
        self.severity != Severity::Normal
    }

    /// Threshold for blocking delegation (`>= SensitiveInline`).
    pub fn should_block_delegation(&self) -> bool {
        self.severity >= Severity::SensitiveInline
    }

    /// Threshold for blocking remote egress (`>= LikelyCredential`, `one_time_code`,
    /// or `credential_phrase`).
    pub fn should_block_remote_egress(&self) -> bool {
        self.severity >= Severity::LikelyCredential
            || self.labels.contains(&"one_time_code")
            || self.labels.contains(&"credential_phrase")
    }
}

/// Outcome of storage redaction.
///
/// High-severity secrets (private keys, seed phrases, passphrases/passwords, SSH
/// keys), one-time codes, and credential phrases return `Withheld` so multi-word
/// passphrases, seed words, backup/recovery codes, or OTP digits can never
/// survive partial masking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Redacted {
    Clean(String),
    Masked(String),
    Withheld,
}

struct RawRule {
    label: &'static str,
    severity: Severity,
    pattern: &'static str,
}

struct CompiledRule {
    label: &'static str,
    severity: Severity,
    regex: Regex,
    /// For texts with hidden characters, see [`seen_through`].
    gapped: Regex,
}

const OPAQUE_TOKEN: &str = "long_opaque_token";

// 14 linear-time (ReDoS-safe) secret detection rules.
// Patterns use only features supported by Rust's linear-time `regex` engine
// (no lookaround, no backreferences) and are compiled fail-closed once.
const RAW_RULES: &[RawRule] = &[
    RawRule {
        label: "private_key_block",
        severity: Severity::HighlySensitive,
        pattern: r"(?i)-----BEGIN (?:RSA |DSA |EC |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY(?: BLOCK)?-----",
    },
    RawRule {
        label: "seed_phrase",
        severity: Severity::HighlySensitive,
        pattern: r"(?i)\b(?:seed phrase|recovery phrase|mnemonic phrase|wallet seed)\b",
    },
    RawRule {
        label: "password_assignment",
        severity: Severity::HighlySensitive,
        pattern: r#"(?i)(?:^|[\s"'{\[,;(?&:/<])(?:my |the |[a-z0-9_-]+[_-])?(?:password|passphrase|passwd|pin|private[_ -]?key)["']?\s*(?:is|=|:)\s*["']?[^\s,;}"')&<>]+"#,
    },
    RawRule {
        label: "api_key_assignment",
        severity: Severity::LikelyCredential,
        pattern: r#"(?i)(?:^|[\s"'{\[,;(?&:/<])(?:my |the |[a-z0-9_-]+[_-])?(?:api[_ -]?key|access[_ -]?token|auth[_ -]?token|bearer[_ -]?token|secret[_ -]?key|client[_ -]?secret)["']?\s*(?:is|=|:)\s*["']?[^\s,;}"')&<>]+"#,
    },
    RawRule {
        label: "url_credentials",
        severity: Severity::LikelyCredential,
        pattern: r"(?i)://[^/\s:@]+:[^/\s@]+@",
    },
    RawRule {
        label: "openai_key",
        severity: Severity::LikelyCredential,
        pattern: r"(?i)\b(?:sk-[A-Za-z0-9_-]{12,}|sk_live_[A-Za-z0-9]{12,})\b",
    },
    RawRule {
        label: "github_token",
        severity: Severity::LikelyCredential,
        pattern: r"(?i)\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{22,})\b",
    },
    RawRule {
        label: "slack_token",
        severity: Severity::LikelyCredential,
        pattern: r"(?i)\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
    },
    RawRule {
        label: "google_key",
        severity: Severity::LikelyCredential,
        pattern: r"(?i)\bAIza[0-9A-Za-z\-_]{20,}\b",
    },
    RawRule {
        label: "aws_access_key",
        severity: Severity::LikelyCredential,
        pattern: r"\bA[KS]IA[0-9A-Z]{16}\b",
    },
    RawRule {
        label: "ssh_key",
        severity: Severity::HighlySensitive,
        pattern: r"(?i)\bssh-(?:rsa|ed25519|ecdsa)\s+[A-Za-z0-9+/=]{20,}",
    },
    RawRule {
        label: "one_time_code",
        severity: Severity::SensitiveInline,
        pattern: r"(?i)\b(?:one[- ]time code|verification code|otp|2fa code|totp|mfa code)\b",
    },
    RawRule {
        label: "credential_phrase",
        severity: Severity::SensitiveInline,
        pattern: r"(?i)\b(?:login token|session token|cookie value|backup code|recovery code)\b",
    },
    RawRule {
        label: OPAQUE_TOKEN,
        severity: Severity::LikelyCredential,
        pattern: r"\b[A-Za-z0-9+/=_-]{40,}\b",
    },
];

/// Returns true for benign 64-hex `AgentId`s or 40-hex commit SHAs that should
/// not false-positive as `long_opaque_token` when not part of a key assignment.
fn is_benign_hex_identifier(matched: &str) -> bool {
    (matched.len() == 64 || matched.len() == 40)
        && matched
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether `rule` matches a [`view`] of a text.
fn rule_matches(rule: &CompiledRule, view: &str) -> bool {
    let regex = if view.contains(GAP) {
        &rule.gapped
    } else {
        &rule.regex
    };
    if rule.label == OPAQUE_TOKEN {
        regex
            .find_iter(view)
            .any(|m| !is_benign_hex_identifier(&m.as_str().replace(GAP, "")))
    } else {
        regex.is_match(view)
    }
}

fn compile_rules(raw: &[RawRule]) -> Result<Vec<CompiledRule>, String> {
    let mut compiled = Vec::with_capacity(raw.len());
    for rule in raw {
        let compile = |pattern: &str| {
            Regex::new(pattern).map_err(|e| format!("rule {:?} failed to compile: {e}", rule.label))
        };
        let regex = compile(rule.pattern)?;
        let gapped = compile(&seen_through(rule.pattern)?)?;
        compiled.push(CompiledRule {
            label: rule.label,
            severity: rule.severity,
            regex,
            gapped,
        });
    }
    if compiled.len() != raw.len() {
        return Err("rule table count mismatch".to_owned());
    }
    Ok(compiled)
}

fn compiled_rules() -> &'static [CompiledRule] {
    static RULES: OnceLock<Vec<CompiledRule>> = OnceLock::new();
    RULES.get_or_init(|| match compile_rules(RAW_RULES) {
        Ok(rules) => rules,
        Err(err) => {
            eprintln!("FATAL: fae-membrane secret rule table failed to compile: {err}");
            std::process::abort();
        }
    })
}

/// Stands for hidden characters in the view that [`seen_through`] patterns are for. It is
/// hidden itself, so in a view it never comes from the text.
const GAP: char = '\u{1}';

/// Rewrite `pattern` so that each [`GAP`] in a text counts both as nothing and as a space,
/// whichever makes it match. A text can need both, as in `back\u{1}up\u{1}code`.
///
/// Relies on what [`view`] ensures: a gap is never next to whitespace, another gap, or an
/// end of the text. Knows only the syntax used in [`RAW_RULES`], and fails on any other
/// kind of group. The result is still an ordinary linear-time pattern.
fn seen_through(pattern: &str) -> Result<String, String> {
    let mut out = String::with_capacity(pattern.len() * 8);
    let mut rest = pattern;
    while let Some(c) = rest.chars().next() {
        let len = match c {
            '(' if rest.starts_with("(?:") => Some(3),
            '(' if rest.starts_with("(?i)") => Some(4),
            '(' => None,
            '{' => rest.find('}').map(|end| end + 1),
            '[' => class_len(rest),
            '\\' => rest.chars().nth(1).map(|escaped| 1 + escaped.len_utf8()),
            _ => Some(c.len_utf8()),
        };
        let (token, tail) = len
            .and_then(|len| rest.split_at_checked(len))
            .ok_or_else(|| format!("unsupported syntax at {rest:?}"))?;
        rest = tail;
        match token {
            _ if matches!(c, '(' | ')' | '{' | '|' | '?' | '*' | '+' | '^') => out.push_str(token),
            r"\b" => out.push_str(r"(?:\b|\x01\b)"),
            // A negated class must not take a gap for a visible character.
            _ if token.starts_with("[^") => {
                out.push_str(r"(?:\x01?[^\x01");
                out.push_str(&token[2..]);
                out.push(')');
            }
            _ => {
                let takes_space = token.contains(' ') || token.contains(r"\s");
                out.push_str(r"(?:\x01?");
                out.push_str(token);
                out.push_str(if takes_space { r"|\x01)" } else { ")" });
            }
        }
    }
    Ok(out)
}

/// Length of the character class that `pattern` starts with.
fn class_len(pattern: &str) -> Option<usize> {
    let mut escaped = false;
    for (at, c) in pattern.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            ']' => return Some(at + 1),
            _ => {}
        }
    }
    None
}

/// True for characters that a reader does not see, or sees as a blank, but that are not
/// whitespace: whatever the display escapes, the blank Braille pattern, the placeholder for
/// an embedded object, the Khitan filler, and the musical null notehead.
fn is_hidden(c: char) -> bool {
    matches!(c, '\u{2800}' | '\u{fffc}' | '\u{16fe4}' | '\u{1d159}')
        || (is_dangerous_display_char(c) && !c.is_whitespace())
}

/// True for the marks (`Mn` and `Me`) that are drawn over the letter before them, in the
/// blocks for Latin, Cyrillic, Greek and symbols, and in the commonest other scripts. Vowel
/// signs that take up room of their own are not needed: they do not pass for nothing.
const fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{300}'..='\u{36f}'
            | '\u{483}'..='\u{489}'
            | '\u{591}'..='\u{5bd}'
            | '\u{5bf}'
            | '\u{5c1}'..='\u{5c2}'
            | '\u{5c4}'..='\u{5c5}'
            | '\u{5c7}'
            | '\u{610}'..='\u{61a}'
            | '\u{64b}'..='\u{65f}'
            | '\u{670}'
            | '\u{6d6}'..='\u{6dc}'
            | '\u{6df}'..='\u{6e4}'
            | '\u{6e7}'..='\u{6e8}'
            | '\u{6ea}'..='\u{6ed}'
            | '\u{900}'..='\u{902}'
            | '\u{93c}'
            | '\u{941}'..='\u{948}'
            | '\u{94d}'
            | '\u{951}'..='\u{957}'
            | '\u{e31}'
            | '\u{e34}'..='\u{e3a}'
            | '\u{e47}'..='\u{e4e}'
            | '\u{1ab0}'..='\u{1ace}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20f0}'
            | '\u{302a}'..='\u{302d}'
            | '\u{3099}'..='\u{309a}'
            | '\u{a66f}'..='\u{a672}'
            | '\u{a674}'..='\u{a67d}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

/// The letter `offset` places into an alphabet written as A to Z, then a to z.
fn latin_letter(offset: u32) -> Option<char> {
    match offset {
        0..=25 => char::from_u32('A' as u32 + offset),
        26..=51 => char::from_u32('a' as u32 + offset - 26),
        _ => None,
    }
}

/// The plain character for one that is only another style of it: mathematical, or
/// in a circle, square or parentheses. Also makes one hyphen, one colon and one equals sign
/// out of those that look the same. Regional indicators are left alone, because they make up flags.
fn unstyled(c: char) -> Option<char> {
    let code = c as u32;
    Some(match c {
        '\u{58a}' | '\u{2010}'..='\u{2015}' | '\u{2212}' | '\u{fe63}' => '-',
        '\u{2236}' | '\u{a789}' | '\u{fe13}' | '\u{fe55}' => ':',
        '\u{fe66}' => '=',
        // Mathematical letters: 13 styles of Latin, 5 of Greek, 5 of digits. Greek has 25
        // code points from capital alpha to omega, nabla, 25 small letters, and 7 others.
        // The capitals have a second theta where the Greek block has nothing.
        '\u{1d400}'..='\u{1d6a3}' => latin_letter((code - 0x1d400) % 52)?,
        '\u{1d6a4}' => 'i',
        '\u{1d6a5}' => 'j',
        '\u{1d6a8}'..='\u{1d7c9}' => match (code - 0x1d6a8) % 58 {
            17 => 'Θ',
            capital @ 0..=24 => char::from_u32(0x391 + capital)?,
            small @ 26..=50 => char::from_u32(0x3b1 + small - 26)?,
            _ => return None,
        },
        '\u{1d7ce}'..='\u{1d7ff}' => char::from_digit((code - 0x1d7ce) % 10, 10)?,
        // The mathematical letters that Unicode already had elsewhere.
        'ℬ' => 'B',
        'ℂ' | 'ℭ' => 'C',
        'ⅅ' => 'D',
        'ⅆ' => 'd',
        'ℰ' => 'E',
        'ℯ' | 'ⅇ' => 'e',
        'ℱ' => 'F',
        'ℊ' => 'g',
        'ℋ' | 'ℌ' | 'ℍ' => 'H',
        'ℎ' => 'h',
        'ℐ' | 'ℑ' => 'I',
        'ℹ' | 'ⅈ' => 'i',
        'ⅉ' => 'j',
        'ℒ' => 'L',
        'ℓ' => 'l',
        'ℳ' => 'M',
        'ℕ' => 'N',
        'ℴ' => 'o',
        'ℙ' => 'P',
        'ℚ' => 'Q',
        'ℛ' | 'ℜ' | 'ℝ' => 'R',
        'ℤ' | 'ℨ' => 'Z',
        // Enclosed ones. Numbers from 10 are left alone.
        '\u{2460}'..='\u{2468}' => char::from_digit(code - 0x2460 + 1, 10)?,
        '\u{24ea}' => '0',
        '\u{249c}'..='\u{24b5}' => latin_letter(code - 0x249c + 26)?,
        '\u{24b6}'..='\u{24e9}' => latin_letter(code - 0x24b6)?,
        '\u{1f110}'..='\u{1f129}' => latin_letter(code - 0x1f110)?,
        '\u{1f130}'..='\u{1f149}' => latin_letter(code - 0x1f130)?,
        '\u{1f150}'..='\u{1f169}' => latin_letter(code - 0x1f150)?,
        '\u{1f170}'..='\u{1f189}' => latin_letter(code - 0x1f170)?,
        _ => return None,
    })
}

/// `c` without any style, see [`unstyled`]. Fullwidth ASCII counts as a style too.
fn plain(c: char) -> char {
    unstyled(c).unwrap_or_else(|| narrow_fullwidth(c))
}

/// `text` as the rules see it: each character made [`plain`], lookalike letters folded, each
/// run of whitespace made a single space, and each run of hidden characters a single
/// [`GAP`]. Next to whitespace, or at an end of the text, hidden characters change nothing
/// and are left out. So are soft hyphens and combining marks anywhere, because nobody takes
/// those for a space.
fn view(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut hidden = false;
    for c in text.chars() {
        match c {
            // Hidden too, but nobody reads it as a space.
            '\u{ad}' => {}
            // Before the marks: U+034F is both.
            _ if is_hidden(c) => hidden = true,
            _ if is_combining_mark(c) => {}
            _ if c.is_whitespace() => {
                hidden = false;
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            _ => {
                if std::mem::take(&mut hidden) && !out.is_empty() && !out.ends_with(' ') {
                    out.push(GAP);
                }
                out.push(plain(c));
            }
        }
    }
    fold_lookalikes(out)
}

/// Characters that begin an ANSI escape sequence: ESC, and the C1 controls that stand for ESC
/// and a letter.
const fn begins_escape(c: char) -> bool {
    matches!(
        c,
        '\u{1b}' | '\u{90}' | '\u{98}' | '\u{9b}' | '\u{9d}'..='\u{9f}'
    )
}

/// The length of the escape sequence that `text` begins with, and the string that it
/// carries, such as a window title or the target of a link.
///
/// An incomplete one is only as long as what introduces it, so that it hides nothing. Looks
/// no further than the next control character, which keeps many incomplete ones linear.
fn escape_sequence(text: &str) -> (usize, &str) {
    let mut chars = text.chars();
    // The C1 controls take two bytes, like ESC and a letter.
    let (kind, intro) = match chars.next() {
        Some('\u{90}') => ('P', 2),
        Some('\u{98}') => ('X', 2),
        Some('\u{9b}') => ('[', 2),
        Some('\u{9d}') => (']', 2),
        Some('\u{9e}') => ('^', 2),
        Some('\u{9f}') => ('_', 2),
        _ => match chars.next() {
            Some(kind @ ('P' | 'X' | '[' | ']' | '^' | '_')) => (kind, 2),
            _ => (' ', 1),
        },
    };
    let body = &text[intro..];
    let (rest, first_final) = match kind {
        '[' => (body.trim_start_matches(|c| matches!(c, '0'..='?')), '@'),
        ' ' => (body, '0'),
        _ => {
            let (string, rest) = body.split_at(body.find(char::is_control).unwrap_or(body.len()));
            return ["\u{7}", "\u{9c}", "\u{1b}\\"]
                .iter()
                .find(|end| rest.starts_with(**end))
                .map_or((intro, ""), |end| {
                    (intro + string.len() + end.len(), string)
                });
        }
    };
    // Intermediate characters, then a final one.
    let rest = rest.trim_start_matches(|c| matches!(c, ' '..='/'));
    if rest.starts_with(|c| (first_final..='~').contains(&c)) {
        (text.len() - rest.len() + 1, "")
    } else {
        (intro, "")
    }
}

/// `text` with each escape sequence made one [`GAP`], and the strings that were in them.
/// `None` if there are no sequences.
fn without_escape_sequences(text: &str) -> Option<(String, String)> {
    let mut rest = text;
    let (mut out, mut strings) = (String::new(), String::new());
    while let Some(at) = rest.find(begins_escape) {
        let (before, sequence) = rest.split_at(at);
        let (len, string) = escape_sequence(sequence);
        out.push_str(before);
        out.push(GAP);
        if !string.is_empty() {
            // No rule matches across a comma between spaces.
            strings.push_str(" , ");
            strings.push_str(string);
        }
        rest = &sequence[len..];
    }
    if out.is_empty() {
        return None;
    }
    out.push_str(rest);
    Some((out, strings))
}

/// The Latin letter that another one looks the same as. Deliberately small: it only has to
/// cover the words and token prefixes in the rules.
const fn latin_lookalike(c: char) -> Option<char> {
    Some(match c {
        // Cyrillic
        'а' => 'a',
        'е' => 'e',
        'о' => 'o',
        'р' => 'p',
        'с' => 'c',
        'у' => 'y',
        'х' => 'x',
        'к' => 'k',
        'і' => 'i',
        'ѕ' => 's',
        'һ' => 'h',
        'ӏ' => 'l',
        'ԁ' => 'd',
        'ԝ' => 'w',
        'А' => 'A',
        'В' => 'B',
        'Е' => 'E',
        'І' => 'I',
        'К' => 'K',
        'М' => 'M',
        'Н' => 'H',
        'О' => 'O',
        'Р' => 'P',
        'С' => 'C',
        'Ѕ' => 'S',
        'Т' => 'T',
        'У' => 'Y',
        'Х' => 'X',
        'Ԝ' => 'W',
        // Greek
        'α' => 'a',
        'ι' => 'i',
        'κ' => 'k',
        'ν' => 'v',
        'ο' => 'o',
        'ρ' => 'p',
        'υ' => 'u',
        'Α' => 'A',
        'Β' => 'B',
        'Ε' => 'E',
        'Η' => 'H',
        'Ι' => 'I',
        'Κ' => 'K',
        'Μ' => 'M',
        'Ν' => 'N',
        'Ο' => 'O',
        'Ρ' => 'P',
        'Τ' => 'T',
        'Υ' => 'Y',
        'Χ' => 'X',
        'ω' => 'w',
        // Armenian
        'օ' => 'o',
        'Օ' => 'O',
        // Latin alpha and script g, and small capitals
        'ɑ' => 'a',
        'ɡ' => 'g',
        'ᴀ' => 'a',
        'ʙ' => 'b',
        'ᴄ' => 'c',
        'ᴅ' => 'd',
        'ᴇ' => 'e',
        'ꜰ' => 'f',
        'ɢ' => 'g',
        'ʜ' => 'h',
        'ɪ' => 'i',
        'ᴊ' => 'j',
        'ᴋ' => 'k',
        'ʟ' => 'l',
        'ᴍ' => 'm',
        'ɴ' => 'n',
        'ᴏ' => 'o',
        'ᴘ' => 'p',
        'ʀ' => 'r',
        'ꜱ' => 's',
        'ᴛ' => 't',
        'ᴜ' => 'u',
        'ᴠ' => 'v',
        'ᴡ' => 'w',
        'ʏ' => 'y',
        'ᴢ' => 'z',
        // Dotless i, and Roman numerals
        'ı' | 'ⅰ' => 'i',
        'ⅴ' => 'v',
        'ⅹ' => 'x',
        'ⅼ' => 'l',
        'ⅽ' => 'c',
        'ⅾ' => 'd',
        'ⅿ' => 'm',
        'Ⅰ' => 'I',
        'Ⅴ' => 'V',
        'Ⅹ' => 'X',
        'Ⅼ' => 'L',
        'Ⅽ' => 'C',
        'Ⅾ' => 'D',
        'Ⅿ' => 'M',
        _ => return None,
    })
}

fn is_cyrillic_or_greek(c: char) -> bool {
    matches!(c, '\u{370}'..='\u{52f}' | '\u{1f00}'..='\u{1fff}') && c.is_alphabetic()
}

/// Fold lookalike letters to Latin, without misreading real Russian or Greek.
///
/// Of the words in the rules, only `ОТР`, a Russian broadcaster, is also a real word when
/// written wholly in lookalikes. So it is left alone if the text has any Cyrillic or Greek
/// letter that no Latin one looks like, unless what follows looks like a code.
fn fold_lookalikes(text: String) -> String {
    if !text.chars().any(|c| latin_lookalike(c).is_some()) {
        return text;
    }
    let really_foreign = text
        .chars()
        .any(|c| is_cyrillic_or_greek(c) && latin_lookalike(c).is_none());
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    let mut previous = "";
    for part in text.split_inclusive(|c: char| !c.is_alphanumeric()) {
        let word = part.trim_end_matches(|c: char| !c.is_alphanumeric());
        // In Cyrillic, then in Greek letters.
        let is_real_word = really_foreign
            && matches!(word, "\u{41e}\u{422}\u{420}" | "\u{39f}\u{3a4}\u{3a1}")
            && !code_follows(previous, &rest[word.len()..]);
        rest = &rest[part.len()..];
        if !word.is_empty() {
            previous = word;
        }
        if is_real_word {
            out.push_str(part);
        } else {
            out.extend(part.chars().map(|c| latin_lookalike(c).unwrap_or(c)));
        }
    }
    out
}

// Words are in lower case. Greek ones are there with and without the accent, which [`view`]
// drops if it is a separate character.

/// Words for a code.
const CODE_NOUNS: [&str; 5] = ["code", "код", "пароль", "κωδικός", "κωδικος"];

/// Words that introduce a code, but also anything else.
const COPULAS: [&str; 4] = ["is", "это", "είναι", "ειναι"];

/// Words that say something about the code before them. After a number, any other word is
/// taken for what it counts.
const AFTER_CODE: [&str; 27] = [
    "действует",
    "действителен",
    "действительна",
    "действительно",
    "истекает",
    "истечёт",
    "истечет",
    "годен",
    "активен",
    "работает",
    "никому",
    "не",
    "діє",
    "дійсний",
    "працює",
    "нікому",
    "ισχύει",
    "ισχυει",
    "λήγει",
    "ληγει",
    "μην",
    "valid",
    "expires",
    "active",
    "works",
    "never",
    "do",
];

const PHONE_WORDS: [&str; 7] = [
    "тел",
    "телефон",
    "τηλ",
    "τηλέφωνο",
    "τηλεφωνο",
    "tel",
    "phone",
];

/// True if `word` is one of `words`, whether or not it is capitalised, or has lookalikes for
/// some of its letters.
fn is_among(word: &str, words: &[&str]) -> bool {
    let fold = |c| latin_lookalike(c).unwrap_or(c);
    // The capital of a letter can have a lookalike that the small one does not have.
    let lower: String = word.to_lowercase().chars().map(fold).collect();
    let folded = word.chars().map(fold).collect::<String>().to_lowercase();
    words.iter().any(|known| {
        let known = || known.chars().map(fold);
        known().eq(lower.chars()) || known().eq(folded.chars())
    })
}

/// The groups of digits that `run` begins with, what joins them, and the rest of it.
///
/// They are joined by single spaces and hyphens, which can mix and then count as hyphens, or
/// by one of `./_` throughout. A hyphen can have a space on both sides.
fn digit_groups(run: &str) -> (Vec<&str>, Option<char>, &str) {
    let mut groups = Vec::new();
    let mut joint = None;
    let mut rest = run;
    loop {
        let digits = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        groups.push(&rest[..rest.len() - digits.len()]);
        rest = digits;
        let next = [
            (" - ", '-'),
            ("-", '-'),
            (" ", ' '),
            (".", '.'),
            ("/", '/'),
            ("_", '_'),
        ]
        .into_iter()
        .find_map(|(joint, kind)| Some((rest.strip_prefix(joint)?, kind)))
        .filter(|(tail, _)| tail.starts_with(|c: char| c.is_ascii_digit()));
        let Some((tail, kind)) = next else {
            break;
        };
        joint = match joint {
            None => Some(kind),
            Some(before) if before == kind => joint,
            Some(' ' | '-') if matches!(kind, ' ' | '-') => Some('-'),
            _ => break,
        };
        rest = tail;
    }
    (groups, joint, rest)
}

fn is_year(group: &str) -> bool {
    group.len() == 4 && (group.starts_with("19") || group.starts_with("20"))
}

/// True if 10 or more digits are as many as in a phone number, and begin like one: in
/// Russia, Ukraine or Greece, with or without the country code.
fn is_phone_shaped(digits: &str) -> bool {
    match digits.len() {
        10 => !digits.starts_with(['1', '3', '5', '7']),
        11 => digits.starts_with(['7', '8']),
        12 => digits.starts_with('3'),
        _ => false,
    }
}

/// True if `groups` can be a code, and not a date, a time, a price, a list, an IP address or a
/// phone number.
fn can_be_a_code(groups: &[&str], joint: Option<char>) -> bool {
    let digits = groups.concat();
    let shortest = groups.iter().map(|group| group.len()).min().unwrap_or(0);
    let equal = groups.iter().all(|group| group.len() == shortest);
    let dotted = matches!(joint, Some('.' | '/'));
    let is_ip = joint == Some('.')
        && groups.len() == 4
        && groups.iter().all(|group| group.parse::<u8>().is_ok());
    let grouped_like_one = if groups.len() == 1 {
        true
    } else if equal {
        !groups.iter().all(|group| is_year(group))
            && (shortest > 2 || (!dotted && digits.len() <= 8))
    } else {
        groups.len() == 2 && shortest > 1 && !dotted && !groups.iter().any(|group| is_year(group))
    };
    digits.len() >= 5 && grouped_like_one && !is_ip && !is_phone_shaped(&digits)
}

fn starts_with_digit(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_digit())
}

/// What the words around the number after `ОТР` say about it. `words` and `new_clause` are
/// only about what is between the two.
#[derive(Default)]
struct Lead {
    words: usize,
    /// One of [`CODE_NOUNS`] is there.
    named: bool,
    /// Or one of [`COPULAS`].
    introduced: bool,
    /// The number is said to be a phone number.
    phone: bool,
    new_clause: bool,
}

impl Lead {
    /// Returns it with the text from the number on. `previous` is the word before `ОТР`,
    /// and `text` what follows it. `None` without a number after at most three words.
    fn read<'a>(previous: &str, text: &'a str) -> Option<(Self, &'a str)> {
        let mut lead = Self {
            phone: is_among(previous, &PHONE_WORDS),
            ..Self::default()
        };
        let mut rest = text;
        loop {
            let (between, tail) = rest.split_at(rest.find(char::is_alphanumeric)?);
            lead.new_clause |= between.contains([',', ';', '.', '!', '?']);
            if starts_with_digit(tail) {
                lead.phone |= between.trim_end_matches([' ', '(', GAP]).ends_with('+');
                return Some((lead, tail));
            }
            if lead.words == 3 {
                return None;
            }
            lead.words += 1;
            let end = tail
                .find(|c: char| !c.is_alphanumeric())
                .unwrap_or(tail.len());
            let (word, tail) = tail.split_at(end);
            lead.phone |= is_among(word, &PHONE_WORDS);
            lead.note(word);
            rest = tail;
        }
    }

    /// Take in a word before or after the number.
    fn note(&mut self, word: &str) {
        self.named |= is_among(word, &CODE_NOUNS);
        self.introduced |= self.named || is_among(word, &COPULAS);
    }
}

/// The groups of `run` if it is a plain number for a code: 5 to 8 digits, whole or in equal
/// groups joined by single spaces and hyphens. Also says whether all of those are spaces.
fn plain_groups(run: &str) -> Option<(Vec<&str>, bool)> {
    let end = run
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, ' ' | '-')))
        .unwrap_or(run.len());
    // Up to the first separator that has no digit after it.
    let mut groups: Vec<&str> = run[..end]
        .split([' ', '-'])
        .take_while(|group| !group.is_empty())
        .collect();
    let first = groups.first()?.len();
    if first >= 5 {
        groups.truncate(1);
    } else if !groups.iter().all(|group| group.len() == first)
        || groups.iter().all(|group| is_year(group))
    {
        return None;
    }
    let digits = first * groups.len();
    let spaced = !run[..digits + groups.len() - 1].contains('-');
    (5..=8).contains(&digits).then_some((groups, spaced))
}

/// True if `groups` are those of a number such as `1 234 567`.
fn is_large_number(groups: &[&str]) -> bool {
    groups.len() > 1 && groups[0].len() <= 3 && groups[1..].iter().all(|group| group.len() == 3)
}

/// True if a number that is not a plain one says how many or how much, or is a range such as
/// `500-1500`. `counts` if what follows it can be counted.
fn is_count_or_range(lead: &Lead, groups: &[&str], joint: Option<char>, counts: bool) -> bool {
    let whole = groups.len() == 1;
    let hyphenated = !whole && joint == Some('-');
    let large = is_large_number(groups) && matches!(joint, Some(' ' | '.' | '-'));
    let longer = groups
        .last()
        .is_some_and(|last| last.len() > groups[0].len());
    let is_count = if lead.words == 0 {
        large && (longer || groups.len() > 2)
    } else {
        whole || large || hyphenated
    };
    let is_range = hyphenated && longer && lead.words > 0 && !lead.introduced;
    (counts && is_count) || is_range
}

/// True if `text`, which follows the word `ОТР`, begins with a one-time code: at least 5
/// digits, whole or in groups, directly or after up to three words. Fewer digits may be a
/// year or a time. `previous` is the word before `ОТР`.
///
/// Unless one of [`CODE_NOUNS`] or [`COPULAS`] is there, a number after other words is held
/// to more: 6 digits, in the same clause, and not a count, as in `120 500 viewers`.
///
/// [`plain_groups`] after at most two words are the usual case. Everything else is more often
/// no code, so it is also checked for what else such numbers are in prose.
fn code_follows(previous: &str, text: &str) -> bool {
    let Some((mut lead, rest)) = Lead::read(previous, text) else {
        return false;
    };
    let is_part = |c: char| c.is_ascii_digit() || matches!(c, ' ' | '-' | '.' | '/' | '_' | GAP);
    let (run, after) = rest.split_at(rest.find(|c| !is_part(c)).unwrap_or(rest.len()));
    let run = run.replace(GAP, "");
    let (mut groups, joint, mut tail) = digit_groups(&run);

    // The word after the number, if only spaces and hyphens are in between.
    let adjacent = tail.trim_matches([' ', '-']).is_empty();
    let next = after
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .filter(|word| adjacent && word.starts_with(char::is_alphabetic));
    if let Some(word) = next {
        lead.note(word);
    }
    let counts = !lead.named
        && next.is_some_and(|word| !is_among(word, &AFTER_CODE) && !is_among(word, &COPULAS));

    let whole = groups.first().is_some_and(|first| first.len() >= 5);
    if whole {
        tail = &run[groups[0].len()..];
        groups.truncate(1);
    }
    match plain_groups(&run).filter(|_| lead.words <= 2) {
        Some((plain, spaced)) => {
            let unintroduced = lead.words > 0 && !lead.introduced;
            if unintroduced && counts && spaced && is_large_number(&plain) {
                return false;
            }
            groups = plain;
        }
        None => {
            // More groups, a time or decimals follow.
            let goes_on = tail
                .strip_prefix(['-', '.', '/', '_'])
                .or_else(|| after.strip_prefix([',', ':']).filter(|_| tail.is_empty()))
                .is_some_and(starts_with_digit);
            let counts = counts
                || (!lead.named && adjacent && after.starts_with(['₽', '₴', '€', '$', '£', '%']));
            if lead.phone
                || goes_on
                || !can_be_a_code(&groups, joint)
                || is_count_or_range(&lead, &groups, joint, counts)
            {
                return false;
            }
        }
    }

    let digits: usize = groups.iter().map(|group| group.len()).sum();
    let round = groups.last().is_some_and(|last| last.ends_with("000"));
    if lead.words == 0 || lead.introduced {
        return !round || (lead.words == 0 && whole && digits >= 6);
    }
    digits >= 6 && !lead.new_clause && !round
}

/// What the rules are matched against.
struct Views {
    text: String,
    /// With dashes made spaces. Prose joins words with dashes, which must not make one long
    /// token of them. Real hyphens (U+2010, U+2011) are not among these, because tokens do
    /// contain hyphens.
    undashed: Option<String>,
}

impl Views {
    fn of(text: &str) -> Self {
        let is_dash = |c| matches!(c, '\u{2012}'..='\u{2015}');
        Self {
            text: view(text),
            undashed: text
                .contains(is_dash)
                .then(|| view(&text.replace(is_dash, " "))),
        }
    }

    fn matches(&self, rule: &CompiledRule) -> bool {
        let input = match &self.undashed {
            Some(undashed) if rule.label == OPAQUE_TOKEN => undashed,
            _ => &self.text,
        };
        rule_matches(rule, input)
    }
}

/// Scan `text` against all 14 ReDoS-safe secret detection rules.
///
/// Hidden characters (zero-width, soft hyphen, bidi, Unicode tags, controls, private-use,
/// blank Braille), combining marks, unusual whitespace and hyphens, fullwidth, mathematical
/// and enclosed letters, and the most common Cyrillic, Greek and other letters that look
/// like Latin ones do not disguise a secret.
///
/// Nor do ANSI escape sequences. The text is scanned as a terminal shows it, without them,
/// but also with only the control characters left out, and so are the strings in them:
/// what a terminal swallows is still there for whoever reads the text elsewhere.
pub fn scan(text: &str) -> ScanResult {
    let mut severity = Severity::Normal;
    let mut labels = Vec::new();
    if !text.is_empty() {
        let mut views = vec![Views::of(text)];
        if let Some((shown, strings)) = without_escape_sequences(text) {
            views.extend([Views::of(&shown), Views::of(&strings)]);
        }
        for rule in compiled_rules() {
            if views.iter().any(|view| view.matches(rule)) {
                labels.push(rule.label);
                severity = severity.max(rule.severity);
            }
        }
    }
    ScanResult { severity, labels }
}

/// Replace whatever a rule matches in `text` exactly as it is written.
fn mask(text: &str) -> String {
    let mut output = text.to_owned();
    for rule in compiled_rules() {
        output = rule
            .regex
            .replace_all(&output, |caps: &regex::Captures<'_>| {
                let matched = caps.get(0).map_or("", |m| m.as_str());
                if rule.label == OPAQUE_TOKEN && is_benign_hex_identifier(matched) {
                    matched.to_owned()
                } else {
                    "[REDACTED_SENSITIVE]".to_owned()
                }
            })
            .into_owned();
    }
    output
}

/// Redact or withhold secret-shaped text for local storage or previews.
///
/// A disguised secret is always withheld, because a match in a view of the text cannot be
/// masked reliably in the text itself.
pub fn redact_for_storage(text: &str) -> Redacted {
    let result = scan(text);
    if result.severity == Severity::Normal {
        return Redacted::Clean(text.to_owned());
    }
    if result.severity == Severity::HighlySensitive
        || result.labels.contains(&"one_time_code")
        || result.labels.contains(&"credential_phrase")
        || text.contains(is_hidden)
    {
        return Redacted::Withheld;
    }

    let narrowed: String = text.chars().map(narrow_fullwidth).collect();
    let masked = mask(&narrowed);
    // Masking has to hide the same text whether or not disguises are undone first. A rule
    // may take in one whitespace character before the secret, so whitespace is ignored.
    // Long prose joined by dashes also differs here, which `scan` allows for. Next to a
    // secret it is withheld, so that no kind of dash can disguise one.
    let solid = |s: &str| -> String { s.split_whitespace().collect() };
    if solid(&view(&masked)) != solid(&mask(&view(&narrowed))) {
        return Redacted::Withheld;
    }
    Redacted::Masked(masked)
}

/// True if `text` reaches the remote egress block threshold (`>= LikelyCredential`,
/// `one_time_code`, or `credential_phrase`).
pub fn should_block_remote_egress(text: &str) -> bool {
    scan(text).should_block_remote_egress()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn all_14_rules_compile_fail_closed() {
        assert_eq!(RAW_RULES.len(), 14);
        assert_eq!(compiled_rules().len(), 14);

        let broken = [RawRule {
            label: "broken",
            severity: Severity::LikelyCredential,
            pattern: "(unterminated",
        }];
        assert!(compile_rules(&broken).is_err());
        for unsupported in ["(captures)", "(?P<x>a)", "(?s:.)", "[open", "a{2", r"\"] {
            assert!(seen_through(unsupported).is_err(), "{unsupported}");
        }
    }

    #[test]
    fn every_rule_matches_expected_sample() {
        let akia = format!("{}{}", "AKIA", "IOSFODNN7EXAMPLE");
        let asia = format!("{}{}", "ASIA", "IOSFODNN7EXAMPLE");
        let sk = format!("{}{}", "sk-", "abcdefghijklmnop");
        let sk_live = format!("{}{}", "sk_live_", "1234567890abcdef");
        let ghp = format!("{}{}", "ghp_", "abcdefghijklmnopqr");
        let gh_pat = format!("{}{}", "github_pat_", "11ABCDEFGHIJKLMNOPQRSTUVWX");
        let xoxb = format!("{}{}", "xoxb-", "1234567890abcd");
        let aiza = format!("{}{}", "AIza", "0123456789abcdefghij");
        let long_tok = "AbCdEf0123456789+/=GhIjKlMnOpQrStUvWxYz012345";

        let cases: Vec<(String, &'static str, Severity)> = vec![
            (
                "-----BEGIN RSA PRIVATE KEY-----".into(),
                "private_key_block",
                Severity::HighlySensitive,
            ),
            (
                "-----begin openssh private key-----".into(),
                "private_key_block",
                Severity::HighlySensitive,
            ),
            (
                "my seed phrase is abandon about able".into(),
                "seed_phrase",
                Severity::HighlySensitive,
            ),
            (
                "my password is hunter2".into(),
                "password_assignment",
                Severity::HighlySensitive,
            ),
            (
                "api key = abc123def".into(),
                "api_key_assignment",
                Severity::LikelyCredential,
            ),
            (
                "https://alice:s3cret@example.com/path".into(),
                "url_credentials",
                Severity::LikelyCredential,
            ),
            (
                format!("key {sk}"),
                "openai_key",
                Severity::LikelyCredential,
            ),
            (
                format!("stripe {sk_live}"),
                "openai_key",
                Severity::LikelyCredential,
            ),
            (
                format!("tok {ghp}"),
                "github_token",
                Severity::LikelyCredential,
            ),
            (
                format!("pat {gh_pat}"),
                "github_token",
                Severity::LikelyCredential,
            ),
            (
                format!("tok {xoxb}"),
                "slack_token",
                Severity::LikelyCredential,
            ),
            (
                format!("key {aiza}"),
                "google_key",
                Severity::LikelyCredential,
            ),
            (
                format!("aws {akia}"),
                "aws_access_key",
                Severity::LikelyCredential,
            ),
            (
                format!("sts {asia}"),
                "aws_access_key",
                Severity::LikelyCredential,
            ),
            (
                "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData12345".into(),
                "ssh_key",
                Severity::HighlySensitive,
            ),
            (
                "enter the otp 123456".into(),
                "one_time_code",
                Severity::SensitiveInline,
            ),
            (
                "found a session token in the header".into(),
                "credential_phrase",
                Severity::SensitiveInline,
            ),
            (
                format!("blob {long_tok}"),
                "long_opaque_token",
                Severity::LikelyCredential,
            ),
        ];

        for (sample, label, min_sev) in cases {
            let res = scan(&sample);
            assert!(
                res.labels.contains(&label),
                "sample {sample:?} missed {label}; got {:?}",
                res.labels
            );
            assert!(res.severity >= min_sev);

            // The rewritten patterns find it too, in the plain text and with a hidden
            // character after every visible one, or in place of every space.
            let everywhere: String = sample.chars().flat_map(|c| [c, '\u{200b}']).collect();
            for text in [
                sample.clone(),
                everywhere,
                sample.replace(' ', "\u{200b}"),
                // Both at once.
                sample
                    .chars()
                    .flat_map(|c| [if c == ' ' { '\u{1}' } else { c }, '\u{1}'])
                    .collect(),
            ] {
                let rule = compiled_rules()
                    .iter()
                    .find(|rule| rule.label == label)
                    .expect("rule");
                assert!(rule.gapped.is_match(&view(&text)), "{label}: {text:?}");
                assert!(scan(&text).labels.contains(&label), "{label}: {text:?}");
            }
        }
    }

    /// The rewritten patterns match exactly if some choice of nothing or a space for each
    /// gap makes the original match.
    #[test]
    fn a_gap_is_both_nothing_and_a_space() {
        for text in [
            "my back up code",
            "xmypin is a1",
            "a passwd:b, (pin=c)",
            "in seed phrase s",
            "://ab:cd@e f:g",
            "k-xoxb-1234567890-_",
            "api_ key: x\"",
        ] {
            let ends: Vec<usize> = (1..text.len()).collect();
            for (n, &i) in ends.iter().enumerate() {
                for &j in &ends[n..] {
                    let fill = |a: &str, b: &str| {
                        let b = if i == j { "" } else { b };
                        format!("{}{a}{}{b}{}", &text[..i], &text[i..j], &text[j..])
                    };
                    let gapped = view(&fill("\u{200b}", "\u{1}"));
                    let choices = ["", " "]
                        .map(|a| ["", " "].map(|b| view(&fill(a, b))))
                        .concat();
                    for rule in compiled_rules() {
                        assert_eq!(
                            rule.gapped.is_match(&gapped),
                            choices.iter().any(|c| rule.regex.is_match(c)),
                            "{}: {gapped:?}",
                            rule.label
                        );
                    }
                }
            }
        }
    }

    /// `Default_Ignorable_Code_Point` in Unicode 16.
    const DEFAULT_IGNORABLE: [std::ops::RangeInclusive<u32>; 17] = [
        0xAD..=0xAD,
        0x34F..=0x34F,
        0x61C..=0x61C,
        0x115F..=0x1160,
        0x17B4..=0x17B5,
        0x180B..=0x180F,
        0x200B..=0x200F,
        0x202A..=0x202E,
        0x2060..=0x206F,
        0x3164..=0x3164,
        0xFE00..=0xFE0F,
        0xFEFF..=0xFEFF,
        0xFFA0..=0xFFA0,
        0xFFF0..=0xFFF8,
        0x1BCA0..=0x1BCA3,
        0x1D173..=0x1D17A,
        0xE0000..=0xE0FFF,
    ];

    #[test]
    fn no_hidden_character_splits_or_joins_words() {
        let others = [
            0x1..=0x8,
            0x7F..=0x84,
            0x2800..=0x2800,
            0xFFFC..=0xFFFC,
            0x16FE4..=0x16FE4,
            0x1D159..=0x1D159,
            0xE000..=0xE010,
            0xF8FF..=0xF8FF,
            0xFDD0..=0xFDEF,
            0xFFFE..=0xFFFF,
            0x1FFFE..=0x1FFFF,
            0xE1000..=0xE1000,
            0xF0000..=0xF0000,
            0x10FFFF..=0x10FFFF,
        ];
        for code in DEFAULT_IGNORABLE.into_iter().chain(others).flatten() {
            let c = char::from_u32(code).expect("not a surrogate");
            assert!(is_hidden(c), "{code:x}");
            if (0xE0010..0xE0FF0).contains(&code) {
                continue; // One long range; its ends are enough for the slow part.
            }
            let mut texts = vec![format!("my pass{c}word is hunter2")];
            // A soft hyphen only splits words.
            if code != 0xAD {
                texts.extend([
                    format!("my password{c}is hunter2"),
                    format!("my{c}pass{c}word{c}is{c}hunter2"),
                    format!("back{c}up{c}code 1234"),
                ]);
            }
            for text in &texts {
                assert_eq!(redact_for_storage(text), Redacted::Withheld, "{text:?}");
            }
        }
    }

    #[test]
    fn catches_json_env_url_hyphenated_and_zero_width_obfuscated_secrets() {
        assert!(scan(r#"{"password": "hunter2"}"#)
            .labels
            .contains(&"password_assignment"));
        assert!(scan("DB_PASSWORD=supersecret")
            .labels
            .contains(&"password_assignment"));
        assert!(scan("db-password=supersecret")
            .labels
            .contains(&"password_assignment"));
        assert!(scan("(password=supersecret)")
            .labels
            .contains(&"password_assignment"));
        assert!(scan("https://example.com/?password=supersecret")
            .labels
            .contains(&"password_assignment"));
        assert!(scan("OPENAI_API_KEY=notrealkey123")
            .labels
            .contains(&"api_key_assignment"));
        assert!(scan(r#"{"api_key": "xyz987"}"#)
            .labels
            .contains(&"api_key_assignment"));

        // Zero-width and Unicode tag characters must not bypass secret scanning.
        assert!(scan("pass\u{200b}word=hunter2")
            .labels
            .contains(&"password_assignment"));
        assert!(scan("s\u{200b}k-abcdefghijklmnop")
            .labels
            .contains(&"openai_key"));
        assert!(scan("my back\u{e0041}up code is 1234-5678")
            .labels
            .contains(&"credential_phrase"));

        // Nor may fullwidth ASCII, in detection or in redaction.
        let wide = |text: &str| -> String {
            text.chars()
                .map(|c| char::from_u32(c as u32 - 0x21 + 0xff01).expect("fullwidth"))
                .collect()
        };
        assert!(scan(&wide("password=hunter2"))
            .labels
            .contains(&"password_assignment"));
        assert_eq!(
            redact_for_storage(&format!("key {}", wide("sk-abcdefghijklmnop"))),
            Redacted::Masked("key [REDACTED_SENSITIVE]".to_owned())
        );
        assert_eq!(
            redact_for_storage(&wide("hello!")),
            Redacted::Clean(wide("hello!"))
        );

        // Bare 64-hex AgentId must not false-positive as long_opaque_token.
        let peer_hex = "42".repeat(32);
        assert_eq!(
            scan(&format!("please ping agent {peer_hex}")).severity,
            Severity::Normal
        );

        // Ensure unrelated words ending in "pin" do not false-positive.
        assert_eq!(scan("the spin is fast").severity, Severity::Normal);
        assert_eq!(
            scan("What is the weather in Edinburgh today?").severity,
            Severity::Normal
        );
    }

    #[test]
    fn high_sensitivity_otp_and_credential_phrases_are_withheld() {
        assert_eq!(
            redact_for_storage("seed phrase: abandon about able"),
            Redacted::Withheld
        );
        assert_eq!(
            redact_for_storage("passphrase is correct horse battery staple"),
            Redacted::Withheld
        );
        assert_eq!(redact_for_storage("your otp is 987654"), Redacted::Withheld);
        assert_eq!(
            redact_for_storage("my backup code is 1234-5678"),
            Redacted::Withheld
        );
        assert_eq!(
            redact_for_storage("session token: abc123"),
            Redacted::Withheld
        );

        let sk = format!("token {}{}", "sk-", "abcdefghijklmnop");
        match redact_for_storage(&sk) {
            Redacted::Masked(s) => {
                assert!(!s.contains("abcdefghijklmnop"));
                assert!(s.contains("[REDACTED_SENSITIVE]"));
            }
            other => panic!("expected Masked, got {other:?}"),
        }

        assert_eq!(
            redact_for_storage("clean hello"),
            Redacted::Clean("clean hello".into())
        );
    }

    #[test]
    fn disguised_secrets_are_found_and_withheld() {
        for (text, label) in [
            // Controls, inside a word and in place of a space.
            ("my password\u{1}is hunter2", "password_assignment"),
            ("my pass\u{1}word is hunter2", "password_assignment"),
            ("my pass\u{7f}word=hunter2", "password_assignment"),
            ("s\u{1b}k-abcdefghijklmnop", "openai_key"),
            ("my\u{9f}backup\u{1}code 1234", "credential_phrase"),
            // Invisible characters, likewise.
            ("my\u{200b}password is hunter2", "password_assignment"),
            ("s\u{200b}k-abcdefghijklmnop", "openai_key"),
            ("backup\u{2060}code 1234", "credential_phrase"),
            ("pass\u{202e}word: hunter2", "password_assignment"),
            ("\u{2066}pass\u{2069}word: hunter2", "password_assignment"),
            ("sk-abcdefghijklmnop\u{200b}qrstuvwxyz", "openai_key"),
            // Unusual whitespace.
            ("seed\u{a0}phrase abandon", "seed_phrase"),
            ("seed\r\nphrase abandon", "seed_phrase"),
            ("verification\u{3000} code 1234", "one_time_code"),
            ("seed\u{2028}phrase abandon", "seed_phrase"),
            ("api\u{a0}key = abc123", "api_key_assignment"),
            // Lookalikes: Cyrillic, Greek, and words with no Latin letter left.
            ("my раsswоrd is hunter2", "password_assignment"),
            ("my pαsswοrd is hunter2", "password_assignment"),
            ("аpі_kеy = abc123", "api_key_assignment"),
            ("my ОТР is 123456", "one_time_code"),
            ("ΡΙΝ: 1234", "password_assignment"),
            ("мой раsswоrd: hunter2", "password_assignment"),
            ("sk-abcdefghijklmnорqrst", "openai_key"),
            ("sk-abcdefghijklmnop-аbcd", "openai_key"),
            ("ОТР 19:00", "one_time_code"),
            // One real Cyrillic or Greek letter does not switch that off.
            ("мой ОТР 123456", "one_time_code"),
            ("жду: ОТР - 12345678", "one_time_code"),
            ("мой ОТР: 123\u{200b}456", "one_time_code"),
            ("ΡΙΝ: 1234 λ", "password_assignment"),
            ("ж арі кеу = abc123", "api_key_assignment"),
            // Other lookalikes.
            ("pⅰn: 1234", "password_assignment"),
            ("pın: 1234", "password_assignment"),
            ("my passωord is hunter2", "password_assignment"),
            ("reⅽoⅴery ⅽoⅾe 1234", "credential_phrase"),
            // Hidden characters that split a word and others that stand for a space.
            ("my pass\u{1}word\u{2}is hunter2", "password_assignment"),
            (
                "my pass\u{200b}word\u{200b}is hunter2",
                "password_assignment",
            ),
            (
                "my\u{200b}pass\u{200b}word is hunter2",
                "password_assignment",
            ),
            ("back\u{1}up\u{200b}code 1234", "credential_phrase"),
            ("back\u{200b}up \u{200b} code 1234", "credential_phrase"),
            ("key\u{200b}sk-abcdef\u{200b}ghijklmnop", "openai_key"),
            // Several at once.
            (
                "my ра\u{1}ss\u{200b}word\u{a0}is hunter2",
                "password_assignment",
            ),
        ] {
            let result = scan(text);
            assert!(result.labels.contains(&label), "{text:?}: {result:?}");
            assert!(result.should_block_remote_egress(), "{text:?}");
            assert_eq!(redact_for_storage(text), Redacted::Withheld, "{text:?}");
        }
    }

    /// Every style of the alphabet that is folded by range, in full.
    #[test]
    fn styled_letters_and_digits_are_read_as_plain_ones() {
        let shifted = |first: u32, count: u32| -> String {
            (first..first + count)
                .map(|code| char::from_u32(code).expect("not a surrogate"))
                .filter(|&c| plain(c) != c)
                .map(plain)
                .collect()
        };
        let upper: String = ('A'..='Z').collect();
        let both = upper.clone() + &upper.to_lowercase();
        assert_eq!(shifted(0x1d400, 676), both.repeat(13));
        assert_eq!(shifted(0x24b6, 52), both);
        assert_eq!(shifted(0x249c, 26), upper.to_lowercase());
        for first in [0x1f110, 0x1f130, 0x1f150, 0x1f170] {
            assert_eq!(shifted(first, 26), upper);
        }
        assert_eq!(shifted(0x1d7ce, 50), "0123456789".repeat(5));
        assert_eq!(shifted(0x2460, 9), "123456789");
        for (styled, expected) in [
            ("𝐀𝚨𝛀𝛂𝛚𝟋", "AΑΩαω𝟋"),
            ("𝛁𝛛𝜜𝜶𝞈𝞨", "𝛁𝛛ΑαωΩ"),
            ("ℊℴℯℎ⓪ℓ", "goeh0l"),
            // The second capital theta, in each style.
            ("𝚹𝛳𝜭𝝧𝞡", "ΘΘΘΘΘ"),
            ("\u{58a}\u{fe63}\u{fe13}\u{fe66}", "--:="),
            ("🇬🇧", "🇬🇧"),
        ] {
            assert_eq!(styled.chars().map(plain).collect::<String>(), expected);
        }
    }

    #[test]
    fn restyled_and_marked_secrets_are_withheld() {
        let (password, otp) = ("password_assignment", "one_time_code");
        for (text, label) in [
            ("𝐩𝐚𝐬𝐬𝐰𝐨𝐫𝐝 is hunter2", password),
            ("𝓅𝒶𝓈𝓈𝓌ℴ𝓇𝒹 is hunter2", password),
            ("𝛒𝛊n: 1234", password),
            ("ⓟⓐⓢⓢⓦⓞⓡⓓ is hunter2", password),
            ("⒫⒤⒩: 1234", password),
            ("🅿🅸🅽: 1234", password),
            ("ᴘᴀssᴡᴏʀᴅ is hunter2", password),
            ("ᴘᴀꜱꜱᴡᴏʀᴅ is hunter2", password),
            ("passwօrd is hunter2", password),
            ("pɑssword is hunter2", password),
            ("loɡin token abc", "credential_phrase"),
            ("password꞉ hunter2", password),
            ("password∶ hunter2", password),
            // Marks over, through and around letters.
            ("pa\u{301}ssword is hunter2", password),
            ("p\u{336}a\u{336}s\u{336}sword is hunter2", password),
            ("p\u{20dd}i\u{20dd}n\u{20dd}: 1234", password),
            ("pass\u{489}word\u{200b}is hunter2", password),
            ("pa\u{ad}ss\u{301}\u{200b}word is hunter2", password),
            // Hyphens.
            ("one\u{2011}time code 1234", otp),
            ("one\u{2014}time code 1234", otp),
            ("sk\u{2010}abcdefghijklmnop", "openai_key"),
            ("sk\u{2212}abcdefghijklmnop", "openai_key"),
            ("one\u{58a}time code 1234", otp),
            ("one\u{fe63}time code 1234", otp),
            ("sk\u{fe63}abcdefghijklmnop", "openai_key"),
            // Colons and equals signs.
            ("password\u{fe13} hunter2", password),
            ("password\u{fe66}hunter2", password),
            ("api_key\u{fe66}abc123", "api_key_assignment"),
            (
                "\u{2014}\u{2013}\u{2010}\u{2011}-BEGIN PRIVATE KEY-----",
                "private_key_block",
            ),
            (
                "AbCdEfGhIjKlMnOpQrSt\u{2011}AbCdEfGhIjKlMnOpQrSt",
                OPAQUE_TOKEN,
            ),
            // Blanks.
            ("pass\u{fffc}word is hunter2", password),
            ("my\u{16fe4}password\u{1d159}is hunter2", password),
            // `ОТР` near a code.
            ("ж ОТР 123 456", otp),
            ("ж ОТР 123-456", otp),
            ("ж ОТР 123\u{2011}456", otp),
            ("ж ОТР 12 34 56", otp),
            ("ж ОТР 1 2 3 4 5 6", otp),
            ("ОТР: 12345 ж", otp),
            ("ОТР is 123456 ж", otp),
            ("ОТР is 123 456 ж", otp),
            ("ОТР код 123456", otp),
            ("ОТР, ваш код: 123 456 (никому не говорите)", otp),
            ("ОТР для входа 123 456", otp),
            ("ОТР для входа 123-456 действует", otp),
            ("ОТР ①②③④⑤⑥ ж", otp),
            ("Ο ΟΤΡ κωδικός 123 456", otp),
            ("Ο ΟΤΡ είναι 12345 λ", otp),
            ("Ο ΟΤΡ ε\u{3b9}\u{301}ναι 12345 λ", otp),
        ] {
            let result = scan(text);
            assert!(result.labels.contains(&label), "{text:?}: {result:?}");
            assert_eq!(redact_for_storage(text), Redacted::Withheld, "{text:?}");
        }
    }

    /// `ОТР` in text that is really Russian or Greek, near what is a code all the same.
    #[test]
    fn a_code_after_the_broadcasters_name_is_found_however_it_is_written() {
        for text in [
            // Other separators.
            "ж ОТР 123.456",
            "ж ОТР 123/456",
            "ж ОТР 123_456",
            "ж ОТР 123 - 456",
            "ОТР 123.456 ж",
            "ОТР 123 - 456 ж",
            "ОТР 123\u{200b}.456 ж",
            "ОТР для входа 123.456",
            "ОТР для входа 123 - 456",
            // Unequal groups, and more than 8 digits.
            "ж ОТР 1234 56",
            "ОТР 123 4567 ж",
            "ОТР: 123-4567 ж",
            "ОТР для входа 1234 56 никому",
            "ж ОТР 123456789",
            "ж ОТР 1234567890",
            "ОТР 1234 5678 9012 ж",
            "ОТР код 123456789 ж",
            // A plain one is found whatever follows.
            "ОТР 123 456.7 ж",
            "ж ОТР 123 456 - 7",
            // Three words, and lookalikes in the word that introduces it.
            "ОТР ваш новый код 123456",
            "ОТР ваш новый код 12345 ж",
            "ОТР для твоего входа 123456",
            "ОТР соdе 12345 ж",
            "ОТР СОDЕ 12345 ж",
            "ОТР KОД 12345 ж",
            "Ο ΟΤΡ ΚΩΔΙΚΟΣ 12345",
            // The next word is not what the number counts.
            "ОТР для входа 123 456 действует",
            "ОТР для входа 123 456 Действует 5 минут",
            "ОТР для входа 123 456 никому не говорите",
            "ОТР: ваш 123 456 код",
            "ОТР: ваш 12345 код",
            "ОТР для твоего входа 123456 это код",
            "ОТР для входа 123456789 это код",
            "ОТР для входа 123.456 это код",
            "ОТР для входа 123 456 valid",
            "Ο ΟΤΡ για είσοδο 123 456 ισχύει",
        ] {
            let result = scan(text);
            assert_eq!(result.labels, ["one_time_code"], "{text:?}");
            assert_eq!(redact_for_storage(text), Redacted::Withheld, "{text:?}");
        }
    }

    #[test]
    fn other_numbers_after_the_broadcasters_name_stay_clean() {
        for text in [
            // Dates, times and years.
            "ОТР 25.12.24, ж",
            "ОТР 25.12.2024 ж",
            "ОТР 25/12/2024 ж",
            "ОТР 2024-12-25 ж",
            "ОТР 2023/24 ж",
            "ОТР 2023/2024 ж",
            "ОТР 2023 - 2024 ж",
            "ОТР 19.00-20.30 ж",
            "ОТР 19:00 - 20:30 ж",
            "ОТР показал 2024 45 ж",
            // Phone numbers, by their shape or by the word for one.
            "ОТР 123-45-67 ж",
            "ОТР 8 495 123-45-67 ж",
            "ОТР +7 495 123-45-67 ж",
            "ОТР +7 (495) 123-45-67 ж",
            "ОТР 044 123 45 67 ж",
            "ОТР 0441234567 ж",
            "ОТР +123 456 789 ж",
            "ОТР телефон 123 4567 ж",
            "тел. ОТР 123 4567 ж",
            "ОТР звоните 123-4567 ж",
            // IP addresses, versions and lists.
            "ОТР 192.168.1.1 ж",
            "ОТР 192.168.100.101 ж",
            "ОТР 192.168.100.101:8080 ж",
            "ОТР 1.2.3.4.5 ж",
            "ОТР серии 10 11 12 13 14 ж",
            // Counts, prices and ranges.
            "ОТР это 12 345 зрителей",
            "ОТР это 123 456 789 рублей",
            "ОТР это 123456789 рублей",
            "ОТР это канал с 12345 зрителями",
            "ОТР это 90-100 тысяч зрителей",
            "ОТР собрал 1 234 567 рублей",
            "ОТР собрал 120.500 рублей",
            "ОТР собрал 120.500,50 рублей",
            "ОТР собрал за год 123456 рублей",
            "ОТР собрал за год 120 500 рублей",
            "ОТР заплатил 1234.56 рублей",
            "ОТР билеты 500-1500 рублей",
            "ОТР билеты 500 - 1500",
            "ОТР билеты 1250 - 1500 ₽",
            "ОТР вещает на 123.456 МГц",
            "Ο ΟΤΡ είχε 120.500 θεατές",
        ] {
            assert_eq!(scan(text).labels, Vec::<&str>::new(), "{text:?}");
        }
    }

    #[test]
    fn escape_sequences_neither_split_nor_hide_a_secret() {
        let password = "password_assignment";
        // Inside a word, between words, and in place of a space.
        for sequence in [
            "\u{1b}[0m",
            "\u{1b}[1;38:5:196m",
            "\u{1b}[?25l",
            "\u{1b}[2 q",
            "\u{9b}31m",
            "\u{1b}]0;title\u{7}",
            "\u{1b}]8;;https://example.com\u{1b}\\",
            "\u{9d}0;title\u{9c}",
            "\u{1b}Pq#0\u{1b}\\",
            "\u{1b}Xsos\u{1b}\\",
            "\u{1b}^pm\u{1b}\\",
            "\u{9f}apc\u{9c}",
            "\u{1b}(B",
            "\u{1b}7",
            "\u{1b}[0m\u{1b}[1m\u{200b}",
        ] {
            for text in [
                format!("my pass{sequence}word is hunter2"),
                format!("my password{sequence} is hunter2"),
                format!("my password{sequence}is hunter2"),
                format!("{sequence}password{sequence}: hunter2{sequence}"),
            ] {
                assert!(scan(&text).labels.contains(&password), "{text:?}");
                assert_eq!(redact_for_storage(&text), Redacted::Withheld, "{text:?}");
            }
            let harmless = format!("{sequence}two{sequence} words, {sequence}bye");
            assert_eq!(redact_for_storage(&harmless), Redacted::Clean(harmless));
        }
        for text in [
            // In a string, which a terminal does not show.
            "\u{1b}]password is hunter2\u{7}",
            "\u{1b}]0;password is hunter2\u{1b}\\ hi",
            "\u{90}password is hunter2\u{9c}",
            // Not a complete sequence, so nothing is swallowed.
            "\u{1b}]password is hunter2",
            "\u{1b}]0;x\npassword is hunter2\u{7}",
            "\u{1b}[31",
            "\u{1b}[31\u{200b}password is hunter2",
            "password is hunter2\u{1b}",
            "password is hunter2\u{1b}[",
            // It only looks like one: the letters after ESC are part of the text.
            "pass\u{1b}word is hunter2",
            "\u{1b}password is hunter2",
        ] {
            let found = scan(text).labels.contains(&password);
            assert_eq!(found, text.contains("hunter2"), "{text:?}");
        }
        let key = format!("s\u{1b}k-{}", "abcdefghijklmnop");
        assert!(scan(&key).labels.contains(&"openai_key"));
        // Strings are not read together with the text around them, nor with each other.
        for text in [
            "one\u{1b}]time code\u{7}",
            "\u{1b}]one\u{7}\u{1b}]time code\u{7}",
        ] {
            assert_eq!(scan(text).labels, Vec::<&str>::new(), "{text:?}");
        }
    }

    #[test]
    fn foreign_text_and_harmless_controls_stay_clean() {
        for text in [
            "cafe\u{301} au lait, re\u{301}sume\u{301} and nai\u{308}ve",
            "Đây là tiếng Việt, và tie\u{302}\u{301}ng Vie\u{323}\u{302}t",
            "и\u{306} та\u{308}к да\u{301}лее",
            "हिन्दी में लिखा हुआ पाठ",
            "ภาษาไทยที่มีสระและวรรณยุกต์",
            "שָׁלוֹם עֲלֵיכֶם",
            "بِسْمِ ٱللَّٰهِ",
            "かな と カ\u{3099}、漢字、한국어",
            "Հայերեն օրինակ",
            "∀x ∈ ℝ: 𝑓(𝑥) = 𝑥² − 1, ratio 3∶4",
            "🅰🅱 blood type, ① first, ② second, 1\u{fe0f}\u{20e3}",
            "🇬🇧🇫🇷🇩🇪🇮🇹🇪🇸🇵🇹🇳🇱🇧🇪🇩🇰🇸🇪🇳🇴🇫🇮🇮🇸🇮🇪🇵🇱🇨🇿🇦🇹🇭🇺🇬🇷🇷🇴🇧🇬",
            "responsibility—accountability—transparency, 2010–2015",
            "Kop\u{ad}pin: 5, com\u{ad}pass\u{ad}word: north",
            "see the picture \u{fffc} below",
            "[pɪnː] and /piːn/",
            // The broadcaster, near numbers that are not codes.
            "ОТР 2023–2024, новый сезон",
            "ОТР показал 120 500 зрителей",
            "ОТР собрал 100000 рублей",
            "ОТР это 250 000 зрителей",
            "ОТР, Москва, 127427",
            "ОТР, 12.10.2024 в 19:00",
            "ОТР с 10 до 12, потом 123456",
            "Ο ΟΤΡ στις 21:00, τηλ. 2101234567",
            "Смотрю ОТР вечером, а потом спать",
            "Мой пароль на столе у компьютера",
            "Сорок рублей за USB-кабель и SIM-карту",
            "Росс, сосна, рост, хор и кот",
            "ΠΡΙΝ από το ΟΤΡ θα πάμε στην αγορά",
            "Το κινητό μου είναι στο σπίτι",
            "Їжак і ґава, об'їзд",
            "ОТР, 2024 год: в 19:00 на канале ОТР",
            "Отр. 5, стр. 12; тел. ОТР 84951234567",
            "смотрю\u{200b}ОТР\u{200b}дома",
            "Kapının altı ılık, pınar yakın",
            "Louis ⅩⅣ, chapter ⅰ, page ⅹ",
            "می\u{200c}خواهم به خانه بروم",
            "⠓⠑⠇⠇⠕\u{2800}⠺⠕⠗⠇⠙",
            "\u{f8ff} Pie and \u{e0b0} prompts",
            "👩\u{200d}👩\u{200d}👧 at the park ❤\u{fe0f}",
            "bell \u{7} and escape \u{1b}[2J",
            "two\u{a0}words\r\nand a line",
        ] {
            assert_eq!(scan(text).labels, Vec::<&str>::new(), "{text:?}");
            assert_eq!(redact_for_storage(text), Redacted::Clean(text.to_owned()));
        }
    }

    #[test]
    fn plain_secrets_are_still_masked_in_foreign_or_multi_line_text() {
        for (before, after) in [
            ("Привет, вот ключ: ", " и всё"),
            ("line\n\n", "\n\nmore\u{a0}text"),
            ("", " Ορίστε"),
        ] {
            let text = format!("{before}{}{}{after}", "sk-", "abcdefghijklmnop");
            assert_eq!(
                redact_for_storage(&text),
                Redacted::Masked(format!("{before}[REDACTED_SENSITIVE]{after}"))
            );
        }
        // Dashes in ordinary prose make no difference, but a chain as long as a token does.
        let key = format!("{}{}", "sk-", "abcdefghijklmnop");
        assert_eq!(
            redact_for_storage(&format!("key {key} — thanks—bye")),
            Redacted::Masked("key [REDACTED_SENSITIVE] — thanks—bye".to_owned())
        );
        let chain = "responsibility—accountability—transparency";
        assert_eq!(
            redact_for_storage(&format!("key {key}, {chain}")),
            Redacted::Withheld
        );
        // One plain and one disguised secret: masking only the first would leak the other.
        let both = format!("{0}abcdefghijklmnop {0}qrstuvwxyzаbcdef", "sk-");
        assert_eq!(redact_for_storage(&both), Redacted::Withheld);
    }

    #[test]
    fn remote_egress_blocks_otp_and_credential_phrases() {
        assert!(should_block_remote_egress("your otp is 987654"));
        assert!(should_block_remote_egress("my backup code is 1234-5678"));
        assert!(should_block_remote_egress("session token: abc123"));
        assert!(!should_block_remote_egress("clean hello"));
    }

    #[test]
    fn redos_pathological_100k_input_completes_quickly() {
        let payloads = [
            // A hidden character makes the scanner use the longer patterns.
            format!("{}\u{1}раss", "password   ".repeat(10_000)),
            "password\u{1}".repeat(11_000),
            "a\u{200b}".repeat(50_000),
            "a\u{200b}- ".repeat(25_000),
            "ОТР ".repeat(25_000) + "ж",
            "ОТР 1 ".repeat(15_000) + "ж",
            "ж ОТР ".to_owned() + &"1 ".repeat(50_000),
            "p\u{301}".repeat(50_000),
            "password\u{2014}".repeat(11_000),
            // Escape sequences, complete or not.
            "\u{1b}]".repeat(50_000),
            "\u{1b}[".repeat(50_000),
            "\u{1b} ".repeat(50_000),
            "\u{1b}[0m".repeat(25_000),
            "\u{1b}]0;x\u{7}".repeat(16_000),
            format!("\u{1b}[{}", "0;".repeat(50_000)),
            format!("\u{1b}]{}", "password ".repeat(11_000)),
            format!("{}\u{1b}]", "\u{1b}]password".repeat(10_000)),
            // Numbers after `ОТР`.
            "ж ".to_owned() + &"ОТР 1.".repeat(12_500),
            "ж ".to_owned() + &"ОТР код это 12 34 - 5".repeat(3_500),
            "ж ОТР ".to_owned() + &"1.2 ".repeat(25_000),
            "ж ОТР ".to_owned() + &"123 - ".repeat(16_000),
            "ж ОТР ".to_owned() + &"1".repeat(100_000),
            "ж ОТР ".to_owned() + &"ж".repeat(50_000) + " 123456",
            "ж ".to_owned() + &"ОТР".repeat(16_000),
        ];
        for payload in payloads {
            let start = Instant::now();
            let _ = scan(&payload);
            let took = start.elapsed();
            assert!(took.as_millis() < 500, "scan took too long: {took:?}");
        }
    }
}
