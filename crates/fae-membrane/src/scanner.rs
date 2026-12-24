use std::sync::OnceLock;

use regex::Regex;

use crate::taint::{is_invisible_format_char, narrow_fullwidth};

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
}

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
        label: "long_opaque_token",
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

fn rule_matches(rule: &CompiledRule, text: &str) -> bool {
    if rule.label == "long_opaque_token" {
        rule.regex
            .find_iter(text)
            .any(|m| !is_benign_hex_identifier(m.as_str()))
    } else {
        rule.regex.is_match(text)
    }
}

fn compile_rules(raw: &[RawRule]) -> Result<Vec<CompiledRule>, String> {
    let mut compiled = Vec::with_capacity(raw.len());
    for rule in raw {
        let regex = Regex::new(rule.pattern)
            .map_err(|e| format!("rule {:?} failed to compile: {e}", rule.label))?;
        compiled.push(CompiledRule {
            label: rule.label,
            severity: rule.severity,
            regex,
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

/// What a view of a text does with its hidden characters: invisible format characters,
/// and control characters that are not whitespace.
#[derive(Clone, Copy)]
enum Hidden {
    /// Undoes a split inside a word, as in `pass\u{1}word`.
    Dropped,
    /// Invisible characters dropped, controls read as spaces. This is how `fae-butler`
    /// folds an utterance, so anything it recognises is recognised here too.
    ControlsSpaced,
    /// Undoes a hidden character standing in for a space, as in `backup\u{200b}code`.
    Spaced,
}

fn is_hidden(c: char) -> bool {
    is_invisible_format_char(c) || (c.is_control() && !c.is_whitespace())
}

/// `text` as the rules see it: hidden characters treated as `hidden` says, fullwidth ASCII
/// narrowed, lookalike letters folded, and each run of whitespace made a single space.
fn view(text: &str, hidden: Hidden) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let c = if is_hidden(c) {
            match hidden {
                Hidden::Dropped => continue,
                Hidden::ControlsSpaced if is_invisible_format_char(c) => continue,
                Hidden::ControlsSpaced | Hidden::Spaced => ' ',
            }
        } else {
            narrow_fullwidth(c)
        };
        if !c.is_whitespace() {
            out.push(c);
        } else if !out.ends_with(' ') {
            out.push(' ');
        }
    }
    fold_lookalikes(out)
}

/// Every reading of `text` that has to be free of secrets. More than one only if it
/// contains hidden characters.
fn views(text: &str) -> Vec<String> {
    let all = [Hidden::Dropped, Hidden::ControlsSpaced, Hidden::Spaced];
    let needed = if text.contains(is_hidden) {
        &all[..]
    } else {
        &all[..1]
    };
    needed.iter().map(|&hidden| view(text, hidden)).collect()
}

/// The Latin letter that a Cyrillic or Greek one looks the same as. Deliberately small:
/// it only has to cover the words and token prefixes in the rules.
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
        _ => return None,
    })
}

fn is_cyrillic_or_greek(c: char) -> bool {
    matches!(c, '\u{370}'..='\u{52f}' | '\u{1f00}'..='\u{1fff}') && c.is_alphabetic()
}

/// Fold lookalike letters to Latin, without misreading real Russian or Greek.
///
/// A word that also has Latin letters is a disguise and is always folded. A word made only
/// of lookalikes, such as the name `ОТР`, may be real, so it is left alone if the text has
/// any Cyrillic or Greek letter that no Latin one looks like.
fn fold_lookalikes(text: String) -> String {
    if !text.chars().any(|c| latin_lookalike(c).is_some()) {
        return text;
    }
    let really_foreign = text
        .chars()
        .any(|c| is_cyrillic_or_greek(c) && latin_lookalike(c).is_none());
    let mut out = String::with_capacity(text.len());
    for word in text.split_inclusive(|c: char| !c.is_alphanumeric()) {
        if really_foreign && !word.contains(|c: char| c.is_ascii_alphabetic()) {
            out.push_str(word);
        } else {
            out.extend(word.chars().map(|c| latin_lookalike(c).unwrap_or(c)));
        }
    }
    out
}

/// Scan `text` against all 14 ReDoS-safe secret detection rules.
///
/// Hidden characters (zero-width, soft hyphen, bidi, Unicode tags, controls), fullwidth
/// ASCII, unusual whitespace, and common Cyrillic and Greek lookalike letters do not
/// disguise a secret.
pub fn scan(text: &str) -> ScanResult {
    let mut severity = Severity::Normal;
    let mut labels = Vec::new();
    if !text.is_empty() {
        let views = views(text);
        for rule in compiled_rules() {
            if views.iter().any(|view| rule_matches(rule, view)) {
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
                if rule.label == "long_opaque_token" && is_benign_hex_identifier(matched) {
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
    let solid = |s: &str| -> String { s.split_whitespace().collect() };
    let undisguised = |s: &str| view(s, Hidden::Dropped);
    if solid(&undisguised(&masked)) != solid(&mask(&undisguised(&narrowed))) {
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

    #[test]
    fn foreign_text_and_harmless_controls_stay_clean() {
        for text in [
            "Смотрю ОТР вечером, а потом спать",
            "Мой пароль на столе у компьютера",
            "Сорок рублей за USB-кабель и SIM-карту",
            "Росс, сосна, рост, хор и кот",
            "ΠΡΙΝ από το ΟΤΡ θα πάμε στην αγορά",
            "Το κινητό μου είναι στο σπίτι",
            "Їжак і ґава, об'їзд",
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
        let mut payload = String::with_capacity(110_000);
        for _ in 0..10_000 {
            payload.push_str("password   ");
        }
        // A hidden character makes the scanner look at every view.
        payload.push_str("\u{1}раss");
        let start = Instant::now();
        let _ = scan(&payload);
        assert!(
            start.elapsed().as_millis() < 500,
            "scan took too long: {:?}",
            start.elapsed()
        );
    }
}
