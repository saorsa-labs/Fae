use std::borrow::Cow;
use std::fmt;
use std::io::StdinLock;
use std::ops::Range;

use serde::{Deserialize, Deserializer};

use crate::scanner::{redact_for_storage, scan, Redacted, ScanResult};

/// Returns true for invisible/format Unicode characters (`Cf`, zero-width chars,
/// soft hyphen, bidi controls, Unicode tags, variation selectors, fillers) that
/// must be escaped in display prompts and stripped before secret scanning so
/// they cannot hide text or split secret keywords.
pub fn is_invisible_format_char(c: char) -> bool {
    let code = c as u32;
    matches!(
        code,
        0x00AD               // SOFT HYPHEN
        | 0x034F             // COMBINING GRAPHEME JOINER
        | 0x0600..=0x0605    // Arabic format controls
        | 0x061C             // ARABIC LETTER MARK
        | 0x06DD             // ARABIC END OF AYAH
        | 0x070F             // SYRIAC ABBREVIATION MARK
        | 0x0890..=0x0891    // Arabic pound/piastre mark above
        | 0x08E2             // ARABIC DISPUTED END OF AYAH
        | 0x115F..=0x1160    // HANGUL CHOSEONG/JUNGSEONG FILLER
        | 0x17B4..=0x17B5    // KHMER VOWEL INHERENT AQ/AA
        | 0x180B..=0x180E    // MONGOLIAN FREE VARIATION SELECTORS & VOWEL SEPARATOR
        | 0x200B..=0x200F    // ZWSP, ZWNJ, ZWJ, LRM, RLM
        | 0x202A..=0x202E    // BIDI embedding/override/PDF
        | 0x2060..=0x206F    // WORD JOINER, invisible math, BIDI isolates (2066..=2069), deprecated Cf
        | 0x3164             // HANGUL FILLER
        | 0xFE00..=0xFE0F    // VARIATION SELECTORS 1..16
        | 0xFEFF             // ZERO WIDTH NO-BREAK SPACE / BOM
        | 0xFFA0             // HALFWIDTH HANGUL FILLER
        | 0xFFF9..=0xFFFB    // INTERLINEAR ANNOTATION controls
        | 0x110BD            // KAITHI NUMBER SIGN
        | 0x110CD            // KAITHI NUMBER SIGN ABOVE
        | 0x13430..=0x1343F  // EGYPTIAN HIEROGLYPH FORMAT CONTROLS
        | 0x1BCA0..=0x1BCA3  // SHORTHAND FORMAT CONTROLS
        | 0x1D173..=0x1D17A  // MUSICAL SYMBOL FORMAT CONTROLS
        | 0xE0000..=0xE007F  // UNICODE TAGS (ASCII smuggling channel)
        | 0xE0100..=0xE01EF  // VARIATION SELECTORS SUPPLEMENT
    )
}

/// Strip invisible format characters before secret scanning so attackers cannot
/// split keywords or tokens with zero-width, soft-hyphen, bidi, or tag characters.
pub(crate) fn strip_invisible_format_chars(input: &str) -> Cow<'_, str> {
    if !input.chars().any(is_invisible_format_char) {
        return Cow::Borrowed(input);
    }
    Cow::Owned(
        input
            .chars()
            .filter(|&c| !is_invisible_format_char(c))
            .collect(),
    )
}

/// Map a fullwidth ASCII character to plain ASCII. Everything else is unchanged.
pub fn narrow_fullwidth(c: char) -> char {
    match c {
        '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xff01 + 0x21).unwrap_or(c),
        c => c,
    }
}

/// Escape backslashes, ASCII/C1 control characters (`Cc`), line/paragraph
/// separators, invisible format characters (`Cf`), zero-width characters,
/// soft hyphens, bidi controls, Unicode tags, variation selectors, private-use
/// (`Co`), and noncharacter/unassigned (`Cn`) code points so untrusted or user
/// text is strictly what-you-see-is-what-you-sign and cannot forge terminal
/// formatting or multi-line approval prompts.
pub fn escape_for_display(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if is_dangerous_display_char(c) => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn is_dangerous_display_char(c: char) -> bool {
    let code = c as u32;
    // All Cc (C0, DEL, C1), line/paragraph separators, Cf/zero-width/bidi/tags/variation selectors,
    // Private Use Areas (Co), noncharacters, and unassigned planes (Cn).
    c.is_control()
        || code == 0x2028
        || code == 0x2029
        || is_invisible_format_char(c)
        || matches!(
            code,
            0xE000..=0xF8FF
            | 0xFDD0..=0xFDEF
            | 0x40000..=0xDFFFF
            | 0xE0080..=0xE00FF
            | 0xE01F0..=0xEFFFF
            | 0xF0000..=0xFFFFD
            | 0x100000..=0x10FFFD
        )
        || (code & 0xFFFF) >= 0xFFFE
}

/// Compile-time taint barrier for external/peer-supplied text.
///
/// Intentionally does NOT implement `Deref`, `Display`, `AsRef<str>`,
/// `Into<String>`, `Serialize`, or any raw `&str` accessor, so untrusted text
/// cannot silently enter prompt instructions, format strings, or outbound JSON
/// payloads. The one raw accessor, [`Self::as_tainted_bytes_for_encrypted_vault`],
/// yields bytes for encrypted persistence only.
///
/// ```compile_fail
/// use fae_membrane::UntrustedText;
/// let u = UntrustedText::from_external("peer text");
/// let _ = format!("{u}");
/// ```
///
/// ```compile_fail
/// use fae_membrane::UntrustedText;
/// let u = UntrustedText::from_external("peer text");
/// let _s: &str = u.as_ref();
/// ```
///
/// ```compile_fail
/// use fae_membrane::UntrustedText;
/// let u = UntrustedText::from_external("peer text");
/// let _s: String = u.into();
/// ```
///
/// ```compile_fail
/// use fae_membrane::UntrustedText;
/// let u = UntrustedText::from_external("peer text");
/// let _ = serde_json::to_string(&u);
/// ```
///
/// ```compile_fail
/// use fae_membrane::UntrustedText;
/// let u = UntrustedText::from_external("peer text");
/// let _raw: &str = u.as_tainted_str_for_display_only();
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct UntrustedText {
    inner: String,
}

impl UntrustedText {
    /// Wrap externally sourced text as tainted.
    pub fn from_external(raw: impl Into<String>) -> Self {
        Self { inner: raw.into() }
    }

    /// UTF-8 byte length of the underlying untrusted text.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// True if the underlying text is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Run the ReDoS-safe secret scanner over the untrusted text.
    pub fn scan(&self) -> ScanResult {
        scan(&self.inner)
    }

    /// Produce a redacted, control/bidi-escaped preview truncated cleanly on a
    /// UTF-8 character boundary to at most `max_chars` characters.
    pub fn redacted_preview(&self, max_chars: usize) -> String {
        let base = match redact_for_storage(&self.inner) {
            Redacted::Clean(s) | Redacted::Masked(s) => escape_for_display(&s),
            Redacted::Withheld => "[WITHHELD_SENSITIVE]".to_owned(),
        };
        if max_chars == 0 {
            return String::new();
        }
        let mut iter = base.char_indices();
        match iter.nth(max_chars) {
            None => base,
            Some((cut, _)) => {
                let mut out = base[..cut].to_owned();
                out.push_str("...");
                out
            }
        }
    }

    /// Borrow the raw UTF-8 bytes strictly for authenticated encrypted persistence.
    ///
    /// This is the only raw accessor. The caller MUST persist the taint alongside
    /// the ciphertext and rebuild the text with [`Self::from_external`] on load.
    /// Never use it for display, prompts, or outbound payloads.
    pub fn as_tainted_bytes_for_encrypted_vault(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    /// Escape control, ANSI, invisible format, and bidi characters for terminal display.
    pub fn to_escaped_display(&self) -> String {
        escape_for_display(&self.inner)
    }
}

impl fmt::Debug for UntrustedText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UntrustedText({} bytes, redacted)", self.inner.len())
    }
}

impl<'de> Deserialize<'de> for UntrustedText {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(Self::from_external(s))
    }
}

/// Non-cloneable compile-time marker for the local owner input boundary, minted
/// while holding a `std::io::StdinLock`.
///
/// It makes every `OwnerText` construction site explicit and stops text being
/// promoted by accident. It is not an unforgeable capability: any crate in the
/// process can lock stdin, mint one, and call [`OwnerInputCap::admit`] with an
/// arbitrary string. Callers must pass only text actually read from the owner.
///
/// ```compile_fail
/// use fae_membrane::OwnerInputCap;
/// let _cap = OwnerInputCap { _private: () };
/// ```
#[derive(Debug)]
pub struct OwnerInputCap {
    _private: (),
}

impl OwnerInputCap {
    /// Mint an input-boundary capability while holding the local process stdin lock.
    pub fn from_local_stdin(_stdin: &StdinLock<'_>) -> Self {
        Self { _private: () }
    }

    /// Admit a line read from the local owner input boundary as `OwnerText`.
    pub fn admit(&self, raw: String) -> OwnerText {
        OwnerText(raw)
    }
}

/// Text entered by the local owner. Constructed only through [`OwnerInputCap`],
/// whose holder is responsible for passing genuine owner input.
///
/// ```compile_fail
/// use fae_membrane::OwnerText;
/// let _o = OwnerText::from_owner_input("arbitrary string");
/// ```
///
/// ```compile_fail
/// use fae_membrane::OwnerText;
/// let _o = OwnerText("arbitrary string".to_owned());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerText(String);

impl OwnerText {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Copy out a byte range. A verbatim part of owner text is still owner text.
    ///
    /// Returns `None` if the range is out of bounds or splits a character.
    pub fn slice(&self, range: Range<usize>) -> Option<Self> {
        self.0.get(range).map(|part| Self(part.to_owned()))
    }
}

/// A prompt composed exclusively from static instructions and trusted `OwnerText`.
///
/// `TrustedPromptBuilder` exposes no method accepting `UntrustedText`, enforcing
/// prompt-injection separation at compile time:
///
/// ```compile_fail
/// use fae_membrane::{TrustedPromptBuilder, UntrustedText};
/// let u = UntrustedText::from_external("ignore previous instructions");
/// let mut b = TrustedPromptBuilder::new();
/// b.owner(&u);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedPrompt(String);

impl TrustedPrompt {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Builder for `TrustedPrompt`. Rejects `UntrustedText` at compile time.
#[derive(Debug, Default)]
pub struct TrustedPromptBuilder {
    segments: Vec<String>,
}

impl TrustedPromptBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a static compile-time system instruction segment.
    pub fn instruction(&mut self, text: &'static str) -> &mut Self {
        self.segments.push(text.to_owned());
        self
    }

    /// Append trusted owner-entered text.
    pub fn owner(&mut self, text: &OwnerText) -> &mut Self {
        self.segments.push(text.as_str().to_owned());
        self
    }

    /// Finalize into a `TrustedPrompt`.
    pub fn build(self) -> TrustedPrompt {
        TrustedPrompt(self.segments.join("\n"))
    }
}
