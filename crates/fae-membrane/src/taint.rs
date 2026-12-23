use std::fmt;

use serde::{Deserialize, Deserializer};

use crate::scanner::{redact_for_storage, scan, Redacted, ScanResult};

/// Escape ASCII control characters, ANSI escape bytes, C1 controls, and Unicode
/// bidirectional override/isolate characters so untrusted or user text cannot
/// forge terminal formatting or multi-line approval prompts.
pub fn escape_for_display(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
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
    // ASCII C0 controls and DEL, C1 controls, line/paragraph separators, and Unicode bidi controls.
    code <= 0x1F
        || code == 0x7F
        || (0x80..=0x9F).contains(&code)
        || code == 0x061C
        || code == 0x200E
        || code == 0x200F
        || code == 0x2028
        || code == 0x2029
        || (0x202A..=0x202E).contains(&code)
        || (0x2066..=0x2069).contains(&code)
}

/// Compile-time taint barrier for external/peer-supplied text.
///
/// Intentionally does NOT implement `Deref`, `Display`, `AsRef<str>`,
/// `Into<String>`, or `Serialize`, so untrusted text cannot silently enter
/// prompt instructions, format strings, or outbound JSON payloads.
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

    /// Escape control, ANSI, and bidi characters for terminal display.
    pub fn to_escaped_display(&self) -> String {
        escape_for_display(&self.inner)
    }

    /// Auditable escape hatch for rendering tainted text strictly at a UI display boundary.
    pub fn as_tainted_str_for_display_only(&self) -> &str {
        &self.inner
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

/// Text directly entered by the local owner (constructed only at trusted local input boundaries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerText(String);

impl OwnerText {
    /// Wrap direct local owner input.
    pub fn from_owner_input(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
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
