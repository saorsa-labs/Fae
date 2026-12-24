//! UI-free, text-first NDJSON wire protocol (`fae-io-v1`) with reserved speech
//! extension points (`Via::Speech`, `State::Listening`, `State::Speaking`).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use std::fmt;
use std::io::{BufRead, Read};

use serde::de::Visitor;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use thiserror::Error;

/// Current wire protocol version.
pub const PROTOCOL_VERSION: u16 = 1;

/// Maximum UTF-8 byte length of a single JSONL wire frame (32 KiB).
pub const MAX_LINE_BYTES: usize = 32 * 1024;

const SHOWN_DOMAIN: &[u8] = b"fae.io.v1.shown\0";

/// Errors produced by `fae-io-v1` framing and validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IoError {
    #[error("text exceeds maximum byte limit ({len} > {max})")]
    TextTooLong { len: usize, max: usize },
    #[error("invalid sha256 hex digest: expected 64 lowercase hexadecimal characters")]
    InvalidSha256Hex,
    #[error("input line exceeds maximum byte limit ({max} bytes)")]
    LineTooLong { max: usize },
    #[error("invalid UTF-8 in input line")]
    InvalidUtf8,
    #[error("JSON parse error ({category} at line {line}, column {column})")]
    InvalidJson {
        category: &'static str,
        line: usize,
        column: usize,
    },
    #[error("I/O error: {0}")]
    Io(String),
}

impl IoError {
    fn from_serde_json(err: &serde_json::Error) -> Self {
        let category = match err.classify() {
            serde_json::error::Category::Io => "io",
            serde_json::error::Category::Syntax => "syntax",
            serde_json::error::Category::Data => "data",
            serde_json::error::Category::Eof => "eof",
        };
        Self::InvalidJson {
            category,
            line: err.line(),
            column: err.column(),
        }
    }
}

/// UTF-8 string whose byte length is strictly bounded by `N` (enforced during `Deserialize`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BoundedText<const N: usize>(String);

impl<const N: usize> BoundedText<N> {
    pub const fn empty() -> Self {
        Self(String::new())
    }

    pub fn new(raw: impl Into<String>) -> Result<Self, IoError> {
        let s = raw.into();
        if s.len() > N {
            return Err(IoError::TextTooLong {
                len: s.len(),
                max: N,
            });
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<const N: usize> fmt::Display for BoundedText<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<const N: usize> Serialize for BoundedText<N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de, const N: usize> Deserialize<'de> for BoundedText<N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_str(BoundedTextVisitor::<N>)
    }
}

/// Checks the byte limit before copying, so oversized input is never cloned
/// into an owned `String`.
///
/// Streaming callers must still cap raw input themselves (see
/// [`read_bounded_line`]): the JSON parser may buffer an escaped string before
/// this visitor sees it.
struct BoundedTextVisitor<const N: usize>;

impl<const N: usize> Visitor<'_> for BoundedTextVisitor<N> {
    type Value = BoundedText<N>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a string of at most {N} UTF-8 bytes")
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if v.len() > N {
            return Err(E::custom(IoError::TextTooLong {
                len: v.len(),
                max: N,
            }));
        }
        Ok(BoundedText(v.to_owned()))
    }
}

/// Identifier of an outstanding `Output::Ask` prompt.
pub type AskId = BoundedText<64>;

/// 32-byte SHA-256 digest serialized as 64 lowercase hexadecimal characters,
/// with constant-time equality comparison.
#[derive(Clone, Copy)]
pub struct Sha256Hex([u8; 32]);

impl Sha256Hex {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn parse(s: &str) -> Result<Self, IoError> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return Err(IoError::InvalidSha256Hex);
        }
        let mut out = [0u8; 32];
        for (i, &[hi, lo]) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let hi = decode_lower_hex(hi).ok_or(IoError::InvalidSha256Hex)?;
            let lo = decode_lower_hex(lo).ok_or(IoError::InvalidSha256Hex)?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in &self.0 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }
}

fn decode_lower_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

impl PartialEq for Sha256Hex {
    fn eq(&self, other: &Self) -> bool {
        bool::from(self.0.ct_eq(&other.0))
    }
}

impl Eq for Sha256Hex {}

impl fmt::Debug for Sha256Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sha256Hex({})", self.to_hex())
    }
}

impl fmt::Display for Sha256Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for Sha256Hex {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Sha256Hex {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Input modality (`Speech` is reserved for future ASR integration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Via {
    Typed,
    Speech,
}

/// Decision submitted in response to an `Output::Ask`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Choice {
    Approve,
    Decline,
    Pick(u8),
}

/// Lifecycle state emitted via `Output::Status`.
///
/// `Listening` and `Speaking` are reserved for future voice support and are
/// never emitted in PR 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Ready,
    Thinking,
    Listening,
    Speaking,
    Stopped,
}

/// Inbound protocol frame from a client/UI to Fae.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Input {
    Hello {
        version: u16,
    },
    Say {
        via: Via,
        text: BoundedText<4096>,
    },
    /// Text that the client's user pasted, or may have. It is never run as a command, and
    /// cannot send or save anything.
    ///
    /// A kind of its own and not a [`Via`], so that a `Decide` cannot carry it.
    Pasted {
        text: BoundedText<4096>,
    },
    Decide {
        ask_id: AskId,
        via: Via,
        choice: Choice,
        shown_sha256: Sha256Hex,
    },
    Stop {},
}

/// Outbound protocol frame from Fae to a client/UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Output {
    Status {
        state: State,
    },
    Reply {
        text: BoundedText<4096>,
    },
    Ask {
        ask_id: AskId,
        shown: BoundedText<4096>,
        shown_sha256: Sha256Hex,
    },
    Retract {
        ask_id: AskId,
    },
}

/// Compute the domain-separated SHA-256 digest of a confirmation `shown` string.
pub fn shown_sha256(shown: &str) -> Sha256Hex {
    let mut hasher = Sha256::new();
    hasher.update(SHOWN_DOMAIN);
    hasher.update(shown.as_bytes());
    Sha256Hex::from_bytes(hasher.finalize().into())
}

/// Read a single newline-delimited UTF-8 line while capping memory to `max_bytes`
/// during reading (never allocates an unbounded line buffer).
pub fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, IoError> {
    let mut raw = Vec::new();
    let mut limited = reader.take(max_bytes.saturating_add(1) as u64);
    let n = limited
        .read_until(b'\n', &mut raw)
        .map_err(|e| IoError::Io(e.to_string()))?;
    if n == 0 {
        return Ok(None);
    }
    if raw.len() > max_bytes {
        return Err(IoError::LineTooLong { max: max_bytes });
    }
    let line = String::from_utf8(raw).map_err(|_| IoError::InvalidUtf8)?;
    Ok(Some(line))
}

/// Parse a single JSONL `Input` line, enforcing `MAX_LINE_BYTES` and `deny_unknown_fields`.
pub fn parse_input_line(line: &str) -> Result<Input, IoError> {
    if line.len() > MAX_LINE_BYTES {
        return Err(IoError::LineTooLong {
            max: MAX_LINE_BYTES,
        });
    }
    serde_json::from_str(line).map_err(|e| IoError::from_serde_json(&e))
}

/// Serialize an `Output` frame as a single-line JSON string (without trailing newline).
pub fn encode_output_line(output: &Output) -> Result<String, IoError> {
    serde_json::to_string(output).map_err(|e| IoError::from_serde_json(&e))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use proptest::prelude::*;

    use super::*;

    #[test]
    fn input_and_output_roundtrip_all_variants() {
        let digest = shown_sha256("Send DM to peer: hello");
        let inputs = vec![
            Input::Hello {
                version: PROTOCOL_VERSION,
            },
            Input::Say {
                via: Via::Typed,
                text: BoundedText::new("/status").expect("fits"),
            },
            Input::Say {
                via: Via::Speech,
                text: BoundedText::new("hello").expect("fits"),
            },
            Input::Pasted {
                text: BoundedText::new("two\nlines").expect("fits"),
            },
            Input::Decide {
                ask_id: AskId::new("ask-1").expect("fits"),
                via: Via::Typed,
                choice: Choice::Approve,
                shown_sha256: digest,
            },
            Input::Decide {
                ask_id: AskId::new("ask-2").expect("fits"),
                via: Via::Typed,
                choice: Choice::Pick(2),
                shown_sha256: digest,
            },
            Input::Stop {},
        ];

        for inp in inputs {
            let line = serde_json::to_string(&inp).expect("ser");
            let parsed = parse_input_line(&line).expect("de");
            assert_eq!(parsed, inp);
        }

        let outputs = vec![
            Output::Status {
                state: State::Ready,
            },
            Output::Status {
                state: State::Listening,
            },
            Output::Status {
                state: State::Speaking,
            },
            Output::Reply {
                text: BoundedText::new("ok").expect("fits"),
            },
            Output::Ask {
                ask_id: AskId::new("ask-1").expect("fits"),
                shown: BoundedText::new("Confirm?").expect("fits"),
                shown_sha256: digest,
            },
            Output::Retract {
                ask_id: AskId::new("ask-1").expect("fits"),
            },
        ];

        for out in outputs {
            let line = encode_output_line(&out).expect("enc");
            let parsed: Output = serde_json::from_str(&line).expect("de");
            assert_eq!(parsed, out);
        }
    }

    #[test]
    fn rejects_unknown_fields_including_on_stop() {
        assert!(parse_input_line(r#"{"type":"stop","extra":true}"#).is_err());
        assert!(parse_input_line(r#"{"type":"hello","version":1,"rogue":1}"#).is_err());
        assert!(
            parse_input_line(r#"{"type":"say","via":"typed","text":"hi","extra":"x"}"#).is_err()
        );
        assert!(
            serde_json::from_str::<Output>(r#"{"type":"status","state":"ready","x":1}"#).is_err()
        );
    }

    #[test]
    fn bounded_text_enforces_byte_limit_during_deserialize() {
        let ok = "a".repeat(4096);
        let ok_json = format!(r#"{{"type":"say","via":"typed","text":"{ok}"}}"#);
        assert!(parse_input_line(&ok_json).is_ok());

        let too_big = "a".repeat(4097);
        let big_json = format!(r#"{{"type":"say","via":"typed","text":"{too_big}"}}"#);
        assert!(parse_input_line(&big_json).is_err());

        // Escaped, reader-backed, and multi-byte strings obey the same byte limit.
        type Four = BoundedText<4>;
        let escaped: Four = serde_json::from_str(r#""a\nb""#).expect("fits");
        assert_eq!(escaped.as_str(), "a\nb");
        assert!(serde_json::from_str::<Four>(r#""ab\ncd""#).is_err());
        assert!(serde_json::from_reader::<_, Four>(Cursor::new(br#""abcde""#)).is_err());
        assert!(serde_json::from_str::<Four>("\"\u{e9}\u{e9}\u{e9}\"").is_err());
    }

    #[test]
    fn pasted_text_is_bounded_and_can_never_be_a_decision() {
        let pasted =
            |text: &str| parse_input_line(&format!(r#"{{"type":"pasted","text":"{text}"}}"#));
        assert_eq!(
            pasted("hi").expect("valid"),
            Input::Pasted {
                text: BoundedText::new("hi").expect("fits")
            }
        );
        assert!(pasted(&"a".repeat(4096)).is_ok());
        assert!(pasted(&"a".repeat(4097)).is_err());

        let digest = shown_sha256("x");
        for bad in [
            r#"{"type":"pasted"}"#.to_owned(),
            r#"{"type":"pasted","text":"hi","via":"typed"}"#.to_owned(),
            r#"{"type":"say","via":"pasted","text":"hi"}"#.to_owned(),
            format!(
                r#"{{"type":"decide","ask_id":"a","via":"pasted","choice":"approve","shown_sha256":"{digest}"}}"#
            ),
            format!(
                r#"{{"type":"pasted","text":"hi","ask_id":"a","choice":"approve","shown_sha256":"{digest}"}}"#
            ),
        ] {
            assert!(parse_input_line(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn read_bounded_line_caps_before_unbounded_allocation() {
        let mut cursor = Cursor::new(vec![b'a'; 100]);
        assert_eq!(
            read_bounded_line(&mut cursor, 32).unwrap_err(),
            IoError::LineTooLong { max: 32 }
        );
    }

    #[test]
    fn read_bounded_line_accepts_usize_max_without_overflow() {
        let mut cursor = Cursor::new(b"hi\nrest".to_vec());
        assert_eq!(
            read_bounded_line(&mut cursor, usize::MAX).expect("no overflow"),
            Some("hi\n".to_owned())
        );
    }

    #[test]
    fn shown_sha256_is_domain_separated_from_raw_sha256() {
        let raw_hash: [u8; 32] = Sha256::digest(b"hello").into();
        let domain_hash = shown_sha256("hello");
        assert_ne!(domain_hash.as_bytes(), &raw_hash);
        assert_eq!(domain_hash, shown_sha256("hello"));
    }

    proptest! {
        #[test]
        fn sha256_hex_roundtrips_any_32_bytes(bytes in any::<[u8; 32]>()) {
            let h = Sha256Hex::from_bytes(bytes);
            let s = h.to_hex();
            prop_assert_eq!(s.len(), 64);
            let parsed = Sha256Hex::parse(&s).expect("valid");
            prop_assert_eq!(parsed, h);
        }
    }
}
