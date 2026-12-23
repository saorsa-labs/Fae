use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Errors returned by `fae-membrane` constructors and bounded structures.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MembraneError {
    #[error("invalid agent id: expected exactly 64 hexadecimal characters")]
    InvalidAgentId,
    #[error("recipient set must not be empty")]
    EmptyRecipientSet,
    #[error("invalid compartment slug")]
    InvalidCompartment,
    #[error("observer ledger is full (capacity {capacity})")]
    LedgerFull { capacity: usize },
}

/// 32-byte x0x agent identifier, formatted strictly as 64 lowercase hex characters.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AgentId([u8; 32]);

impl AgentId {
    /// Construct an `AgentId` from raw 32 bytes.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Parse exactly 64 hexadecimal characters into an `AgentId`.
    pub fn parse(s: &str) -> Result<Self, MembraneError> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return Err(MembraneError::InvalidAgentId);
        }
        let mut out = [0u8; 32];
        for (i, &[hi, lo]) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let hi = decode_hex_nibble(hi).ok_or(MembraneError::InvalidAgentId)?;
            let lo = decode_hex_nibble(lo).ok_or(MembraneError::InvalidAgentId)?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }

    /// Borrow the underlying 32 bytes.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode as 64 lowercase hexadecimal characters.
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

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl fmt::Display for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AgentId({})", self.to_hex())
    }
}

impl Serialize for AgentId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for AgentId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Logical recipient of an egress flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum Recipient {
    Owner,
    Agent(AgentId),
}

/// Non-empty set of recipients.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RecipientSet(BTreeSet<Recipient>);

impl RecipientSet {
    /// Construct a non-empty `RecipientSet`.
    pub fn new(iter: impl IntoIterator<Item = Recipient>) -> Result<Self, MembraneError> {
        let set: BTreeSet<Recipient> = iter.into_iter().collect();
        if set.is_empty() {
            return Err(MembraneError::EmptyRecipientSet);
        }
        Ok(Self(set))
    }

    /// Construct a singleton recipient set.
    pub fn singleton(recipient: Recipient) -> Self {
        let mut set = BTreeSet::new();
        set.insert(recipient);
        Self(set)
    }

    /// Convenience constructor for `{Recipient::Owner}`.
    pub fn owner_only() -> Self {
        Self::singleton(Recipient::Owner)
    }

    /// Check whether `recipient` is present.
    pub fn contains(&self, recipient: &Recipient) -> bool {
        self.0.contains(recipient)
    }

    /// True if every recipient in `self` is contained in `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.0.is_subset(&other.0)
    }

    /// Number of recipients in the set (always `>= 1`).
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Always false for a valid `RecipientSet`.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterate over recipients in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = &Recipient> {
        self.0.iter()
    }
}

impl<'de> Deserialize<'de> for RecipientSet {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let set = BTreeSet::<Recipient>::deserialize(deserializer)?;
        if set.is_empty() {
            return Err(serde::de::Error::custom("recipient set must not be empty"));
        }
        Ok(Self(set))
    }
}

/// Non-linear data classification tier.
///
/// Explicitly does NOT implement `Ord` or `PartialOrd`: tiers are not linearly
/// comparable because `T3Shareable` is scoped to an exact `RecipientSet`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tier", content = "recipients", rename_all = "snake_case")]
pub enum DataTier {
    /// Secrets that must never egress under any circumstance.
    T0Secret,
    /// Sealed local material that must never egress.
    T1Sealed,
    /// Private owner-only data; may egress only to `Recipient::Owner`.
    T2Private,
    /// Shareable only with an exact subset of the specified `RecipientSet`.
    T3Shareable(RecipientSet),
}

/// Validated compartment slug (`1..=64` ASCII chars: `[a-z0-9][a-z0-9._-]*`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Compartment(String);

impl Compartment {
    /// Parse and validate a compartment slug.
    pub fn parse(raw: &str) -> Result<Self, MembraneError> {
        let bytes = raw.as_bytes();
        if bytes.is_empty() || bytes.len() > 64 {
            return Err(MembraneError::InvalidCompartment);
        }
        if !matches!(bytes[0], b'a'..=b'z' | b'0'..=b'9') {
            return Err(MembraneError::InvalidCompartment);
        }
        if !bytes
            .iter()
            .all(|&b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
        {
            return Err(MembraneError::InvalidCompartment);
        }
        Ok(Self(raw.to_owned()))
    }

    /// Borrow the validated compartment slug.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Compartment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Compartment {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Security label attached to data passing through the egress membrane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Label {
    pub tier: DataTier,
    pub compartment: Compartment,
}
