use std::fmt;

use fae_membrane::{escape_for_display, Label, OwnerText, UntrustedText};
use zeroize::Zeroizing;

use crate::error::VaultError;

/// Random 128-bit identifier of a record or pending edit.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordId([u8; 16]);

impl RecordId {
    pub fn random() -> Result<Self, VaultError> {
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).map_err(|_| VaultError::RngFailure)?;
        Ok(Self(bytes))
    }

    /// Parse exactly 32 lowercase hexadecimal characters.
    pub fn parse(s: &str) -> Result<Self, VaultError> {
        if s.len() != 32 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(VaultError::InvalidId);
        }
        u128::from_str_radix(s, 16)
            .map(|n| Self(n.to_be_bytes()))
            .map_err(|_| VaultError::InvalidId)
    }

    pub(crate) const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    pub(crate) const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

impl fmt::Display for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", u128::from_be_bytes(self.0))
    }
}

impl fmt::Debug for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordId({self})")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopStatus {
    Open,
    Resolved,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    Memory,
    /// Something the owner still has to follow up.
    OpenLoop(LoopStatus),
}

/// Text to store. The variant decides the persisted taint flag, so it cannot be
/// passed separately or forgotten.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NewText {
    Owner(OwnerText),
    Untrusted(UntrustedText),
}

impl NewText {
    pub fn is_tainted(&self) -> bool {
        matches!(self, Self::Untrusted(_))
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owner(text) => text.as_str().as_bytes(),
            Self::Untrusted(text) => text.as_tainted_bytes_for_encrypted_vault(),
        }
    }
}

impl From<OwnerText> for NewText {
    fn from(text: OwnerText) -> Self {
        Self::Owner(text)
    }
}

impl From<UntrustedText> for NewText {
    fn from(text: UntrustedText) -> Self {
        Self::Untrusted(text)
    }
}

/// Untainted text loaded from the vault, zeroized on drop.
///
/// It is not `OwnerText`: reloading stored text is not fresh owner input, so it
/// cannot enter a trusted prompt.
///
/// ```compile_fail
/// fn promote(b: &mut fae_membrane::TrustedPromptBuilder, t: &fae_vault::StoredText) {
///     b.owner(t);
/// }
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct StoredText(Zeroizing<String>);

impl StoredText {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn to_escaped_display(&self) -> String {
        escape_for_display(&self.0)
    }
}

impl fmt::Debug for StoredText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StoredText({} bytes, redacted)", self.0.len())
    }
}

/// Text loaded from the vault. Tainted text is only ever `Untrusted`.
///
/// ```compile_fail
/// fn promote(b: &mut fae_membrane::TrustedPromptBuilder, t: &fae_vault::LoadedText) {
///     b.owner(t);
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadedText {
    Stored(StoredText),
    Untrusted(UntrustedText),
}

impl LoadedText {
    pub(crate) fn new(text: Zeroizing<String>, tainted: bool) -> Self {
        if tainted {
            Self::Untrusted(UntrustedText::from_external(text.as_str()))
        } else {
            Self::Stored(StoredText(text))
        }
    }

    pub fn is_tainted(&self) -> bool {
        matches!(self, Self::Untrusted(_))
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Stored(text) => text.as_str().as_bytes(),
            Self::Untrusted(text) => text.as_tainted_bytes_for_encrypted_vault(),
        }
    }
}

/// A record to insert.
#[derive(Debug, Clone)]
pub struct NewRecord {
    /// Chosen by the caller so the write can be audited before it happens.
    pub id: RecordId,
    pub kind: RecordKind,
    pub label: Label,
    pub text: NewText,
    pub now_ms: u64,
}

/// A decrypted record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub id: RecordId,
    pub kind: RecordKind,
    pub label: Label,
    pub text: LoadedText,
    /// Starts at 1 and increases with every update.
    pub revision: u64,
    pub created_ms: u64,
    pub updated_ms: u64,
}

/// A change made while offline. `T` is [`NewText`] going in and [`LoadedText`]
/// coming out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditOp<T> {
    Create {
        kind: RecordKind,
        text: T,
    },
    Replace {
        target: RecordId,
        base_revision: u64,
        text: T,
    },
    Delete {
        target: RecordId,
        base_revision: u64,
    },
}

impl<T> EditOp<T> {
    pub(crate) fn text(&self) -> Option<&T> {
        match self {
            Self::Create { text, .. } | Self::Replace { text, .. } => Some(text),
            Self::Delete { .. } => None,
        }
    }
}

/// Delivery state of a [`PendingEdit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditState {
    Pending,
    /// Handed to a transport. After a restart the outcome is unknown, so it is never
    /// submitted again automatically.
    Submitted {
        logical_id: String,
    },
    Failed {
        reason: String,
    },
}

/// A pending edit to enqueue.
#[derive(Debug, Clone)]
pub struct NewEdit {
    pub label: Label,
    pub op: EditOp<NewText>,
    pub now_ms: u64,
}

/// A decrypted outbox entry. The outbox only stores edits; submitting one still has to
/// be authorised by `fae-gate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingEdit {
    pub id: RecordId,
    /// Position in the queue.
    pub seq: u64,
    pub label: Label,
    pub op: EditOp<LoadedText>,
    pub state: EditState,
    pub created_ms: u64,
    pub updated_ms: u64,
}
