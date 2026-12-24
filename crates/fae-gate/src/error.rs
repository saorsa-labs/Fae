use fae_membrane::DenyReason;
use thiserror::Error;

use crate::matrix::MatrixDenyReason;

/// Errors produced by `fae-gate`.
///
/// Never embeds untrusted raw payloads or raw `serde_json::Error` messages
/// (which could quote attacker-controlled input).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GateError {
    #[error("randomness generation failed")]
    RngFailure,
    #[error("authorization matrix denied action: {0:?}")]
    MatrixDenied(MatrixDenyReason),
    #[error("action requires an approved capsule")]
    CapsuleRequired,
    #[error("egress membrane denied action: {0:?}")]
    EgressDenied(DenyReason),
    #[error("approval prompt exceeds maximum size ({len} > {max} bytes)")]
    ShownTextTooLarge { len: usize, max: usize },
    #[error("pending action not found or already consumed")]
    PendingNotFound,
    #[error("pending approval request has expired")]
    PendingExpired,
    #[error("too many pending approval requests (max {max})")]
    TooManyPending { max: usize },
    #[error("too many outstanding unconsumed capsule nonces (max {max})")]
    TooManyIssuedNonces { max: usize },
    #[error("only typed local owner input may approve an irreversible commit")]
    ApproverMustBeOwner,
    #[error("shown_sha256 does not match pending approval text")]
    ShownHashMismatch,
    #[error("capsule nonce is unknown or already used")]
    UnknownOrReplayedNonce,
    #[error("invalid Ed25519 signature")]
    InvalidSignature,
    #[error("action capsule has expired")]
    CapsuleExpired,
    #[error("clock rollback detected during capsule authorization")]
    ClockRollback,
    #[error("authorised action has already been claimed")]
    ActionAlreadyClaimed,
    #[error("authorised action cannot be settled as committed before being claimed")]
    ActionNotClaimed,
    #[error("audit log write failed: {0}")]
    AuditIo(String),
    #[error("audit log integrity error: {0}")]
    AuditCorrupt(&'static str),
    #[error("audit log lock poisoned")]
    LockPoisoned,
    #[error("inbound envelope exceeds maximum size ({len} > {max} bytes)")]
    EnvelopeTooLarge { len: usize, max: usize },
    #[error("invalid JSON ({category} at line {line}, column {column})")]
    InvalidJson {
        category: &'static str,
        line: usize,
        column: usize,
    },
    #[error("invalid envelope_id (must be 1..=64 ASCII [A-Za-z0-9._:-])")]
    InvalidEnvelopeId,
    #[error("replayed envelope_id detected")]
    ReplayedEnvelope,
    #[error("replay store is full; refusing new envelopes")]
    ReplayStoreFull,
    #[error("replay store failed: {0}")]
    ReplayStoreFailed(String),
    #[error("unsupported envelope schema version: {0}")]
    UnsupportedSchemaVersion(u16),
    #[error("envelope sender does not match transport sender")]
    EnvelopeSenderMismatch,
    #[error("no pinned verification key for sender")]
    UnknownSenderKey,
    #[error("pinned key is not a usable Ed25519 public key")]
    InvalidPinnedKey,
    #[error("malformed base64 signature")]
    InvalidSignatureEncoding,
}

impl GateError {
    pub(crate) fn from_serde_json(err: &serde_json::Error) -> Self {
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
