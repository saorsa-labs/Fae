use std::collections::BTreeMap;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use fae_membrane::{AgentId, UntrustedText};
use serde::{Deserialize, Serialize};

use crate::audit::{sanitize_audit_id, AuditLog, AuditRecord};
use crate::error::GateError;
use crate::replay::ReplayVerdict;

/// Hard pre-parse cap for inbound peer envelopes (64 KiB).
pub const MAX_ENVELOPE_BYTES: usize = 64 * 1024;

/// Supported wire schema version for `PeerEnvelope`.
pub const SUPPORTED_ENVELOPE_SCHEMA_VERSION: u16 = 1;

const ENVELOPE_SIGNING_DOMAIN: &[u8] = b"fae.gate.envelope.v1\0";

/// Allowed inbound envelope kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeKind {
    DirectMessage,
    ConsentReceipt,
    ConsentRevocation,
    MemoryShareOffer,
    PresenceUpdate,
}

impl EnvelopeKind {
    const fn tag(self) -> u8 {
        match self {
            Self::DirectMessage => 1,
            Self::ConsentReceipt => 2,
            Self::ConsentRevocation => 3,
            Self::MemoryShareOffer => 4,
            Self::PresenceUpdate => 5,
        }
    }
}

/// Pinned Ed25519 verifying keys keyed by `AgentId`.
///
/// No `AcceptAll` or unauthenticated bypass exists.
#[derive(Debug, Default, Clone)]
pub struct PinnedKeys {
    keys: BTreeMap<AgentId, VerifyingKey>,
}

impl PinnedKeys {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, agent_id: AgentId, key: VerifyingKey) {
        self.keys.insert(agent_id, key);
    }

    /// Pin a key given as raw bytes, rejecting invalid and small-order points.
    pub fn insert_bytes(&mut self, agent_id: AgentId, key: &[u8; 32]) -> Result<(), GateError> {
        let key = VerifyingKey::from_bytes(key).map_err(|_| GateError::InvalidPinnedKey)?;
        if key.is_weak() {
            return Err(GateError::InvalidPinnedKey);
        }
        self.insert(agent_id, key);
        Ok(())
    }

    pub fn get(&self, agent_id: &AgentId) -> Option<&VerifyingKey> {
        self.keys.get(agent_id)
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Wire format of a signed peer envelope (`deny_unknown_fields`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerEnvelope {
    pub schema_version: u16,
    pub envelope_id: String,
    pub sender_id: AgentId,
    pub kind: EnvelopeKind,
    pub body: String,
    pub signature_b64: String,
}

impl PeerEnvelope {
    /// Construct and sign a `PeerEnvelope` with a real Ed25519 `SigningKey`.
    pub fn sign(
        signing_key: &SigningKey,
        envelope_id: String,
        sender_id: AgentId,
        kind: EnvelopeKind,
        body: String,
    ) -> Self {
        let mut env = Self {
            schema_version: SUPPORTED_ENVELOPE_SCHEMA_VERSION,
            envelope_id,
            sender_id,
            kind,
            body,
            signature_b64: String::new(),
        };
        let sig = signing_key.sign(&env.canonical_signing_bytes());
        env.signature_b64 = BASE64_STANDARD.encode(sig.to_bytes());
        env
    }

    /// Canonical domain-separated length-prefixed bytes signed by the peer.
    pub fn canonical_signing_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + self.body.len());
        out.extend_from_slice(ENVELOPE_SIGNING_DOMAIN);
        out.extend_from_slice(&self.schema_version.to_be_bytes());
        push_len_prefixed(&mut out, self.envelope_id.as_bytes());
        out.extend_from_slice(self.sender_id.as_bytes());
        out.push(self.kind.tag());
        push_len_prefixed(&mut out, self.body.as_bytes());
        out
    }
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    out.extend_from_slice(bytes);
}

/// Verified inbound peer envelope whose body is strictly quarantined as `UntrustedText`.
#[derive(Debug, Clone)]
pub struct AcceptedEnvelope {
    envelope_id: String,
    sender_id: AgentId,
    kind: EnvelopeKind,
    text: UntrustedText,
}

impl AcceptedEnvelope {
    pub fn envelope_id(&self) -> &str {
        &self.envelope_id
    }

    pub fn sender_id(&self) -> AgentId {
        self.sender_id
    }

    pub fn kind(&self) -> EnvelopeKind {
        self.kind
    }

    /// Borrow the peer payload strictly as `UntrustedText`.
    pub fn text(&self) -> &UntrustedText {
        &self.text
    }
}

/// Whether the message carrying an envelope is one the owner has already been shown.
///
/// This only decides what is audited. Every check is the same for all of them, and
/// whether an envelope is accepted never depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// Not known to have been shown. A rejection is audited.
    New,
    /// The same stored message, read again. Its rejection is audited already or, for an
    /// envelope that was accepted, is no evidence of a replay.
    Reread,
    /// It may have been shown before: what was shown could not be looked up. A rejection is
    /// audited, except as a replay, which this may well not be.
    Unknown,
}

/// Validate an inbound `envelope_id` strictly before accepting or signing.
fn is_valid_envelope_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

/// Validate, verify, deduplicate, audit, and quarantine an inbound peer envelope.
///
/// Enforces:
/// 1. Pre-parse 64 KiB cap (`MAX_ENVELOPE_BYTES`).
/// 2. Strict JSON schema (`#[serde(deny_unknown_fields)]`) with sanitized errors.
/// 3. Valid `envelope_id` (`1..=64` ASCII `[A-Za-z0-9._:-]`).
/// 4. `schema_version == 1`.
/// 5. `envelope.sender_id == *transport_sender`.
/// 6. Strict Ed25519 signature verification (`verify_strict`) against `PinnedKeys`.
/// 7. Replay protection over `(sender_id, envelope_id)`, rejecting on any store error.
///
/// # Showing an accepted envelope
///
/// Acceptance is audited before this returns. If that fails the envelope is not used up.
/// Its id is stored only by [`AuditLog::confirm_envelopes_shown`], which the caller must
/// call after showing it. A crash in between means that it is accepted, audited and shown
/// once more by the next process, never that it is lost. So two `envelope_accepted`
/// records for one id mean that showing it was interrupted.
///
/// That is only right for envelopes whose sole effect is to be shown. One that does
/// anything else has to be stored first.
pub fn gate_envelope(
    raw: &[u8],
    transport_sender: &AgentId,
    keys: &PinnedKeys,
    audit: &AuditLog,
    delivery: Delivery,
) -> Result<AcceptedEnvelope, GateError> {
    let sender_hex = transport_sender.to_hex();
    let reject = |envelope_id: &str, reason: &str| {
        if delivery != Delivery::Reread {
            let _ = audit.record(&AuditRecord::EnvelopeRejected {
                envelope_id: envelope_id.to_owned(),
                sender_hex: sender_hex.clone(),
                reason: reason.to_owned(),
            });
        }
    };

    if raw.len() > MAX_ENVELOPE_BYTES {
        reject("<oversized>", "envelope_too_large");
        return Err(GateError::EnvelopeTooLarge {
            len: raw.len(),
            max: MAX_ENVELOPE_BYTES,
        });
    }

    let env: PeerEnvelope = match serde_json::from_slice(raw) {
        Ok(env) => env,
        Err(err) => {
            let gate_err = GateError::from_serde_json(&err);
            reject("<unparsed>", "invalid_json");
            return Err(gate_err);
        }
    };

    let safe_id = sanitize_audit_id(&env.envelope_id);

    if !is_valid_envelope_id(&env.envelope_id) {
        reject(&safe_id, "invalid_envelope_id");
        return Err(GateError::InvalidEnvelopeId);
    }

    if env.schema_version != SUPPORTED_ENVELOPE_SCHEMA_VERSION {
        reject(&safe_id, "unsupported_schema_version");
        return Err(GateError::UnsupportedSchemaVersion(env.schema_version));
    }

    if &env.sender_id != transport_sender {
        reject(&safe_id, "sender_mismatch");
        return Err(GateError::EnvelopeSenderMismatch);
    }

    let Some(verifying_key) = keys.get(transport_sender) else {
        reject(&safe_id, "unknown_sender_key");
        return Err(GateError::UnknownSenderKey);
    };

    let sig_bytes = match BASE64_STANDARD.decode(env.signature_b64.as_bytes()) {
        Ok(bytes) if bytes.len() == 64 => {
            let mut arr = [0u8; 64];
            arr.copy_from_slice(&bytes);
            arr
        }
        _ => {
            reject(&safe_id, "invalid_signature_encoding");
            return Err(GateError::InvalidSignatureEncoding);
        }
    };

    let sig = Signature::from_bytes(&sig_bytes);
    if verifying_key
        .verify_strict(&env.canonical_signing_bytes(), &sig)
        .is_err()
    {
        reject(&safe_id, "invalid_signature");
        return Err(GateError::InvalidSignature);
    }

    // Replay check runs strictly AFTER signature verification so unauthenticated
    // forgeries cannot reserve an id or reach the store.
    match audit.reserve_envelope(transport_sender, &env.envelope_id) {
        Ok(ReplayVerdict::Fresh) => {}
        Ok(ReplayVerdict::Replayed) => {
            if delivery != Delivery::Unknown {
                reject(&env.envelope_id, "replayed_envelope");
            }
            return Err(GateError::ReplayedEnvelope);
        }
        Err(e) => {
            reject(&env.envelope_id, "replay_store_failed");
            return Err(e);
        }
    }

    if let Err(e) = audit.record(&AuditRecord::EnvelopeAccepted {
        envelope_id: env.envelope_id.clone(),
        sender_hex,
    }) {
        audit.release_envelope(transport_sender, &env.envelope_id);
        return Err(e);
    }

    Ok(AcceptedEnvelope {
        envelope_id: env.envelope_id,
        sender_id: env.sender_id,
        kind: env.kind,
        text: UntrustedText::from_external(env.body),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_bytes_rejects_invalid_and_weak_keys() {
        let agent = AgentId::from_bytes([1; 32]);
        let mut keys = PinnedKeys::new();
        let mut identity = [0; 32];
        identity[0] = 1;
        // Not a curve point, then the small-order identity point.
        let not_a_point = (0..=255u8)
            .map(|b| [b; 32])
            .find(|b| VerifyingKey::from_bytes(b).is_err())
            .expect("some encodings are invalid");
        for bad in [not_a_point, identity] {
            assert_eq!(
                keys.insert_bytes(agent, &bad),
                Err(GateError::InvalidPinnedKey)
            );
        }
        assert!(keys.is_empty());

        let good = SigningKey::from_bytes(&[7; 32]).verifying_key();
        assert_eq!(keys.insert_bytes(agent, good.as_bytes()), Ok(()));
        assert_eq!(keys.get(&agent), Some(&good));
    }
}
