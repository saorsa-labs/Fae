use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use fae_membrane::{
    check_egress, escape_for_display, AgentId, Compartment, DataTier, EgressDecision, Label,
    Recipient, RecipientSet,
};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::Zeroize;

use crate::audit::{
    AuditLog, AuditRecord, IntentState, LocalWriteOp, MutationReceipt, Outcome, PreImage,
};
use crate::clock::{Clock, ClockReading};
use crate::error::GateError;
use crate::matrix::{authorise_matrix, Effect, Origin, Taint, Verdict};
use crate::name::quoted_name;

/// Maximum UTF-8 byte length of an approval `shown` string.
pub const MAX_SHOWN_BYTES: usize = 4096;

/// Maximum number of concurrent pending approval requests held by a `Gate`.
pub const MAX_PENDING_APPROVALS: usize = 64;

/// Maximum number of unconsumed issued capsule nonces held by a `Gate`.
pub const MAX_ISSUED_NONCES: usize = 256;

const DEFAULT_CAPSULE_TTL_MS: u64 = 60_000;
const DEFAULT_PENDING_TTL_MS: u64 = 120_000;
const CAPSULE_VERSION: u8 = 1;
const CAPSULE_DOMAIN: &[u8] = b"fae.gate.capsule.v1\0";
const SHOWN_DOMAIN: &[u8] = b"fae.io.v1.shown\0";

/// Domain-separated SHA-256 over the exact escaped `shown` text presented to the owner.
pub fn compute_shown_sha256(shown: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(SHOWN_DOMAIN);
    hasher.update(shown.as_bytes());
    hasher.finalize().into()
}

pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Mutating action governed by `Gate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    SendDm {
        to: AgentId,
        body: String,
        label: Label,
        from_compartment: Compartment,
    },
}

impl Action {
    /// Effect class is derived strictly from the action variant — never caller-supplied.
    pub const fn effect(&self) -> Effect {
        match self {
            Self::SendDm { .. } => Effect::IrreversibleCommit,
        }
    }

    fn check_egress(&self) -> EgressDecision {
        match self {
            Self::SendDm {
                to,
                body,
                label,
                from_compartment,
            } => {
                let recipients = RecipientSet::singleton(Recipient::Agent(*to));
                check_egress(label, from_compartment, &recipients, body)
            }
        }
    }

    fn pre_image(&self) -> PreImage {
        match self {
            Self::SendDm { .. } => PreImage::ExternalNoPriorState,
        }
    }

    fn recipient(&self) -> Option<AgentId> {
        match self {
            Self::SendDm { to, .. } => Some(*to),
        }
    }

    /// What the owner is asked to approve. `to_name` is what they call the recipient. It is
    /// only shown, always beside the whole agent id, and is no part of the action.
    fn format_shown(&self, taint: Taint, to_name: Option<&str>) -> String {
        let tainted = match taint {
            Taint::Clean => "",
            Taint::Untrusted => "[TAINTED: derived from untrusted input] ",
        };
        match self {
            Self::SendDm {
                to,
                body,
                from_compartment,
                ..
            } => {
                let recipient = match to_name {
                    // The word "agent" also keeps a name written from right to left from
                    // moving the digits that the id may begin with.
                    Some(name) => format!("{}, agent {to}", quoted_name(name)),
                    None => to.to_string(),
                };
                let body = escape_for_display(body);
                format!("{tainted}Send DM to {recipient} (compartment: {from_compartment}): {body}")
            }
        }
    }

    fn write_canonical(&self, out: &mut Vec<u8>) {
        match self {
            Self::SendDm {
                to,
                body,
                label,
                from_compartment,
            } => {
                out.push(1u8); // variant tag: SendDm
                out.extend_from_slice(to.as_bytes());
                push_len_prefixed(out, body.as_bytes());
                push_len_prefixed(out, from_compartment.as_str().as_bytes());
                push_len_prefixed(out, label.compartment.as_str().as_bytes());
                write_tier_canonical(&label.tier, out);
            }
        }
    }
}

fn write_tier_canonical(tier: &DataTier, out: &mut Vec<u8>) {
    match tier {
        DataTier::T0Secret => out.push(0),
        DataTier::T1Sealed => out.push(1),
        DataTier::T2Private => out.push(2),
        DataTier::T3Shareable(set) => {
            out.push(3);
            out.extend_from_slice(&(set.len() as u64).to_be_bytes());
            for recipient in set.iter() {
                match recipient {
                    Recipient::Owner => out.push(0),
                    Recipient::Agent(id) => {
                        out.push(1);
                        out.extend_from_slice(id.as_bytes());
                    }
                }
            }
        }
    }
}

fn write_origin_canonical(origin: &Origin, out: &mut Vec<u8>) {
    match origin {
        Origin::OwnerTyped => out.push(0),
        Origin::OwnerSpeech => out.push(1),
        Origin::Model => out.push(2),
        Origin::Peer(id) => {
            out.push(3);
            out.extend_from_slice(id.as_bytes());
        }
    }
}

fn write_taint_canonical(taint: Taint, out: &mut Vec<u8>) {
    match taint {
        Taint::Clean => out.push(0),
        Taint::Untrusted => out.push(1),
    }
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    out.extend_from_slice(bytes);
}

/// Identifier of a pending approval request.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PendingId(String);

impl PendingId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Pending approval returned by `Gate::propose`.
#[derive(Debug, Clone)]
pub struct Pending {
    id: PendingId,
    shown: String,
    shown_sha256: [u8; 32],
}

impl Pending {
    pub fn id(&self) -> &PendingId {
        &self.id
    }

    pub fn shown(&self) -> &str {
        &self.shown
    }

    pub fn shown_sha256(&self) -> [u8; 32] {
        self.shown_sha256
    }

    pub fn shown_sha256_hex(&self) -> String {
        encode_hex(&self.shown_sha256)
    }
}

/// A deletion that waits for the owner's approval, made by [`Gate::propose_delete`].
///
/// It holds only the hash of what the owner is shown. Deliberately not `Clone`:
/// [`Gate::delete_approved`] consumes it, so it can be answered only once.
#[must_use = "nothing is deleted before the owner approves"]
#[derive(Debug)]
pub struct PendingDelete {
    record_id: String,
    terms: ApprovalTerms,
}

impl PendingDelete {
    pub fn shown_sha256(&self) -> [u8; 32] {
        self.terms.shown_sha256
    }
}

/// What became of an approved deletion that was attempted.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Deletion<E> {
    /// What the deletion itself returned.
    pub result: Result<(), E>,
    /// Whether `result` could be recorded. The attempt was in any case.
    pub recorded: Result<(), GateError>,
}

/// What an approval has to match, whether of a send or of a deletion.
#[derive(Debug)]
struct ApprovalTerms {
    taint: Taint,
    shown_sha256: [u8; 32],
    proposed: ClockReading,
    expires: ClockReading,
}

impl ApprovalTerms {
    fn new(taint: Taint, shown_sha256: [u8; 32], now: ClockReading, ttl_ms: u64) -> Self {
        Self {
            taint,
            shown_sha256,
            proposed: now,
            expires: ClockReading {
                wall_ms: now.wall_ms.saturating_add(ttl_ms),
                mono_ms: now.mono_ms.saturating_add(ttl_ms),
            },
        }
    }

    fn is_expired(&self, now: ClockReading) -> bool {
        now.wall_ms >= self.expires.wall_ms || now.mono_ms >= self.expires.mono_ms
    }

    /// Check that `approver` may approve `effect`, in time, by the hash of exactly what was
    /// shown.
    fn check(
        &self,
        now: ClockReading,
        effect: Effect,
        approver: &Origin,
        shown_sha256: [u8; 32],
    ) -> Result<(), GateError> {
        if now.wall_ms < self.proposed.wall_ms || now.mono_ms < self.proposed.mono_ms {
            return Err(GateError::ClockRollback);
        }
        if self.is_expired(now) {
            return Err(GateError::PendingExpired);
        }
        // Re-run authorization matrix against the approver's origin so e.g.
        // OwnerSpeech and Peer origins can never approve a commit.
        match authorise_matrix(approver, effect, self.taint) {
            Verdict::Allow | Verdict::NeedsCapsule => {}
            Verdict::Deny(reason) => return Err(GateError::MatrixDenied(reason)),
        }
        if effect == Effect::IrreversibleCommit && *approver != Origin::OwnerTyped {
            return Err(GateError::ApproverMustBeOwner);
        }
        let hash_matches: bool = self.shown_sha256.ct_eq(&shown_sha256).into();
        if !hash_matches {
            return Err(GateError::ShownHashMismatch);
        }
        Ok(())
    }
}

struct PendingEntry {
    origin: Origin,
    action: Action,
    logical_id: String,
    terms: ApprovalTerms,
}

/// Signed, single-use authorization capsule with private fields and canonical
/// domain-separated length-prefixed binary serialization.
#[derive(Debug)]
pub struct ActionCapsule {
    version: u8,
    action: Action,
    origin: Origin,
    taint: Taint,
    logical_id: String,
    shown_sha256: [u8; 32],
    nonce: [u8; 16],
    issued_wall_ms: u64,
    expires_wall_ms: u64,
    issued_mono_ms: u64,
    expires_mono_ms: u64,
    signature: [u8; 64],
}

impl ActionCapsule {
    /// Canonical domain-separated length-prefixed bytes covered by the Ed25519 signature.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(CAPSULE_DOMAIN);
        out.push(self.version);
        self.action.write_canonical(&mut out);
        write_origin_canonical(&self.origin, &mut out);
        write_taint_canonical(self.taint, &mut out);
        push_len_prefixed(&mut out, self.logical_id.as_bytes());
        out.extend_from_slice(&self.shown_sha256);
        out.extend_from_slice(&self.nonce);
        out.extend_from_slice(&self.issued_wall_ms.to_be_bytes());
        out.extend_from_slice(&self.expires_wall_ms.to_be_bytes());
        out.extend_from_slice(&self.issued_mono_ms.to_be_bytes());
        out.extend_from_slice(&self.expires_mono_ms.to_be_bytes());
        out
    }

    /// SHA-256 digest of the signed capsule (canonical bytes + signature).
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"fae.gate.capsule.digest.v1\0");
        hasher.update(self.canonical_bytes());
        hasher.update(self.signature);
        hasher.finalize().into()
    }

    pub fn nonce(&self) -> &[u8; 16] {
        &self.nonce
    }

    pub fn shown_sha256(&self) -> [u8; 32] {
        self.shown_sha256
    }

    pub fn logical_id(&self) -> &str {
        &self.logical_id
    }

    pub fn expires_wall_ms(&self) -> u64 {
        self.expires_wall_ms
    }

    #[cfg(test)]
    pub(crate) fn clone_for_test(&self) -> Self {
        Self {
            version: self.version,
            action: self.action.clone(),
            origin: self.origin.clone(),
            taint: self.taint,
            logical_id: self.logical_id.clone(),
            shown_sha256: self.shown_sha256,
            nonce: self.nonce,
            issued_wall_ms: self.issued_wall_ms,
            expires_wall_ms: self.expires_wall_ms,
            issued_mono_ms: self.issued_mono_ms,
            expires_mono_ms: self.expires_mono_ms,
            signature: self.signature,
        }
    }

    #[cfg(test)]
    pub(crate) fn flip_signature_byte_for_test(&mut self, index: usize, xor_mask: u8) {
        if let Some(b) = self.signature.get_mut(index) {
            *b ^= xor_mask;
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed trait for verifying `ActionCapsule` signatures.
///
/// Only `Ed25519Verifier` implements this trait — there is intentionally ZERO
/// `AcceptAll` or unsigned bypass implementation anywhere in the workspace.
pub trait CapsuleVerifier: sealed::Sealed {
    fn verify(&self, capsule: &ActionCapsule) -> Result<(), GateError>;
}

/// Strict Ed25519 verifier (`verify_strict`) for `ActionCapsule`.
#[derive(Debug, Clone)]
pub struct Ed25519Verifier {
    verifying_key: VerifyingKey,
}

impl Ed25519Verifier {
    pub fn new(verifying_key: VerifyingKey) -> Self {
        Self { verifying_key }
    }
}

impl sealed::Sealed for Ed25519Verifier {}

impl CapsuleVerifier for Ed25519Verifier {
    fn verify(&self, capsule: &ActionCapsule) -> Result<(), GateError> {
        if capsule.version != CAPSULE_VERSION {
            return Err(GateError::InvalidSignature);
        }
        let sig = Signature::from_bytes(&capsule.signature);
        let bytes = capsule.canonical_bytes();
        self.verifying_key
            .verify_strict(&bytes, &sig)
            .map_err(|_| GateError::InvalidSignature)
    }
}

/// Single-use, non-cloneable capability minted exclusively by `Gate::authorise`.
///
/// Explicitly does NOT implement `Clone`, `Copy`, `Default`, `Serialize`, or `Deserialize`.
#[derive(Debug)]
pub struct AuthorisedAction {
    action: Action,
    logical_id: String,
    capsule_digest: [u8; 32],
    pre_image: PreImage,
    intent_wall_ms: u64,
    claimed: AtomicBool,
}

impl AuthorisedAction {
    /// Borrow the authorised action payload.
    pub fn action(&self) -> &Action {
        &self.action
    }

    /// Deterministic idempotency/logical identifier bound to this action.
    pub fn logical_id(&self) -> &str {
        &self.logical_id
    }

    /// SHA-256 digest of the `ActionCapsule` that authorised this action.
    pub fn capsule_digest(&self) -> [u8; 32] {
        self.capsule_digest
    }

    /// State of this action's audited intent before settlement.
    pub fn intent_state(&self) -> IntentState {
        IntentState {
            capsule_digest_hex: encode_hex(&self.capsule_digest),
            recipient: self.action.recipient(),
            outcome: Outcome::Unknown,
        }
    }

    /// Atomically claim single-use execution authority.
    ///
    /// Succeeds at most once across all threads; subsequent calls return
    /// `Err(GateError::ActionAlreadyClaimed)`.
    pub fn claim(&self) -> Result<(), GateError> {
        self.claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| GateError::ActionAlreadyClaimed)
    }
}

struct GateState {
    pending: HashMap<PendingId, PendingEntry>,
    /// Live unconsumed capsule nonces mapped to `(expires_wall_ms, expires_mono_ms)`.
    issued_nonces: HashMap<[u8; 16], (u64, u64)>,
}

impl GateState {
    fn prune_expired_pending(&mut self, now: ClockReading) {
        self.pending.retain(|_, e| !e.terms.is_expired(now));
    }

    fn prune_expired_nonces(&mut self, now: ClockReading) {
        self.issued_nonces
            .retain(|_, &mut (exp_w, exp_m)| now.wall_ms < exp_w && now.mono_ms < exp_m);
    }
}

/// Central policy gate coordinating approval, Ed25519 capsule signing/verification,
/// single-use nonce burning, egress re-checking, and fail-closed audit logging.
pub struct Gate {
    signing_key: SigningKey,
    verifier: Ed25519Verifier,
    audit: AuditLog,
    clock: Box<dyn Clock>,
    ttl_ms: u64,
    pending_ttl_ms: u64,
    next_id: AtomicU64,
    state: Mutex<GateState>,
}

impl Gate {
    /// Open a new `Gate` with a fresh process-ephemeral Ed25519 keypair.
    pub fn open(audit: AuditLog, clock: Box<dyn Clock>) -> Result<Self, GateError> {
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).map_err(|_| GateError::RngFailure)?;
        let signing_key = SigningKey::from_bytes(&seed);
        seed.zeroize();
        let verifier = Ed25519Verifier::new(signing_key.verifying_key());
        Ok(Self {
            signing_key,
            verifier,
            audit,
            clock,
            ttl_ms: DEFAULT_CAPSULE_TTL_MS,
            pending_ttl_ms: DEFAULT_PENDING_TTL_MS,
            next_id: AtomicU64::new(1),
            state: Mutex::new(GateState {
                pending: HashMap::new(),
                issued_nonces: HashMap::new(),
            }),
        })
    }

    /// Override capsule TTL in milliseconds (must be at least 1 ms).
    pub fn with_capsule_ttl_ms(mut self, ttl_ms: u64) -> Self {
        self.ttl_ms = ttl_ms.max(1);
        self
    }

    /// Override pending proposal TTL in milliseconds (must be at least 1 ms).
    pub fn with_pending_ttl_ms(mut self, ttl_ms: u64) -> Self {
        self.pending_ttl_ms = ttl_ms.max(1);
        self
    }

    /// Return the process-ephemeral verifying key for this gate instance.
    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Borrow the underlying audit log.
    pub fn audit(&self) -> &AuditLog {
        &self.audit
    }

    /// Propose a mutating action for explicit owner approval.
    pub fn propose(
        &self,
        origin: Origin,
        taint: Taint,
        action: Action,
    ) -> Result<Pending, GateError> {
        self.propose_named(origin, taint, action, None)
    }

    /// Like [`Gate::propose`], also showing `to_name`, the owner's own name for the recipient.
    ///
    /// The name carries no authority. It is part of the shown text and so of `shown_sha256`,
    /// but the action, its capsule and the send are bound to the agent id alone.
    pub fn propose_named(
        &self,
        origin: Origin,
        taint: Taint,
        action: Action,
        to_name: Option<&str>,
    ) -> Result<Pending, GateError> {
        match authorise_matrix(&origin, action.effect(), taint) {
            Verdict::Allow | Verdict::NeedsCapsule => {}
            Verdict::Deny(reason) => return Err(GateError::MatrixDenied(reason)),
        }

        if let EgressDecision::Deny(reason) = action.check_egress() {
            return Err(GateError::EgressDenied(reason));
        }

        let shown = action.format_shown(taint, to_name);
        if shown.len() > MAX_SHOWN_BYTES {
            return Err(GateError::ShownTextTooLarge {
                len: shown.len(),
                max: MAX_SHOWN_BYTES,
            });
        }
        let shown_sha256 = compute_shown_sha256(&shown);

        let now = self.clock.now();
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut rand_suffix = [0u8; 8];
        getrandom::fill(&mut rand_suffix).map_err(|_| GateError::RngFailure)?;
        let id = PendingId(format!("ask-{seq}-{}", encode_hex(&rand_suffix)));
        let logical_id = format!("fae-{seq}-{}", encode_hex(&rand_suffix));

        let mut guard = self.state.lock().map_err(|_| GateError::LockPoisoned)?;
        guard.prune_expired_pending(now);
        if guard.pending.len() >= MAX_PENDING_APPROVALS {
            return Err(GateError::TooManyPending {
                max: MAX_PENDING_APPROVALS,
            });
        }
        guard.pending.insert(
            id.clone(),
            PendingEntry {
                origin,
                action,
                logical_id,
                terms: ApprovalTerms::new(taint, shown_sha256, now, self.pending_ttl_ms),
            },
        );

        Ok(Pending {
            id,
            shown,
            shown_sha256,
        })
    }

    /// Approve a pending action by proving the exact `shown_sha256` displayed to the owner
    /// and binding the approval to the approver's `Origin`.
    pub fn approve(
        &self,
        id: &PendingId,
        approver: Origin,
        shown_sha256: [u8; 32],
    ) -> Result<ActionCapsule, GateError> {
        let now = self.clock.now();
        let entry = {
            let mut guard = self.state.lock().map_err(|_| GateError::LockPoisoned)?;
            let removed = guard.pending.remove(id);
            guard.prune_expired_pending(now);
            removed.ok_or(GateError::PendingNotFound)?
        };

        entry
            .terms
            .check(now, entry.action.effect(), &approver, shown_sha256)?;

        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|_| GateError::RngFailure)?;

        let expires_wall_ms = now.wall_ms.saturating_add(self.ttl_ms);
        let expires_mono_ms = now.mono_ms.saturating_add(self.ttl_ms);

        let mut capsule = ActionCapsule {
            version: CAPSULE_VERSION,
            action: entry.action,
            origin: entry.origin,
            taint: entry.terms.taint,
            logical_id: entry.logical_id,
            shown_sha256: entry.terms.shown_sha256,
            nonce,
            issued_wall_ms: now.wall_ms,
            expires_wall_ms,
            issued_mono_ms: now.mono_ms,
            expires_mono_ms,
            signature: [0u8; 64],
        };

        let sig = self.signing_key.sign(&capsule.canonical_bytes());
        capsule.signature = sig.to_bytes();

        let mut guard = self.state.lock().map_err(|_| GateError::LockPoisoned)?;
        guard.prune_expired_nonces(now);
        if guard.issued_nonces.len() >= MAX_ISSUED_NONCES {
            return Err(GateError::TooManyIssuedNonces {
                max: MAX_ISSUED_NONCES,
            });
        }
        guard
            .issued_nonces
            .insert(nonce, (expires_wall_ms, expires_mono_ms));

        Ok(capsule)
    }

    /// Explicitly decline a pending action and record the decline in the audit log.
    pub fn decline(&self, id: &PendingId) -> Result<(), GateError> {
        let removed = {
            let mut guard = self.state.lock().map_err(|_| GateError::LockPoisoned)?;
            guard.pending.remove(id)
        };
        if removed.is_none() {
            return Err(GateError::PendingNotFound);
        }
        let now = self.clock.now();
        self.audit.record(&AuditRecord::PendingDeclined {
            pending_id: id.as_str().to_owned(),
            wall_ms: now.wall_ms,
        })
    }

    /// Authorise a signed `ActionCapsule` into a single-use `AuthorisedAction`.
    ///
    /// Strict execution order (ANY failure leaves the nonce permanently burned):
    /// 1. Burn nonce from the issued table (unknown nonce is rejected).
    /// 2. Verify Ed25519 signature via `verify_strict`.
    /// 3. Verify wall-clock and monotonic expiry + rollback detection.
    /// 4. Re-check `authorise_matrix`.
    /// 5. Re-run `check_egress`.
    /// 6. Persist durable `AuditRecord::Intent` (`write_all` + `sync_data`).
    /// 7. Mint `AuthorisedAction`.
    pub fn authorise(&self, capsule: ActionCapsule) -> Result<AuthorisedAction, GateError> {
        let now = self.clock.now();

        // 1. Burn nonce unconditionally first.
        let nonce_was_live = {
            let mut guard = self.state.lock().map_err(|_| GateError::LockPoisoned)?;
            guard.issued_nonces.remove(&capsule.nonce).is_some()
        };
        if !nonce_was_live {
            let _ = self.audit.record(&AuditRecord::CapsuleRejected {
                reason: "unknown_or_replayed_nonce".to_owned(),
                wall_ms: now.wall_ms,
            });
            return Err(GateError::UnknownOrReplayedNonce);
        }

        // 2. Verify Ed25519 signature strictly.
        if let Err(err) = self.verifier.verify(&capsule) {
            let _ = self.audit.record(&AuditRecord::CapsuleRejected {
                reason: "invalid_signature".to_owned(),
                wall_ms: now.wall_ms,
            });
            return Err(err);
        }

        // 3. Check clock rollback and wall + monotonic expiry.
        if now.wall_ms < capsule.issued_wall_ms || now.mono_ms < capsule.issued_mono_ms {
            let _ = self.audit.record(&AuditRecord::CapsuleRejected {
                reason: "clock_rollback".to_owned(),
                wall_ms: now.wall_ms,
            });
            return Err(GateError::ClockRollback);
        }
        if now.wall_ms >= capsule.expires_wall_ms || now.mono_ms >= capsule.expires_mono_ms {
            let _ = self.audit.record(&AuditRecord::CapsuleRejected {
                reason: "capsule_expired".to_owned(),
                wall_ms: now.wall_ms,
            });
            return Err(GateError::CapsuleExpired);
        }

        // 4. Re-check authorization matrix.
        match authorise_matrix(&capsule.origin, capsule.action.effect(), capsule.taint) {
            Verdict::Allow | Verdict::NeedsCapsule => {}
            Verdict::Deny(reason) => {
                let _ = self.audit.record(&AuditRecord::CapsuleRejected {
                    reason: format!("matrix_denied:{reason:?}"),
                    wall_ms: now.wall_ms,
                });
                return Err(GateError::MatrixDenied(reason));
            }
        }

        // 5. Re-run egress membrane check.
        if let EgressDecision::Deny(reason) = capsule.action.check_egress() {
            let _ = self.audit.record(&AuditRecord::CapsuleRejected {
                reason: "egress_denied".to_owned(),
                wall_ms: now.wall_ms,
            });
            return Err(GateError::EgressDenied(reason));
        }

        // 6. Persist durable Intent row BEFORE minting capability (fail closed).
        let digest = capsule.digest();
        let digest_hex = encode_hex(&digest);
        let pre_image = capsule.action.pre_image();
        self.audit.record(&AuditRecord::Intent {
            logical_id: capsule.logical_id.clone(),
            capsule_digest_hex: digest_hex,
            pre_image,
            wall_ms: now.wall_ms,
            recipient: capsule.action.recipient(),
        })?;

        // 7. Mint single-use AuthorisedAction.
        Ok(AuthorisedAction {
            action: capsule.action,
            logical_id: capsule.logical_id,
            capsule_digest: digest,
            pre_image,
            intent_wall_ms: now.wall_ms,
            claimed: AtomicBool::new(false),
        })
    }

    /// Record the final settlement outcome for an authorised action and return its receipt.
    ///
    /// Settling as `Outcome::Committed` requires that `action.claim()` was called first.
    pub fn settle(
        &self,
        action: AuthorisedAction,
        outcome: Outcome,
    ) -> Result<MutationReceipt, GateError> {
        if outcome == Outcome::Committed && !action.claimed.load(Ordering::Acquire) {
            return Err(GateError::ActionNotClaimed);
        }
        let now = self.clock.now();
        let capsule_digest_hex = encode_hex(&action.capsule_digest);
        self.audit.record(&AuditRecord::Settlement {
            logical_id: action.logical_id.clone(),
            capsule_digest_hex: capsule_digest_hex.clone(),
            outcome,
            wall_ms: now.wall_ms,
        })?;

        Ok(MutationReceipt {
            capsule_digest_hex,
            logical_id: action.logical_id,
            pre_image: action.pre_image,
            outcome,
            intent_wall_ms: action.intent_wall_ms,
            settled_wall_ms: now.wall_ms,
        })
    }

    /// Refine a send of unknown outcome to `Committed`, given a delivery receipt for
    /// `logical_id` from `delivered_to`.
    ///
    /// The caller must have checked that the receipt itself reports delivery. Returns
    /// `false`, recording nothing, if the outcome is already terminal or the receipt
    /// names a different recipient. There is deliberately no way to refine to
    /// `Failed`: `x0xd` receipts expire, so a missing one proves nothing.
    pub fn confirm_delivered(
        &self,
        logical_id: &str,
        state: &mut IntentState,
        delivered_to: &AgentId,
    ) -> Result<bool, GateError> {
        // Intents logged before recipients were recorded can only match on
        // `logical_id`, which is random and used for a single recipient.
        let recipient_matches = state.recipient.is_none_or(|to| to == *delivered_to);
        if state.outcome != Outcome::Unknown || !recipient_matches {
            return Ok(false);
        }
        self.audit.record(&AuditRecord::Settlement {
            logical_id: logical_id.to_owned(),
            capsule_digest_hex: state.capsule_digest_hex.clone(),
            outcome: Outcome::Committed,
            wall_ms: self.clock.now().wall_ms,
        })?;
        state.settle(Outcome::Committed);
        Ok(true)
    }

    /// Authorise and audit a reversible local write around `write`, which receives
    /// the current wall-clock time in milliseconds.
    ///
    /// Local writes are `Effect::Draft`: peers are denied and no capsule is needed. An `op`
    /// that cannot be undone is refused with [`GateError::CapsuleRequired`]; see
    /// [`Self::delete_approved`] for that.
    /// `write` does not run unless the attempt was audited first. The audit holds
    /// only the operation and `record_id`, never content.
    pub fn local_write<E>(
        &self,
        origin: &Origin,
        taint: Taint,
        op: LocalWriteOp,
        record_id: &str,
        write: impl FnOnce(u64) -> Result<(), E>,
    ) -> Result<Result<(), E>, GateError> {
        self.authorise_local(origin, op.effect(), taint)?;
        let wall_ms = self.record_started(op, record_id)?;
        let result = write(wall_ms);
        self.record_settled(op, record_id, result.is_ok())?;
        Ok(result)
    }

    /// Ask to delete the local record `record_id` for good. `shown` is all that the owner will
    /// see of it, so the caller has to escape it and to mark what is not the owner's own text.
    /// `taint` is that of the request.
    ///
    /// Nothing may be deleted before [`Self::delete_approved`] says so.
    pub fn propose_delete(
        &self,
        origin: &Origin,
        taint: Taint,
        record_id: &str,
        shown: &str,
    ) -> Result<PendingDelete, GateError> {
        match authorise_matrix(origin, LocalWriteOp::Forget.effect(), taint) {
            Verdict::Allow | Verdict::NeedsCapsule => {}
            Verdict::Deny(reason) => return Err(GateError::MatrixDenied(reason)),
        }
        if shown.len() > MAX_SHOWN_BYTES {
            return Err(GateError::ShownTextTooLarge {
                len: shown.len(),
                max: MAX_SHOWN_BYTES,
            });
        }
        let shown_sha256 = compute_shown_sha256(shown);
        let now = self.clock.now();
        Ok(PendingDelete {
            record_id: record_id.to_owned(),
            terms: ApprovalTerms::new(taint, shown_sha256, now, self.pending_ttl_ms),
        })
    }

    /// Run `delete` if the owner has approved `pending` by typing, in time, and by the hash of
    /// exactly what they were shown.
    ///
    /// Deleting is `Effect::IrreversibleCommit`, like a send. It takes no signed capsule,
    /// because `pending` never leaves this process, and moving it here uses it up.
    ///
    /// The attempt is audited before `delete` runs. **On an error `delete` did not run.** Once
    /// it did, this returns `Ok`, even if the result could not be audited; see [`Deletion`].
    pub fn delete_approved<E>(
        &self,
        pending: PendingDelete,
        approver: &Origin,
        shown_sha256: [u8; 32],
        delete: impl FnOnce() -> Result<(), E>,
    ) -> Result<Deletion<E>, GateError> {
        let op = LocalWriteOp::Forget;
        pending
            .terms
            .check(self.clock.now(), op.effect(), approver, shown_sha256)?;

        self.record_started(op, &pending.record_id)?;
        let result = delete();
        let recorded = self.record_settled(op, &pending.record_id, result.is_ok());
        Ok(Deletion { result, recorded })
    }

    /// Audit that `op` is about to be attempted, and return the time recorded for it.
    fn record_started(&self, op: LocalWriteOp, record_id: &str) -> Result<u64, GateError> {
        let wall_ms = self.clock.now().wall_ms;
        self.audit.record(&AuditRecord::LocalWriteStarted {
            op,
            record_id: record_id.to_owned(),
            wall_ms,
        })?;
        Ok(wall_ms)
    }

    fn record_settled(&self, op: LocalWriteOp, record_id: &str, ok: bool) -> Result<(), GateError> {
        self.audit.record(&AuditRecord::LocalWriteSettled {
            op,
            record_id: record_id.to_owned(),
            ok,
            wall_ms: self.clock.now().wall_ms,
        })
    }

    /// Check that `origin` may perform `effect` without a capsule.
    pub fn authorise_local(
        &self,
        origin: &Origin,
        effect: Effect,
        taint: Taint,
    ) -> Result<(), GateError> {
        match authorise_matrix(origin, effect, taint) {
            Verdict::Allow => Ok(()),
            Verdict::NeedsCapsule => Err(GateError::CapsuleRequired),
            Verdict::Deny(reason) => Err(GateError::MatrixDenied(reason)),
        }
    }
}
