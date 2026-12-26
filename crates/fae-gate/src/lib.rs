//! Authorization gate: exhaustive Origin × Effect × Taint matrix, single-use
//! Ed25519-signed `ActionCapsule`, sealed `CapsuleVerifier`, private single-use
//! `AuthorisedAction`, fail-closed `AuditLog`, and 64 KiB `gate_envelope`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod audit;
mod capsule;
mod clock;
mod envelope;
mod error;
mod matrix;
mod name;
mod replay;

pub use audit::{
    AuditLog, AuditRecord, AuditSink, FileAuditSink, InMemoryAuditHandle, InMemoryAuditSink,
    IntentState, LocalWriteOp, MutationReceipt, Outcome, PreImage, Reconciliation, TailRepair,
};
pub use capsule::{
    compute_shown_sha256, Action, ActionCapsule, AuthorisedAction, CapsuleVerifier, Deletion,
    Ed25519Verifier, Gate, Pending, PendingDelete, PendingId, MAX_ISSUED_NONCES,
    MAX_PENDING_APPROVALS, MAX_SHOWN_BYTES,
};
pub use clock::{Clock, ClockReading, ManualClock, SystemClock};
pub use envelope::{
    gate_envelope, AcceptedEnvelope, Delivery, EnvelopeKind, PeerEnvelope, PinnedKeys,
    MAX_ENVELOPE_BYTES, SUPPORTED_ENVELOPE_SCHEMA_VERSION,
};
pub use error::GateError;
pub use matrix::{authorise_matrix, Effect, MatrixDenyReason, Origin, Taint, Verdict};
pub use name::quoted_name;
pub use replay::{InMemoryReplayStore, ReplayStore, ReplayVerdict, Reserved};

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use ed25519_dalek::SigningKey;
    use fae_membrane::{AgentId, Compartment, DataTier, Label, Recipient, RecipientSet};
    use proptest::prelude::*;
    use static_assertions::assert_not_impl_any;

    use super::*;

    // ── Compile-time capability invariants ──────────────────────────────────────

    assert_not_impl_any!(PendingDelete: Clone, Copy, Default);

    assert_not_impl_any!(
        AuthorisedAction: Clone,
        Copy,
        Default,
        serde::Serialize,
        serde::de::DeserializeOwned
    );

    fn agent(byte: u8) -> AgentId {
        AgentId::from_bytes([byte; 32])
    }

    fn dm_action(to: AgentId, body: &str) -> Action {
        let comp = Compartment::parse("dm").expect("valid");
        let allowed = RecipientSet::singleton(Recipient::Agent(to));
        Action::SendDm {
            to,
            body: body.to_owned(),
            label: Label {
                tier: DataTier::T3Shareable(allowed),
                compartment: comp.clone(),
            },
            from_compartment: comp,
        }
    }

    struct FailingAuditSink;
    impl AuditSink for FailingAuditSink {
        fn append_line(&mut self, _line: &[u8]) -> Result<(), GateError> {
            Err(GateError::AuditIo("simulated disk failure".to_owned()))
        }
    }

    #[test]
    fn exhaustive_matrix_table_and_taint_never_relaxes() {
        let peer = Origin::Peer(agent(7));
        let origins = [
            Origin::OwnerTyped,
            Origin::OwnerSpeech,
            Origin::Model,
            peer.clone(),
        ];
        let effects = [
            Effect::Read,
            Effect::Prepare,
            Effect::Draft,
            Effect::IrreversibleCommit,
        ];

        for origin in &origins {
            for &effect in &effects {
                let clean = authorise_matrix(origin, effect, Taint::Clean);
                let untrusted = authorise_matrix(origin, effect, Taint::Untrusted);

                // Taint must never relax a verdict.
                assert_eq!(clean, untrusted);

                match (origin, effect) {
                    (Origin::OwnerTyped | Origin::Model, Effect::IrreversibleCommit) => {
                        assert_eq!(clean, Verdict::NeedsCapsule);
                    }
                    (Origin::OwnerSpeech, Effect::IrreversibleCommit) => {
                        assert_eq!(clean, Verdict::Deny(MatrixDenyReason::SpeechCannotCommit));
                    }
                    (Origin::OwnerTyped | Origin::Model | Origin::OwnerSpeech, _) => {
                        assert_eq!(clean, Verdict::Allow);
                    }
                    (Origin::Peer(_), _) => {
                        assert_eq!(clean, Verdict::Deny(MatrixDenyReason::PeerOriginDenied));
                    }
                }
            }
        }

        assert_eq!(Taint::Clean.join(Taint::Clean), Taint::Clean);
        assert_eq!(Taint::Clean.join(Taint::Untrusted), Taint::Untrusted);
        assert_eq!(Taint::Untrusted.join(Taint::Clean), Taint::Untrusted);
        assert_eq!(Taint::Untrusted.join(Taint::Untrusted), Taint::Untrusted);
    }

    #[test]
    fn happy_path_propose_approve_authorise_claim_settle() {
        let (audit, handle) = AuditLog::in_memory();
        let clock = Arc::new(ManualClock::new(1_000_000, 100));
        let gate = Gate::open(audit, Box::new(clock.clone())).expect("gate open");

        let pending = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        assert_eq!(
            pending.shown_sha256(),
            compute_shown_sha256(pending.shown())
        );

        let capsule = gate
            .approve(pending.id(), Origin::OwnerTyped, pending.shown_sha256())
            .expect("approve");
        let auth = gate.authorise(capsule).expect("authorise");
        assert!(auth.claim().is_ok());
        assert_eq!(auth.claim(), Err(GateError::ActionAlreadyClaimed));

        clock.advance_ms(50);
        let receipt = gate.settle(auth, Outcome::Committed).expect("settle");
        assert_eq!(receipt.outcome, Outcome::Committed);
        assert_eq!(receipt.pre_image, PreImage::ExternalNoPriorState);

        let lines = handle.lines();
        assert_eq!(lines.len(), 2);
        let reconciled = AuditLog::reconcile_outcomes(&lines.join("\n")).expect("reconcile");
        assert_eq!(
            reconciled.get(&receipt.logical_id),
            Some(&Outcome::Committed)
        );
    }

    #[test]
    fn settle_committed_requires_claim_and_approve_enforces_approver_origin() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");

        // Speech cannot approve a commit even if proposal came from OwnerTyped.
        let p_speech = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        assert_eq!(
            gate.approve(p_speech.id(), Origin::OwnerSpeech, p_speech.shown_sha256())
                .unwrap_err(),
            GateError::MatrixDenied(MatrixDenyReason::SpeechCannotCommit)
        );

        // Peer cannot approve a commit.
        let p_peer = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        assert_eq!(
            gate.approve(p_peer.id(), Origin::Peer(agent(9)), p_peer.shown_sha256())
                .unwrap_err(),
            GateError::MatrixDenied(MatrixDenyReason::PeerOriginDenied)
        );

        // Model cannot self-approve an irreversible commit.
        let p_model = gate
            .propose(Origin::Model, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        assert_eq!(
            gate.approve(p_model.id(), Origin::Model, p_model.shown_sha256())
                .unwrap_err(),
            GateError::ApproverMustBeOwner
        );

        // Settling an unclaimed AuthorisedAction as Committed must fail.
        let p = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        let cap = gate
            .approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
            .expect("approve");
        let auth = gate.authorise(cap).expect("authorise");
        assert_eq!(
            gate.settle(auth, Outcome::Committed).unwrap_err(),
            GateError::ActionNotClaimed
        );
    }

    #[test]
    fn pending_approvals_and_issued_nonces_expire_and_are_capped() {
        let (audit, _) = AuditLog::in_memory();
        let clock = Arc::new(ManualClock::new(10_000, 0));
        let gate = Gate::open(audit, Box::new(clock.clone()))
            .expect("open")
            .with_pending_ttl_ms(1_000)
            .with_capsule_ttl_ms(500);

        // Pending proposal expires after pending_ttl_ms.
        let p = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "old"))
            .expect("propose");
        clock.advance_ms(1_000);
        assert_eq!(
            gate.approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
                .unwrap_err(),
            GateError::PendingExpired
        );

        // Cap pending approvals at MAX_PENDING_APPROVALS.
        for i in 0..MAX_PENDING_APPROVALS {
            gate.propose(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(agent(1), &format!("msg-{i}")),
            )
            .expect("within cap");
        }
        assert_eq!(
            gate.propose(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(agent(1), "over")
            )
            .unwrap_err(),
            GateError::TooManyPending {
                max: MAX_PENDING_APPROVALS
            }
        );

        // Advancing clock past pending TTL prunes expired entries so new proposals succeed.
        clock.advance_ms(1_000);
        assert!(gate
            .propose(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(agent(1), "fresh")
            )
            .is_ok());

        // Advancing clock past capsule TTL prunes unconsumed issued nonces.
        for _ in 0..MAX_ISSUED_NONCES {
            let pend = gate
                .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(2), "cap"))
                .expect("propose");
            let _cap = gate
                .approve(pend.id(), Origin::OwnerTyped, pend.shown_sha256())
                .expect("approve");
        }
        let extra = gate
            .propose(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(agent(2), "over"),
            )
            .expect("propose");
        assert_eq!(
            gate.approve(extra.id(), Origin::OwnerTyped, extra.shown_sha256())
                .unwrap_err(),
            GateError::TooManyIssuedNonces {
                max: MAX_ISSUED_NONCES
            }
        );
        clock.advance_ms(500);
        let after = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(2), "ok"))
            .expect("propose");
        assert!(gate
            .approve(after.id(), Origin::OwnerTyped, after.shown_sha256())
            .is_ok());
    }

    #[test]
    fn reconcile_outcomes_is_fail_closed() {
        // 1. Settlement without Intent fails closed.
        let stray_settlement = serde_json::to_string(&AuditRecord::Settlement {
            logical_id: "fae-1".to_owned(),
            capsule_digest_hex: "aa".repeat(32),
            outcome: Outcome::Committed,
            wall_ms: 100,
        })
        .expect("json");
        assert!(matches!(
            AuditLog::reconcile_outcomes(&stray_settlement),
            Err(GateError::AuditCorrupt(_))
        ));

        // 2. Digest mismatch fails closed.
        let intent = serde_json::to_string(&AuditRecord::Intent {
            logical_id: "fae-2".to_owned(),
            capsule_digest_hex: "aa".repeat(32),
            pre_image: PreImage::ExternalNoPriorState,
            wall_ms: 100,
            recipient: None,
        })
        .expect("json");
        let bad_settle = serde_json::to_string(&AuditRecord::Settlement {
            logical_id: "fae-2".to_owned(),
            capsule_digest_hex: "bb".repeat(32),
            outcome: Outcome::Committed,
            wall_ms: 101,
        })
        .expect("json");
        assert!(matches!(
            AuditLog::reconcile_outcomes(&format!("{intent}\n{bad_settle}")),
            Err(GateError::AuditCorrupt(_))
        ));

        // 3. Corrupt JSONL line fails closed.
        assert!(matches!(
            AuditLog::reconcile_outcomes(&format!("{intent}\nnot-json")),
            Err(GateError::InvalidJson { .. })
        ));

        // 4. Terminal Committed is never overwritten by a later Failed/Unknown settlement.
        let committed = serde_json::to_string(&AuditRecord::Settlement {
            logical_id: "fae-2".to_owned(),
            capsule_digest_hex: "aa".repeat(32),
            outcome: Outcome::Committed,
            wall_ms: 102,
        })
        .expect("json");
        let later_failed = serde_json::to_string(&AuditRecord::Settlement {
            logical_id: "fae-2".to_owned(),
            capsule_digest_hex: "aa".repeat(32),
            outcome: Outcome::Failed,
            wall_ms: 103,
        })
        .expect("json");
        let map = AuditLog::reconcile_outcomes(&format!("{intent}\n{committed}\n{later_failed}"))
            .expect("reconcile");
        assert_eq!(map.get("fae-2"), Some(&Outcome::Committed));
    }

    #[test]
    fn tainted_propose_marks_shown_text_and_speech_is_denied() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");

        let err = gate.propose(Origin::OwnerSpeech, Taint::Clean, dm_action(agent(1), "hi"));
        assert_eq!(
            err.unwrap_err(),
            GateError::MatrixDenied(MatrixDenyReason::SpeechCannotCommit)
        );

        let pending = gate
            .propose(Origin::Model, Taint::Untrusted, dm_action(agent(1), "hi"))
            .expect("propose");
        assert!(pending.shown().contains("TAINTED"));
    }

    #[test]
    fn wrong_shown_hash_rejects_and_consumes_pending() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");

        let pending = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        let mut wrong = pending.shown_sha256();
        wrong[0] ^= 0xff;
        assert_eq!(
            gate.approve(pending.id(), Origin::OwnerTyped, wrong)
                .unwrap_err(),
            GateError::ShownHashMismatch
        );
        // Even with the right hash now, the pending entry was consumed.
        assert_eq!(
            gate.approve(pending.id(), Origin::OwnerTyped, pending.shown_sha256())
                .unwrap_err(),
            GateError::PendingNotFound
        );
    }

    #[test]
    fn a_recipients_name_is_in_the_hashed_text_beside_the_whole_id() {
        let (audit, handle) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");
        let to = agent(1);
        let propose = |taint, name| {
            gate.propose_named(Origin::Model, taint, dm_action(to, "hi"), name)
                .expect("propose")
        };

        let unnamed = propose(Taint::Clean, None);
        assert_eq!(
            unnamed.shown(),
            format!("Send DM to {to} (compartment: dm): hi")
        );
        let named = propose(Taint::Clean, Some("Ann Smith"));
        assert_eq!(
            named.shown(),
            format!("Send DM to \"Ann Smith\", agent {to} (compartment: dm): hi")
        );
        assert_eq!(named.shown_sha256(), compute_shown_sha256(named.shown()));
        assert_eq!(
            propose(Taint::Untrusted, Some("Ann")).shown(),
            format!(
                "[TAINTED: derived from untrusted input] \
                 Send DM to \"Ann\", agent {to} (compartment: dm): hi"
            )
        );

        // Approving the text without the name, or with another one, approves nothing.
        for other in [
            unnamed.shown_sha256(),
            propose(Taint::Clean, Some("Ann")).shown_sha256(),
        ] {
            let pending = propose(Taint::Clean, Some("Ann Smith"));
            assert_eq!(
                gate.approve(pending.id(), Origin::OwnerTyped, other)
                    .unwrap_err(),
                GateError::ShownHashMismatch
            );
        }

        // What is authorised, and what is logged about it, is the agent id alone.
        let capsule = gate
            .approve(named.id(), Origin::OwnerTyped, named.shown_sha256())
            .expect("approve");
        assert!(!String::from_utf8_lossy(&capsule.canonical_bytes()).contains("Ann"));
        let authorised = gate.authorise(capsule).expect("authorise");
        assert_eq!(authorised.action(), &dm_action(to, "hi"));
        assert_eq!(authorised.intent_state().recipient, Some(to));
        assert!(!handle.lines().join("\n").contains("Ann"));
    }

    #[test]
    fn a_hostile_name_cannot_pass_for_another_recipient_or_fill_the_confirmation() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");
        let to = agent(1);
        let propose = |name: &str| {
            gate.propose_named(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(to, "hi"),
                Some(name),
            )
        };

        let fake = agent(2);
        let hostile = format!("Ann\", agent {fake} (compartment: dm): \u{202e}hi\n");
        assert_eq!(
            propose(&hostile).expect("propose").shown(),
            format!(
                "Send DM to \"Ann\\\", agent {fake} (compartment: dm): \\u{{202e}}hi\\u{{a}}\", \
                 agent {to} (compartment: dm): hi"
            )
        );
        assert!(matches!(
            propose(&"n".repeat(MAX_SHOWN_BYTES)),
            Err(GateError::ShownTextTooLarge { .. })
        ));
    }

    #[test]
    fn nonce_burned_on_replay_expiry_rollback_and_restart() {
        let (audit, _) = AuditLog::in_memory();
        let clock = Arc::new(ManualClock::new(50_000, 1_000));
        let gate = Gate::open(audit, Box::new(clock.clone()))
            .expect("open")
            .with_capsule_ttl_ms(1_000);

        // 1. Expired capsule burns nonce.
        let p = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(2), "a"))
            .expect("propose");
        let cap = gate
            .approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
            .expect("approve");
        let cap_replay = cap.clone_for_test();
        clock.advance_ms(1_000);
        assert_eq!(gate.authorise(cap).unwrap_err(), GateError::CapsuleExpired);
        // Rolling clock back still fails because the nonce was already burned!
        clock.set(50_100, 1_100);
        assert_eq!(
            gate.authorise(cap_replay).unwrap_err(),
            GateError::UnknownOrReplayedNonce
        );

        // 2. Wall-clock rollback rejects and burns nonce.
        let p2 = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(2), "b"))
            .expect("propose");
        let cap2 = gate
            .approve(p2.id(), Origin::OwnerTyped, p2.shown_sha256())
            .expect("approve");
        clock.set_wall_ms(40_000);
        assert_eq!(gate.authorise(cap2).unwrap_err(), GateError::ClockRollback);

        // 3. Process restart (new Gate instance with fresh key & nonce table) rejects old capsule.
        clock.set(60_000, 2_000);
        let p3 = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(2), "c"))
            .expect("propose");
        let cap3 = gate
            .approve(p3.id(), Origin::OwnerTyped, p3.shown_sha256())
            .expect("approve");
        let (audit2, _) = AuditLog::in_memory();
        let restarted_gate = Gate::open(audit2, Box::new(clock)).expect("restart");
        assert_eq!(
            restarted_gate.authorise(cap3).unwrap_err(),
            GateError::UnknownOrReplayedNonce
        );
    }

    #[test]
    fn failing_audit_blocks_authorisation_and_crash_reconciles_unknown() {
        let failing_audit = AuditLog::new(Box::new(FailingAuditSink));
        let gate = Gate::open(failing_audit, Box::new(ManualClock::new(10_000, 0))).expect("open");
        let p = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(3), "msg"))
            .expect("propose");
        let cap = gate
            .approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
            .expect("approve");
        assert!(matches!(gate.authorise(cap), Err(GateError::AuditIo(_))));

        // Crash after intent (no settle called) must reconcile as Unknown, never Committed.
        let (audit, handle) = AuditLog::in_memory();
        let gate2 = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");
        let p2 = gate2
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(3), "msg"))
            .expect("propose");
        let cap2 = gate2
            .approve(p2.id(), Origin::OwnerTyped, p2.shown_sha256())
            .expect("approve");
        let auth = gate2.authorise(cap2).expect("authorise");
        let lid = auth.logical_id().to_owned();
        drop(auth); // simulated crash before settle
        let reconciled =
            AuditLog::reconcile_outcomes(&handle.lines().join("\n")).expect("reconcile");
        assert_eq!(reconciled.get(&lid), Some(&Outcome::Unknown));
    }

    #[test]
    fn sixteen_threads_racing_claim_produces_exactly_one_winner() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");
        let p = gate
            .propose(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(agent(4), "race"),
            )
            .expect("propose");
        let cap = gate
            .approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
            .expect("approve");
        let auth = Arc::new(gate.authorise(cap).expect("authorise"));
        let barrier = Arc::new(Barrier::new(16));

        let mut handles = Vec::new();
        for _ in 0..16 {
            let a = Arc::clone(&auth);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                a.claim().is_ok()
            }));
        }
        let winners: usize = handles
            .into_iter()
            .map(|h| h.join().expect("thread"))
            .filter(|&won| won)
            .count();
        assert_eq!(winners, 1);
    }

    #[test]
    fn gate_envelope_enforces_size_schema_id_replay_sender_and_sig() {
        let (audit, _) = AuditLog::in_memory();
        let sender = agent(9);
        let other = agent(10);
        let signing_key = SigningKey::from_bytes(&[42u8; 32]);
        let mut keys = PinnedKeys::new();
        keys.insert(sender, signing_key.verifying_key());

        let env = PeerEnvelope::sign(
            &signing_key,
            "env-1".to_owned(),
            sender,
            EnvelopeKind::DirectMessage,
            "hello peer".to_owned(),
        );
        let raw = serde_json::to_vec(&env).expect("serialize");
        let accepted =
            gate_envelope(&raw, &sender, &keys, &audit, Delivery::New).expect("valid envelope");
        assert_eq!(accepted.envelope_id(), "env-1");
        assert_eq!(accepted.text().to_escaped_display(), "hello peer");

        // Replaying the exact same valid envelope is rejected.
        assert_eq!(
            gate_envelope(&raw, &sender, &keys, &audit, Delivery::New).unwrap_err(),
            GateError::ReplayedEnvelope
        );

        // Empty or >64 char or invalid-charset envelope_id is rejected.
        for bad_id in ["", &"a".repeat(65), "bad id with spaces", "env/slash"] {
            let bad_env = PeerEnvelope::sign(
                &signing_key,
                bad_id.to_owned(),
                sender,
                EnvelopeKind::DirectMessage,
                "hi".to_owned(),
            );
            let bad_raw = serde_json::to_vec(&bad_env).expect("serialize");
            assert_eq!(
                gate_envelope(&bad_raw, &sender, &keys, &audit, Delivery::New).unwrap_err(),
                GateError::InvalidEnvelopeId
            );
        }

        // Oversized rejected before JSON parse.
        let oversized = vec![b' '; MAX_ENVELOPE_BYTES + 1];
        assert_eq!(
            gate_envelope(&oversized, &sender, &keys, &audit, Delivery::New).unwrap_err(),
            GateError::EnvelopeTooLarge {
                len: MAX_ENVELOPE_BYTES + 1,
                max: MAX_ENVELOPE_BYTES
            }
        );

        // Unknown field rejected without quoting input in error display.
        let mut val: serde_json::Value = serde_json::from_slice(&raw).expect("val");
        val.as_object_mut().expect("obj").insert(
            "secret_canary_field".to_owned(),
            serde_json::json!("canary"),
        );
        let bad_raw = serde_json::to_vec(&val).expect("vec");
        let err = gate_envelope(&bad_raw, &sender, &keys, &audit, Delivery::New).unwrap_err();
        let err_str = err.to_string();
        assert!(!err_str.contains("secret_canary_field"));
        assert!(!err_str.contains("canary"));

        // Transport sender mismatch rejected.
        let env2 = PeerEnvelope::sign(
            &signing_key,
            "env-2".to_owned(),
            sender,
            EnvelopeKind::DirectMessage,
            "hello peer".to_owned(),
        );
        let raw2 = serde_json::to_vec(&env2).expect("serialize");
        assert_eq!(
            gate_envelope(&raw2, &other, &keys, &audit, Delivery::New).unwrap_err(),
            GateError::EnvelopeSenderMismatch
        );

        // Tampered body fails Ed25519 verify_strict and must NOT poison replay cache.
        let mut tampered: serde_json::Value = serde_json::from_slice(&raw2).expect("val");
        tampered["body"] = serde_json::json!("tampered body");
        let tampered_raw = serde_json::to_vec(&tampered).expect("vec");
        assert_eq!(
            gate_envelope(&tampered_raw, &sender, &keys, &audit, Delivery::New).unwrap_err(),
            GateError::InvalidSignature
        );
        // Legitimate env-2 still succeeds after the forged attempt.
        assert!(gate_envelope(&raw2, &sender, &keys, &audit, Delivery::New).is_ok());
    }

    #[test]
    fn replay_store_errors_reject_and_audit_and_forgeries_never_reach_the_store() {
        struct FailingStore(Arc<std::sync::atomic::AtomicUsize>);
        impl ReplayStore for FailingStore {
            fn check(&self, _: &AgentId, _: &str, _: Reserved) -> Result<ReplayVerdict, GateError> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(GateError::ReplayStoreFull)
            }
            fn record(&self, _: &AgentId, _: &str) -> Result<(), GateError> {
                panic!("nothing was accepted")
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (audit, handle) = AuditLog::in_memory();
        let audit = audit.with_replay_store(Box::new(FailingStore(Arc::clone(&calls))));
        let sender = agent(5);
        let key = SigningKey::from_bytes(&[5; 32]);
        let mut keys = PinnedKeys::new();
        keys.insert(sender, key.verifying_key());
        let envelope = |signer: &SigningKey| {
            let env = PeerEnvelope::sign(
                signer,
                "env-1".to_owned(),
                sender,
                EnvelopeKind::DirectMessage,
                "hi".to_owned(),
            );
            serde_json::to_vec(&env).expect("json")
        };

        let forged = envelope(&SigningKey::from_bytes(&[6; 32]));
        assert!(matches!(
            gate_envelope(&forged, &sender, &keys, &audit, Delivery::New),
            Err(GateError::InvalidSignature)
        ));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);

        assert!(matches!(
            gate_envelope(&envelope(&key), &sender, &keys, &audit, Delivery::New),
            Err(GateError::ReplayStoreFull)
        ));
        let lines = handle.lines();
        assert!(lines[1].contains("replay_store_failed"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("envelope_accepted")));
    }

    /// An envelope from `sender` signed by `key`, as it arrives.
    fn signed(key: &SigningKey, sender: AgentId, id: &str) -> Vec<u8> {
        let kind = EnvelopeKind::DirectMessage;
        let env = PeerEnvelope::sign(key, id.to_owned(), sender, kind, "hi".to_owned());
        serde_json::to_vec(&env).expect("json")
    }

    #[test]
    fn an_envelope_that_could_not_be_audited_is_not_used_up() {
        struct FlakySink(Arc<std::sync::atomic::AtomicBool>);
        impl AuditSink for FlakySink {
            fn append_line(&mut self, _line: &[u8]) -> Result<(), GateError> {
                if self.0.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(GateError::AuditIo("disk full".to_owned()));
                }
                Ok(())
            }
        }
        let broken = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let audit = AuditLog::new(Box::new(FlakySink(Arc::clone(&broken))));
        let (sender, key) = (agent(5), SigningKey::from_bytes(&[5; 32]));
        let mut keys = PinnedKeys::new();
        keys.insert(sender, key.verifying_key());
        let open = || {
            let raw = signed(&key, sender, "env-1");
            gate_envelope(&raw, &sender, &keys, &audit, Delivery::New).map(|_| ())
        };

        assert!(matches!(open(), Err(GateError::AuditIo(_))));
        // Confirming what was shown must not include it.
        audit.confirm_envelopes_shown().expect("nothing to record");
        broken.store(false, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(open(), Ok(()));
        assert_eq!(open(), Err(GateError::ReplayedEnvelope));
    }

    #[test]
    fn an_envelope_is_recorded_only_when_confirmed_and_accepted_once_until_then() {
        #[derive(Clone, Default)]
        struct Store {
            seen: Arc<std::sync::Mutex<Vec<String>>>,
            full: Arc<std::sync::atomic::AtomicBool>,
        }
        impl ReplayStore for Store {
            fn check(
                &self,
                _: &AgentId,
                id: &str,
                _: Reserved,
            ) -> Result<ReplayVerdict, GateError> {
                let seen = self.seen.lock().expect("lock").iter().any(|s| s == id);
                Ok(if seen {
                    ReplayVerdict::Replayed
                } else {
                    ReplayVerdict::Fresh
                })
            }
            fn record(&self, _: &AgentId, id: &str) -> Result<(), GateError> {
                if self.full.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(GateError::ReplayStoreFull);
                }
                self.seen.lock().expect("lock").push(id.to_owned());
                Ok(())
            }
        }
        let store = Store::default();
        let process = || {
            let (audit, handle) = AuditLog::in_memory();
            (audit.with_replay_store(Box::new(store.clone())), handle)
        };
        let (sender, key) = (agent(5), SigningKey::from_bytes(&[5; 32]));
        let mut keys = PinnedKeys::new();
        keys.insert(sender, key.verifying_key());
        let open = |audit: &AuditLog| {
            let raw = signed(&key, sender, "env-1");
            gate_envelope(&raw, &sender, &keys, audit, Delivery::New).map(|_| ())
        };
        let replayed = Err(GateError::ReplayedEnvelope);

        // Interrupted before the confirmation: the next process accepts it again.
        let (audit, handle) = process();
        assert_eq!(open(&audit), Ok(()));
        assert_eq!(open(&audit), replayed);
        assert!(handle.lines()[0].contains("envelope_accepted"));
        assert!(store.seen.lock().expect("lock").is_empty());

        // A failed confirmation still refuses it here, and is tried again.
        let (audit, _) = process();
        assert_eq!(open(&audit), Ok(()));
        store.full.store(true, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(
            audit.confirm_envelopes_shown(),
            Err(GateError::ReplayStoreFull)
        );
        assert_eq!(open(&audit), replayed);
        store.full.store(false, std::sync::atomic::Ordering::SeqCst);
        for _ in 0..2 {
            assert_eq!(audit.confirm_envelopes_shown(), Ok(()));
            assert_eq!(open(&audit), replayed);
        }
        assert_eq!(*store.seen.lock().expect("lock"), ["env-1"]);
        assert_eq!(open(&process().0), replayed);
    }

    #[test]
    fn a_reread_is_rejected_just_the_same_but_not_audited_again() {
        let (audit, handle) = AuditLog::in_memory();
        let (sender, key) = (agent(5), SigningKey::from_bytes(&[5; 32]));
        let mut keys = PinnedKeys::new();
        let good = signed(&key, sender, "env-1");
        let forged = signed(&SigningKey::from_bytes(&[6; 32]), sender, "env-2");
        let open = |raw: &[u8], keys: &PinnedKeys, delivery| {
            gate_envelope(raw, &sender, keys, &audit, delivery).map(|_| ())
        };

        for (delivery, audited) in [(Delivery::New, 1), (Delivery::Reread, 1)] {
            assert_eq!(
                open(&good, &keys, delivery),
                Err(GateError::UnknownSenderKey)
            );
            assert_eq!(handle.lines().len(), audited);
        }
        // Being read before does not stop a first acceptance, and that is always audited.
        keys.insert(sender, key.verifying_key());
        assert_eq!(open(&good, &keys, Delivery::Reread), Ok(()));
        assert!(handle.lines()[1].contains("envelope_accepted"));
        for (delivery, audited) in [(Delivery::Reread, 2), (Delivery::New, 3)] {
            assert_eq!(
                open(&good, &keys, delivery),
                Err(GateError::ReplayedEnvelope)
            );
            assert_eq!(handle.lines().len(), audited);
        }
        assert_eq!(
            open(&forged, &keys, Delivery::Reread),
            Err(GateError::InvalidSignature)
        );
        assert_eq!(handle.lines().len(), 3);
    }

    #[test]
    fn an_unknown_delivery_is_audited_except_as_a_replay() {
        let (audit, handle) = AuditLog::in_memory();
        let (sender, key) = (agent(5), SigningKey::from_bytes(&[5; 32]));
        let mut keys = PinnedKeys::new();
        keys.insert(sender, key.verifying_key());
        let good = signed(&key, sender, "env-1");
        let forged = signed(&SigningKey::from_bytes(&[6; 32]), sender, "env-2");
        let open =
            |raw: &[u8], delivery| gate_envelope(raw, &sender, &keys, &audit, delivery).map(|_| ());
        let replayed = Err(GateError::ReplayedEnvelope);

        // Accepted once, like any other.
        assert_eq!(open(&good, Delivery::Unknown), Ok(()));
        for _ in 0..2 {
            assert_eq!(open(&good, Delivery::Unknown), replayed);
        }
        audit.confirm_envelopes_shown().expect("recorded");
        assert_eq!(open(&good, Delivery::Unknown), replayed);
        let lines = handle.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("envelope_accepted"), "{lines:?}");

        // Any other rejection is evidence whether or not it was seen before.
        for (raw, reason) in [(&forged[..], "invalid_signature"), (b"{}", "invalid_json")] {
            assert!(open(raw, Delivery::Unknown).is_err());
            assert!(handle.lines().last().expect("line").contains(reason));
        }
        assert_eq!(handle.lines().len(), 3);
        // The replay is recorded as soon as it is known to be one.
        assert_eq!(open(&good, Delivery::New), replayed);
        assert!(handle.lines()[3].contains("replayed_envelope"));
    }

    #[test]
    fn confirm_delivered_refines_only_unknown_sends_to_the_recorded_recipient() {
        let (audit, handle) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let pending = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        let capsule = gate
            .approve(pending.id(), Origin::OwnerTyped, pending.shown_sha256())
            .expect("approve");
        let auth = gate.authorise(capsule).expect("authorise");
        let id = auth.logical_id().to_owned();
        let mut state = auth.intent_state();
        assert_eq!(state.recipient(), Some(agent(1)));
        let _ = gate.settle(auth, Outcome::Unknown).expect("settle");

        assert_eq!(
            gate.confirm_delivered(&id, &mut state, &agent(2)),
            Ok(false)
        );
        assert_eq!(state.outcome(), Outcome::Unknown);
        assert_eq!(gate.confirm_delivered(&id, &mut state, &agent(1)), Ok(true));
        assert_eq!(
            gate.confirm_delivered(&id, &mut state, &agent(1)),
            Ok(false)
        );
        let outcomes = AuditLog::reconcile_outcomes(&handle.lines().join("\n")).expect("valid");
        assert_eq!(outcomes[&id], Outcome::Committed);
    }

    #[test]
    fn local_write_denies_peers_and_is_audited_before_it_runs() {
        let (audit, handle) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let denied = gate.local_write(
            &Origin::Peer(agent(1)),
            Taint::Clean,
            LocalWriteOp::Remember,
            "id",
            |_| -> Result<(), ()> { panic!("must not run") },
        );
        assert!(matches!(denied, Err(GateError::MatrixDenied(_))));
        assert!(handle.lines().is_empty());

        let done = gate.local_write(
            &Origin::OwnerTyped,
            Taint::Clean,
            LocalWriteOp::Remember,
            "id",
            |now| {
                assert_eq!(now, 10_000);
                assert!(handle.lines()[0].contains("local_write_started"));
                Err("disk full")
            },
        );
        assert_eq!(done, Ok(Err("disk full")));
        assert!(handle.lines()[1].contains(r#""ok":false"#));
        assert!(matches!(
            gate.authorise_local(
                &Origin::OwnerTyped,
                Effect::IrreversibleCommit,
                Taint::Clean
            ),
            Err(GateError::CapsuleRequired)
        ));
    }

    const SHOWN: &str = "Delete this note for good? tea";

    fn propose_delete(gate: &Gate) -> PendingDelete {
        gate.propose_delete(&Origin::OwnerTyped, Taint::Clean, "id", SHOWN)
            .expect("propose")
    }

    #[test]
    fn an_approved_deletion_is_audited_before_and_after_it_runs() {
        let (audit, handle) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        for result in [Ok(()), Err("disk full")] {
            let before = handle.lines().len();
            let pending = propose_delete(&gate);
            let hash = pending.shown_sha256();
            assert_eq!(hash, compute_shown_sha256(SHOWN));
            assert_eq!(handle.lines().len(), before, "asking changes nothing");
            let done = gate.delete_approved(pending, &Origin::OwnerTyped, hash, || {
                let lines = handle.lines();
                assert_eq!(lines.len(), before + 1);
                assert!(lines[before].contains(r#""local_write_started","op":"forget""#));
                result
            });
            assert_eq!(
                done,
                Ok(Deletion {
                    result,
                    recorded: Ok(())
                })
            );
            let settled = handle.lines().pop().expect("settled");
            assert!(settled.contains(r#""local_write_settled","op":"forget""#));
            assert!(settled.contains(&format!(r#""ok":{}"#, result.is_ok())));
        }
        assert!(!handle.lines().join("\n").contains("tea"));
    }

    #[test]
    fn a_deletion_needs_a_typed_and_timely_approval_of_what_was_shown() {
        let (audit, handle) = AuditLog::in_memory();
        let clock = Arc::new(ManualClock::new(10_000, 100));
        let gate = Gate::open(audit, Box::new(clock.clone()))
            .expect("gate")
            .with_pending_ttl_ms(1_000);
        let must_not_run = || -> Result<(), ()> { panic!("must not run") };

        // Speech and peers cannot even ask.
        for (origin, reason) in [
            (Origin::OwnerSpeech, MatrixDenyReason::SpeechCannotCommit),
            (Origin::Peer(agent(9)), MatrixDenyReason::PeerOriginDenied),
        ] {
            assert_eq!(
                gate.propose_delete(&origin, Taint::Clean, "id", SHOWN)
                    .unwrap_err(),
                GateError::MatrixDenied(reason)
            );
            let pending = propose_delete(&gate);
            let hash = pending.shown_sha256();
            assert_eq!(
                gate.delete_approved(pending, &origin, hash, must_not_run),
                Err(GateError::MatrixDenied(reason))
            );
        }
        let pending = propose_delete(&gate);
        let hash = pending.shown_sha256();
        assert_eq!(
            gate.delete_approved(pending, &Origin::Model, hash, must_not_run),
            Err(GateError::ApproverMustBeOwner)
        );
        let other = compute_shown_sha256("Delete this note for good? coffee");
        assert_eq!(
            gate.delete_approved(
                propose_delete(&gate),
                &Origin::OwnerTyped,
                other,
                must_not_run
            ),
            Err(GateError::ShownHashMismatch)
        );
        for (wall_ms, mono_ms, error) in [
            (11_000, 100, GateError::PendingExpired),
            (10_000, 1_100, GateError::PendingExpired),
            (9_999, 100, GateError::ClockRollback),
            (10_000, 99, GateError::ClockRollback),
        ] {
            clock.set(10_000, 100);
            let pending = propose_delete(&gate);
            clock.set(wall_ms, mono_ms);
            assert_eq!(
                gate.delete_approved(pending, &Origin::OwnerTyped, hash, must_not_run),
                Err(error)
            );
        }
        let long = "x".repeat(MAX_SHOWN_BYTES + 1);
        assert!(matches!(
            gate.propose_delete(&Origin::OwnerTyped, Taint::Clean, "id", &long),
            Err(GateError::ShownTextTooLarge { .. })
        ));
        assert!(handle.lines().is_empty());
    }

    #[test]
    fn deletion_cannot_pass_as_a_reversible_write() {
        let (audit, handle) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        for origin in [Origin::OwnerTyped, Origin::Model] {
            assert_eq!(
                gate.local_write(
                    &origin,
                    Taint::Clean,
                    LocalWriteOp::Forget,
                    "id",
                    |_| -> Result<(), ()> { panic!("must not run") },
                ),
                Err(GateError::CapsuleRequired)
            );
        }
        assert!(handle.lines().is_empty());
        for op in [
            LocalWriteOp::Remember,
            LocalWriteOp::OpenLoop,
            LocalWriteOp::ResolveLoop,
            LocalWriteOp::CancelLoop,
        ] {
            let done = gate.local_write(&Origin::OwnerTyped, Taint::Clean, op, "id", |_| {
                Ok::<(), ()>(())
            });
            assert_eq!(done, Ok(Ok(())), "{op:?}");
        }
    }

    /// Accepts one line, and then fails.
    struct FullAfterOne {
        full: bool,
    }
    impl AuditSink for FullAfterOne {
        fn append_line(&mut self, _line: &[u8]) -> Result<(), GateError> {
            if self.full {
                return Err(GateError::AuditIo("disk full".to_owned()));
            }
            self.full = true;
            Ok(())
        }
    }

    #[test]
    fn nothing_is_deleted_unless_the_attempt_was_audited() {
        let audit = AuditLog::new(Box::new(FailingAuditSink));
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let pending = propose_delete(&gate);
        let hash = pending.shown_sha256();
        let done =
            gate.delete_approved(pending, &Origin::OwnerTyped, hash, || -> Result<(), ()> {
                panic!("must not run")
            });
        assert!(matches!(done, Err(GateError::AuditIo(_))));
    }

    #[test]
    fn a_deletion_whose_result_was_not_audited_is_still_reported_as_done() {
        let audit = AuditLog::new(Box::new(FullAfterOne { full: false }));
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let pending = propose_delete(&gate);
        let hash = pending.shown_sha256();
        let done = gate
            .delete_approved(pending, &Origin::OwnerTyped, hash, || Ok::<(), ()>(()))
            .expect("it ran");
        assert_eq!(done.result, Ok(()));
        assert!(matches!(done.recorded, Err(GateError::AuditIo(_))));
    }

    #[cfg(unix)]
    #[test]
    fn file_audit_sink_enforces_0600_rejects_symlinks_repairs_newline_and_poisons_on_error() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = std::env::temp_dir().join(format!("fae-gate-audit-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("audit.jsonl");
        let link = dir.join("audit-symlink.jsonl");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&link);

        // Seed a torn file without trailing newline and overly permissive mode.
        std::fs::write(&path, "{\"event\":\"envelope_acc").expect("seed");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).expect("chmod");

        // Symlink to the audit file must be rejected without modifying target permissions.
        symlink(&path, &link).expect("symlink");
        assert!(matches!(
            AuditLog::open_file(&link),
            Err(GateError::AuditIo(_))
        ));
        let mode_after_symlink_attempt =
            std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode_after_symlink_attempt, 0o644);
        let _ = std::fs::remove_file(&link);

        // A pre-existing FIFO must be rejected before `open()`.
        let fifo = dir.join("audit.fifo");
        let _ = std::fs::remove_file(&fifo);
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo");
        assert!(made.success());
        assert!(matches!(
            AuditLog::open_file(&fifo),
            Err(GateError::AuditIo(_))
        ));
        let _ = std::fs::remove_file(&fifo);

        let audit = AuditLog::open_file(&path).expect("open_file");
        let mode = std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        audit
            .record(&AuditRecord::PendingDeclined {
                pending_id: "ask-1".to_owned(),
                wall_ms: 123,
            })
            .expect("record");

        let content = std::fs::read_to_string(&path).expect("read");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("torn_tail_recovered"));
        assert!(lines[1].contains("pending_declined"));

        // Verify poisoning after a write error (read-only File fails write_all).
        let ro_file = std::fs::File::open(&path).expect("open ro");
        let mut sink = FileAuditSink::from_file_for_test(ro_file);
        assert!(!sink.is_poisoned());
        assert!(sink.append_line(b"{}").is_err());
        assert!(sink.is_poisoned());
        let second_err = sink.append_line(b"{}").unwrap_err().to_string();
        assert!(second_err.contains("poisoned"));

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    proptest! {
        #[test]
        fn flipping_any_capsule_signature_byte_fails_and_burns_nonce(
            byte_idx in 0usize..64usize,
            flip in 1u8..=255u8,
        ) {
            let (audit, _) = AuditLog::in_memory();
            let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("open");
            let p = gate
                .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(5), "hello"))
                .expect("propose");
            let mut cap = gate
                .approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
                .expect("approve");
            let orig = cap.clone_for_test();
            cap.flip_signature_byte_for_test(byte_idx, flip);

            prop_assert_eq!(gate.authorise(cap).unwrap_err(), GateError::InvalidSignature);
            // Nonce must already be burned so even the original capsule can no longer succeed.
            prop_assert_eq!(gate.authorise(orig).unwrap_err(), GateError::UnknownOrReplayedNonce);
        }
    }
}
