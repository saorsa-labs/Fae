//! Data-tier egress membrane, compile-time taint barrier, ReDoS-safe secret
//! scanner/redactor, and bounded RAM observer ledger.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod egress;
mod ledger;
mod scanner;
mod taint;
mod types;

pub use egress::{check_egress, DenyReason, EgressDecision};
pub use ledger::{ObserverEvent, ObserverLedger};
pub use scanner::{
    looks_latin, redact_for_storage, scan, should_block_remote_egress, Redacted, ScanResult,
    Severity,
};
pub use taint::{
    escape_for_display, is_invisible_format_char, narrow_fullwidth, OwnerInputCap, OwnerText,
    TrustedPrompt, TrustedPromptBuilder, UntrustedText,
};
pub use types::{AgentId, Compartment, DataTier, Label, MembraneError, Recipient, RecipientSet};

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use static_assertions::assert_not_impl_any;
    use std::fmt::Display;
    use std::ops::Deref;

    // ── Compile-time type invariants ────────────────────────────────────────────

    assert_not_impl_any!(DataTier: Ord, PartialOrd);
    assert_not_impl_any!(OwnerInputCap: Clone, Copy, Default);
    assert_not_impl_any!(
        UntrustedText: Deref<Target = str>,
        Display,
        AsRef<str>,
        Into<String>,
        serde::Serialize
    );

    fn sample_agent(byte: u8) -> AgentId {
        AgentId::from_bytes([byte; 32])
    }

    fn comp(s: &str) -> Compartment {
        Compartment::parse(s).expect("valid compartment")
    }

    #[test]
    fn agent_id_parsing_strict_64_hex() {
        let hex_upper = "AA".repeat(32);
        let id = AgentId::parse(&hex_upper).expect("64 hex chars valid");
        assert_eq!(id.to_hex(), "aa".repeat(32));
        assert_eq!(id.as_bytes(), &[0xaa; 32]);

        assert!(AgentId::parse("").is_err());
        assert!(AgentId::parse(&"a".repeat(63)).is_err());
        assert!(AgentId::parse(&"a".repeat(65)).is_err());
        assert!(AgentId::parse(&format!("{}zz", "a".repeat(62))).is_err());
    }

    #[test]
    fn owner_text_slice_is_verbatim_or_nothing() {
        let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
        let text = cap.admit("naïve text".to_owned());
        assert_eq!(text.slice(0..6).expect("slice").as_str(), "naïve");
        assert_eq!(text.slice(0..0).expect("empty").as_str(), "");
        assert_eq!(text.slice(0..3), None, "splits ï");
        assert_eq!(text.slice(0..99), None);
    }

    #[test]
    fn recipient_set_rejects_empty_and_checks_subset() {
        assert!(RecipientSet::new(std::iter::empty()).is_err());
        let empty_json = "[]";
        assert!(serde_json::from_str::<RecipientSet>(empty_json).is_err());

        let a = Recipient::Agent(sample_agent(1));
        let b = Recipient::Agent(sample_agent(2));
        let set_a = RecipientSet::singleton(a);
        let set_ab = RecipientSet::new([a, b]).expect("non-empty");
        assert!(set_a.is_subset_of(&set_ab));
        assert!(!set_ab.is_subset_of(&set_a));
    }

    #[test]
    fn compartment_slug_validation() {
        assert!(Compartment::parse("dm").is_ok());
        assert!(Compartment::parse("work.alpha-1_2").is_ok());
        assert!(Compartment::parse("").is_err());
        assert!(Compartment::parse("UPPER").is_err());
        assert!(Compartment::parse("-leading-dash").is_err());
        assert!(Compartment::parse("has space").is_err());
        assert!(Compartment::parse("a/b").is_err());
        assert!(Compartment::parse(&"a".repeat(65)).is_err());
    }

    #[test]
    fn egress_t0_and_t1_always_denied() {
        let c = comp("dm");
        let to_owner = RecipientSet::owner_only();
        let to_peer = RecipientSet::singleton(Recipient::Agent(sample_agent(1)));

        for tier in [DataTier::T0Secret, DataTier::T1Sealed] {
            let label = Label {
                tier,
                compartment: c.clone(),
            };
            assert_eq!(
                check_egress(&label, &c, &to_owner, "hello"),
                EgressDecision::Deny(DenyReason::TierForbidsEgress)
            );
            assert_eq!(
                check_egress(&label, &c, &to_peer, "hello"),
                EgressDecision::Deny(DenyReason::TierForbidsEgress)
            );
        }
    }

    #[test]
    fn egress_t2_allows_owner_only() {
        let c = comp("notes");
        let label = Label {
            tier: DataTier::T2Private,
            compartment: c.clone(),
        };
        assert_eq!(
            check_egress(&label, &c, &RecipientSet::owner_only(), "safe note"),
            EgressDecision::Allow
        );
        let peer = RecipientSet::singleton(Recipient::Agent(sample_agent(9)));
        assert_eq!(
            check_egress(&label, &c, &peer, "safe note"),
            EgressDecision::Deny(DenyReason::RecipientNotAllowed)
        );
    }

    #[test]
    fn egress_compartment_mismatch_and_secret_content_always_deny() {
        let c_dm = comp("dm");
        let c_other = comp("vault");
        let peer = RecipientSet::singleton(Recipient::Agent(sample_agent(3)));
        let label = Label {
            tier: DataTier::T3Shareable(peer.clone()),
            compartment: c_dm.clone(),
        };

        assert_eq!(
            check_egress(&label, &c_other, &peer, "hello"),
            EgressDecision::Deny(DenyReason::CompartmentMismatch)
        );

        let secret = format!("my token is {}{}", "sk-", "abcdefghijklmnop");
        match check_egress(&label, &c_dm, &peer, &secret) {
            EgressDecision::Deny(DenyReason::SensitiveContent(labels)) => {
                assert!(labels.contains(&"openai_key"));
            }
            other => panic!("expected SensitiveContent deny, got {other:?}"),
        }
    }

    #[test]
    fn untrusted_text_escapes_backslash_control_ansi_invisible_tags_and_bidi() {
        let malicious = UntrustedText::from_external(
            "a\\nb\x1b[31mRED\u{202E}rtl\n\u{200B}\u{200D}\u{2060}\u{FEFF}\u{00AD}\u{FE0F}\u{E0041}\u{E000}\u{FDD0}",
        );
        let escaped = malicious.to_escaped_display();
        // Literal `\n` renders as `\\n`, distinct from actual newline `\n`.
        assert!(escaped.starts_with("a\\\\nb"));
        assert!(!escaped.contains('\x1b'));
        assert!(!escaped.contains('\u{202E}'));
        assert!(!escaped.contains('\n'));
        assert!(!escaped.contains('\u{200B}'));
        assert!(!escaped.contains('\u{200D}'));
        assert!(!escaped.contains('\u{2060}'));
        assert!(!escaped.contains('\u{FEFF}'));
        assert!(!escaped.contains('\u{00AD}'));
        assert!(!escaped.contains('\u{FE0F}'));
        assert!(!escaped.contains('\u{E0041}'));
        assert!(!escaped.contains('\u{E000}'));
        assert!(!escaped.contains('\u{FDD0}'));
        assert!(escaped.contains("\\u{1b}"));
        assert!(escaped.contains("\\u{202e}"));
        assert!(escaped.contains("\\u{200b}"));
        assert!(escaped.contains("\\u{200d}"));
        assert!(escaped.contains("\\u{2060}"));
        assert!(escaped.contains("\\u{feff}"));
        assert!(escaped.contains("\\u{ad}"));
        assert!(escaped.contains("\\u{fe0f}"));
        assert!(escaped.contains("\\u{e0041}"));
        assert!(escaped.contains("\\u{e000}"));
        assert!(escaped.contains("\\u{fdd0}"));
        // Backslash escaping guarantees distinct strings never collide after escaping.
        assert_ne!(escape_for_display("\\n"), escape_for_display("\n"));
        assert_ne!(
            escape_for_display("\\u{202e}"),
            escape_for_display("\u{202e}")
        );
    }

    #[test]
    fn egress_blocks_zero_width_obfuscated_secrets_and_otp_but_allows_agent_id() {
        let c_dm = comp("dm");
        let peer = RecipientSet::singleton(Recipient::Agent(sample_agent(3)));
        let label = Label {
            tier: DataTier::T3Shareable(peer.clone()),
            compartment: c_dm.clone(),
        };

        assert!(check_egress(&label, &c_dm, &peer, "pass\u{200b}word=hunter2").is_denied());
        assert!(check_egress(&label, &c_dm, &peer, "your otp is 123456").is_denied());
        assert_eq!(
            check_egress(&label, &c_dm, &peer, "my backup code is 1234-5678"),
            EgressDecision::Deny(DenyReason::SensitiveContent(vec!["credential_phrase"]))
        );

        // Mentioning a 64-hex AgentId in a DM is allowed.
        let peer_hex = sample_agent(0xab).to_hex();
        assert_eq!(
            check_egress(&label, &c_dm, &peer, &format!("reach out to {peer_hex}")),
            EgressDecision::Allow
        );
    }

    #[test]
    fn trusted_prompt_builder_composes_instructions_and_owner_text() {
        let cap = {
            let stdin = std::io::stdin();
            let lock = stdin.lock();
            OwnerInputCap::from_local_stdin(&lock)
        };
        let owner = cap.admit("check status".to_owned());
        let mut b = TrustedPromptBuilder::new();
        b.instruction("You are Fae.").owner(&owner);
        let prompt = b.build();
        assert!(prompt.as_str().contains("You are Fae."));
        assert!(prompt.as_str().contains("check status"));
    }

    #[test]
    fn observer_ledger_is_bounded_and_stores_no_payload() {
        let mut ledger = ObserverLedger::new(2);
        let c = comp("dm");
        let to = RecipientSet::owner_only();
        let d1 = EgressDecision::Allow;
        let d2 = EgressDecision::Deny(DenyReason::TierForbidsEgress);

        assert_eq!(ledger.record(c.clone(), to.clone(), &d1).unwrap(), 1);
        assert_eq!(ledger.record(c.clone(), to.clone(), &d2).unwrap(), 2);
        assert_eq!(
            ledger.record(c, to, &d1),
            Err(MembraneError::LedgerFull { capacity: 2 })
        );
        assert_eq!(ledger.len(), 2);
    }

    proptest! {
        #[test]
        fn untrusted_debug_never_leaks_canary(canary in "[A-Za-z0-9]{12,40}") {
            let u = UntrustedText::from_external(canary.clone());
            let dbg = format!("{u:?}");
            prop_assert!(!dbg.contains(&canary));
            let expected = format!("{} bytes", canary.len());
            prop_assert!(dbg.contains(&expected));
        }

        #[test]
        fn t3_egress_allowed_iff_subset(
            allowed_mask in 1u8..16u8,
            target_mask in 1u8..16u8,
        ) {
            let to_set = |mask: u8| {
                let mut v = Vec::new();
                for bit in 0..4u8 {
                    if (mask & (1 << bit)) != 0 {
                        if bit == 0 {
                            v.push(Recipient::Owner);
                        } else {
                            v.push(Recipient::Agent(sample_agent(bit)));
                        }
                    }
                }
                RecipientSet::new(v).expect("mask >= 1")
            };
            let allowed = to_set(allowed_mask);
            let target = to_set(target_mask);
            let c = comp("dm");
            let label = Label {
                tier: DataTier::T3Shareable(allowed.clone()),
                compartment: c.clone(),
            };
            let decision = check_egress(&label, &c, &target, "ordinary message");
            let expected_allow = (target_mask & !allowed_mask) == 0;
            prop_assert_eq!(decision.is_allowed(), expected_allow);
        }
    }
}
