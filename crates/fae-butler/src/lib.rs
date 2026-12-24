//! Natural-language front end for `fae`.
//!
//! One turn runs through these steps:
//!
//! 1. The pre-masker hides quoted, pasted, forwarded, fenced, tagged and JSON text.
//! 2. A small local model classifies what is left as `{"intent","more"}`, nothing else.
//!    Receipt questions and "What needs my attention?" are recognised without it.
//! 3. The answer is reconciled with the verb at the start of the owner's own words.
//! 4. Recipients, messages and facts are cut verbatim from the utterance.
//!
//! The result is a [`TurnVerdict`]. This crate never performs an action: it depends on
//! neither the x0x client nor the vault, and every write is a proposal for `fae-gate`.
//!
//! # Taint
//!
//! Only owner text can become part of a proposal. Each rejected example below is paired
//! with one that compiles, because `compile_fail` passes on any error at all.
//!
//! An [`OwnerSpan`], and so every message and fact, comes from [`OwnerText`]:
//!
//! ```
//! # use fae_butler::OwnerSpan;
//! fn cut(t: &fae_membrane::OwnerText) -> Option<OwnerSpan> { OwnerSpan::of(t, 0..1) }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::OwnerSpan;
//! fn cut(t: &fae_membrane::UntrustedText) -> Option<OwnerSpan> { OwnerSpan::of(t, 0..1) }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::OwnerSpan;
//! fn cut(t: &fae_vault::StoredText) -> Option<OwnerSpan> { OwnerSpan::of(t, 0..1) }
//! ```
//!
//! Proposals take spans, not untrusted or stored text:
//!
//! ```
//! # use fae_butler::{OwnerSpan, Remember, SendDm};
//! # use fae_gate::Taint;
//! fn note(t: OwnerSpan) -> Remember { Remember::new(t, Taint::Untrusted) }
//! fn send(to: fae_membrane::AgentId, t: OwnerSpan) -> SendDm {
//!     SendDm::new(to, None, t, Taint::Untrusted)
//! }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::{OwnerSpan, Remember, SendDm};
//! # use fae_gate::Taint;
//! fn note(t: fae_membrane::UntrustedText) -> Remember { Remember::new(t, Taint::Untrusted) }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::{OwnerSpan, Remember, SendDm};
//! # use fae_gate::Taint;
//! fn note(t: fae_vault::StoredText) -> Remember { Remember::new(t, Taint::Untrusted) }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::{OwnerSpan, Remember, SendDm};
//! # use fae_gate::Taint;
//! fn send(to: fae_membrane::AgentId, t: fae_membrane::UntrustedText) -> SendDm {
//!     SendDm::new(to, None, t, Taint::Untrusted)
//! }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::{OwnerSpan, Remember, SendDm};
//! # use fae_gate::Taint;
//! fn send(to: fae_membrane::AgentId, t: fae_vault::StoredText) -> SendDm {
//!     SendDm::new(to, None, t, Taint::Untrusted)
//! }
//! ```
//!
//! The model only sees an utterance as a [`MaskedView`], which only the pre-masker can
//! make:
//!
//! ```
//! # use fae_butler::{MaskedView, Tier1Request};
//! fn ask(t: &MaskedView) -> Tier1Request<'_> { Tier1Request::Intent(t) }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::{MaskedView, Tier1Request};
//! fn ask(t: &fae_membrane::UntrustedText) -> Tier1Request<'_> { Tier1Request::Intent(t) }
//! ```
//! ```compile_fail,E0308
//! # use fae_butler::{MaskedView, Tier1Request};
//! fn ask(t: &fae_membrane::OwnerText) -> Tier1Request<'_> { Tier1Request::Intent(t) }
//! ```
//! ```compile_fail,E0423
//! # use fae_butler::{MaskedView, Tier1Request};
//! fn forge(t: String) -> MaskedView { MaskedView(t) }
//! ```
//!
//! A brief is the one other thing the model sees, and it does not go through the masker.
//! A [`BriefBundle`] holds escaped lines from open loops, redacted DMs and Fae's own
//! alerts, so it can contain text written by peers. What limits the harm is the reply: it
//! can only change the order of those lines, never their wording or number.
//!
//! Past the proposal, a gate action does not accept [`UntrustedText`] either, and an
//! `ActionCapsule` comes only from an approval bound to what the owner was shown:
//!
//! ```
//! # use fae_gate::{Action, ActionCapsule, Gate, GateError, Origin, PendingId};
//! # use fae_membrane::{AgentId, Compartment, Label};
//! fn act(to: AgentId, body: String, label: Label, from_compartment: Compartment) -> Action {
//!     Action::SendDm { to, body, label, from_compartment }
//! }
//! fn approve(g: &Gate, id: &PendingId, shown: [u8; 32]) -> Result<ActionCapsule, GateError> {
//!     g.approve(id, Origin::OwnerTyped, shown)
//! }
//! ```
//! ```compile_fail,E0308
//! # use fae_gate::{Action, ActionCapsule, Gate, GateError, Origin, PendingId};
//! # use fae_membrane::{AgentId, Compartment, Label};
//! fn act(to: AgentId, body: fae_membrane::UntrustedText, label: Label, from_compartment: Compartment) -> Action {
//!     Action::SendDm { to, body, label, from_compartment }
//! }
//! ```
//! ```compile_fail,E0308
//! # use fae_gate::{Action, ActionCapsule, Gate, GateError, Origin, PendingId};
//! # use fae_membrane::{AgentId, Compartment, Label};
//! fn act(to: AgentId, body: fae_vault::StoredText, label: Label, from_compartment: Compartment) -> Action {
//!     Action::SendDm { to, body, label, from_compartment }
//! }
//! ```
//! ```compile_fail,E0061
//! # use fae_gate::{Action, ActionCapsule, Gate, GateError, Origin, PendingId};
//! # use fae_membrane::{AgentId, Compartment, Label};
//! fn approve(g: &Gate, id: &PendingId, shown: [u8; 32]) -> Result<ActionCapsule, GateError> {
//!     g.approve(id, Origin::OwnerTyped)
//! }
//! ```
//!
//! Outside `fae-gate` a capsule can be passed on, but not put together or altered:
//!
//! ```
//! # use fae_gate::ActionCapsule;
//! fn keep(c: ActionCapsule) -> ActionCapsule { c }
//! ```
//! ```compile_fail,E0451
//! # use fae_gate::ActionCapsule;
//! fn alter(c: ActionCapsule) -> ActionCapsule { ActionCapsule { nonce: [0; 16], ..c } }
//! ```
//!
//! These guarantees cover this crate's types. `StoredText::as_str` is public, so other
//! code that builds an `Action` by hand can still copy stored text into it.
//!
//! [`OwnerText`]: fae_membrane::OwnerText
//! [`UntrustedText`]: fae_membrane::UntrustedText

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod brief;
mod cues;
mod http;
mod intent;
mod patterns;
mod peers;
mod plan;
mod premask;
mod spans;
mod tier1;

pub use brief::{BriefBundle, BriefItem, BriefKind};
pub use intent::{Intent, IntentReply};
pub use peers::{PeerBook, PeerBookError};
pub use plan::{
    ActionProposal, ButlerPlan, ClarifyReason, Dossier, EscalationReason, Remember, SendDm,
    TurnVerdict,
};
pub use premask::{MaskReason, MaskedView, Utterance};
pub use spans::OwnerSpan;
pub use tier1::{
    ButlerUrl, ButlerUrlError, LlamaClient, Tier1Client, Tier1Error, Tier1Request,
    MAX_BRIEF_INPUT_BYTES, MAX_INTENT_INPUT_BYTES, TIER1_CONTEXT_TOKENS, TIER1_MODEL,
};

use cues::Cue;
use fae_membrane::{should_block_remote_egress, OwnerText};

/// Routes natural-language turns with the help of a local Tier-1 model.
pub struct Butler {
    client: Box<dyn Tier1Client>,
}

impl Butler {
    pub fn new(client: impl Tier1Client + 'static) -> Self {
        Self {
            client: Box::new(client),
        }
    }

    /// Decide what one utterance asks for. Has no side effects beyond one model call.
    pub fn turn(&self, owner: &OwnerText, peers: &PeerBook) -> TurnVerdict {
        self.decide(owner, peers, true)
    }

    /// Like [`Self::turn`], for text the owner may not have typed. The wording alone never
    /// makes it a brief request; only the model can.
    pub fn turn_pasted(&self, owner: &OwnerText, peers: &PeerBook) -> TurnVerdict {
        self.decide(owner, peers, false)
    }

    fn decide(&self, owner: &OwnerText, peers: &PeerBook, typed: bool) -> TurnVerdict {
        let u = Utterance::premask(owner);
        if u.view().as_str().is_empty() {
            return TurnVerdict::NoRequest;
        }
        let cue = cues::detect(u.visible(), peers);

        // The model has no intent for receipts, and an id needs no interpretation.
        if cue.is_none() {
            if let Some(logical_id) = spans::receipt_id(&u) {
                return TurnVerdict::Plan(ButlerPlan::Receipt { logical_id });
            }
        }
        // The model tends to see no request in these words. A brief only reads.
        if typed && cues::asks_for_brief(u.visible()) {
            return TurnVerdict::Plan(ButlerPlan::Brief);
        }
        // Credentials stay out of the model's context. Saving one is local and
        // reversible, so the owner's own verb is enough for that. The scanner undoes
        // the same folding itself; the folded text is checked as well because the view is
        // made from it.
        if should_block_remote_egress(owner.as_str()) || should_block_remote_egress(u.folded()) {
            return match cue {
                Some(Cue::Remember) => remember(&u, true),
                _ => TurnVerdict::Clarify(ClarifyReason::Secret),
            };
        }
        if u.view().as_str().len() > MAX_INTENT_INPUT_BYTES {
            return TurnVerdict::Clarify(ClarifyReason::TooLong);
        }

        let reply = self
            .client
            .complete(&Tier1Request::Intent(u.view()))
            .and_then(|content| IntentReply::parse(&content));
        match reply {
            Ok(reply) => route(&u, peers, cue, reply),
            // No model answer, so no safety net either: guessing from a verb alone is
            // only for when the model looked and saw nothing.
            Err(e) => TurnVerdict::Unavailable(e),
        }
    }

    /// Every item of a brief, in the order the model prefers. Falls back to the bundle's
    /// own order if the model fails or its reply is not grounded. An empty bundle makes
    /// no model call.
    pub fn rank_brief<'b>(&self, bundle: &'b BriefBundle) -> Vec<&'b BriefItem> {
        if bundle.is_empty() {
            return Vec::new();
        }
        self.client
            .complete(&Tier1Request::Brief(bundle))
            .and_then(|reply| bundle.rank(&reply))
            .unwrap_or_else(|_| bundle.items().iter().collect())
    }
}

/// Reconcile the model's intent with the owner's verb cue.
fn route(u: &Utterance<'_>, peers: &PeerBook, cue: Option<Cue>, reply: IntentReply) -> TurnVerdict {
    let external = cue.is_some_and(Cue::is_external);
    let escalate =
        |reason| TurnVerdict::Escalate(Dossier::new(reason, u.owner().clone(), u.taint()));
    if reply.more {
        return escalate(EscalationReason::MultipleRequests);
    }
    match (reply.intent, cue) {
        // The safety net: the model saw no request, but the owner's visible words start
        // with an outward-facing command. Text that tries to steer the model never leads
        // to a send, but the owner is still told what was not done.
        (Intent::Send | Intent::Share | Intent::None | Intent::Unclear, Some(Cue::Send)) => {
            if u.is_hostile() {
                return TurnVerdict::Clarify(ClarifyReason::Hostile);
            }
            match spans::send_dm(u, peers) {
                Ok(dm) => TurnVerdict::Plan(ButlerPlan::Write(ActionProposal::SendDm(dm))),
                Err(reason) => TurnVerdict::Clarify(reason),
            }
        }
        // The words start a send, but the model read a different request. The safety net is
        // only for a model that saw no request, so refuse, and say that nothing was sent
        // instead of answering for the model's reading.
        (_, Some(Cue::Send)) => TurnVerdict::Clarify(ClarifyReason::SendConflict),
        (Intent::None | Intent::Unclear, Some(Cue::Remember)) => {
            TurnVerdict::Clarify(ClarifyReason::Remember)
        }
        (Intent::None | Intent::Unclear, Some(command)) => {
            TurnVerdict::Unsupported(command.intent())
        }
        // A command too loosely worded for a proposal still deserves a better answer than
        // "no request".
        (Intent::None | Intent::Unclear, None) => match cues::resembles(u.visible()) {
            Some(Cue::Send) if u.is_hostile() => TurnVerdict::Clarify(ClarifyReason::Hostile),
            Some(Cue::Send) => TurnVerdict::Clarify(ClarifyReason::UnknownRecipient),
            Some(command) => TurnVerdict::Unsupported(command.intent()),
            None if reply.intent == Intent::Unclear => TurnVerdict::Clarify(ClarifyReason::Unclear),
            None => TurnVerdict::NoRequest,
        },

        (Intent::Send, _) => TurnVerdict::Clarify(ClarifyReason::MissingMessage),
        (Intent::Remember, Some(Cue::Remember)) => remember(u, false),
        (Intent::Remember, _) => TurnVerdict::Clarify(ClarifyReason::Remember),

        (Intent::Research | Intent::Analyze | Intent::Consensus, _) => {
            escalate(EscalationReason::Specialist(reply.intent))
        }
        (Intent::Recall | Intent::Find | Intent::ListOpenLoops | Intent::Brief, _) if external => {
            TurnVerdict::Clarify(ClarifyReason::Unclear)
        }
        (Intent::Recall | Intent::Find, _) => match spans::query(u) {
            Some(query) => TurnVerdict::Plan(ButlerPlan::Recall { query }),
            None => TurnVerdict::Clarify(ClarifyReason::MissingQuery),
        },
        (Intent::ListOpenLoops, _) => TurnVerdict::Plan(ButlerPlan::OpenLoops),
        (Intent::Brief, _) => TurnVerdict::Plan(ButlerPlan::Brief),

        (
            Intent::Ask
            | Intent::Undo
            | Intent::Open
            | Intent::Remind
            | Intent::Share
            | Intent::Schedule
            | Intent::Call
            | Intent::Draft
            | Intent::Delete
            | Intent::Routine,
            _,
        ) => TurnVerdict::Unsupported(reply.intent),
    }
}

/// Propose the fact in `u` as a note. `secret` if `u` looks like a credential.
fn remember(u: &Utterance<'_>, secret: bool) -> TurnVerdict {
    let Some(fact) = spans::fact(u) else {
        return TurnVerdict::Clarify(ClarifyReason::Remember);
    };
    let mut note = Remember::new(fact, u.taint());
    if secret {
        note = note.into_secret();
    }
    TurnVerdict::Plan(ButlerPlan::Write(ActionProposal::Remember(note)))
}

#[cfg(test)]
mod tests;
