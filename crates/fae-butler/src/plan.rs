//! What a turn leads to. Nothing here performs an action.

use fae_gate::Taint;
use fae_membrane::{AgentId, DataTier, OwnerText};

use crate::intent::Intent;
use crate::spans::OwnerSpan;
use crate::tier1::Tier1Error;

/// Outcome of routing one utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnVerdict {
    Plan(ButlerPlan),
    /// Needs a stronger model. Nothing in this workspace sends the dossier anywhere yet.
    Escalate(Dossier),
    Clarify(ClarifyReason),
    /// Understood, but there is no command for it.
    Unsupported(Intent),
    NoRequest,
    /// Tier-1 gave no usable answer. Not the same as the model saying "unclear".
    Unavailable(Tier1Error),
}

/// A single routed request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ButlerPlan {
    Recall { query: OwnerSpan },
    Receipt { logical_id: OwnerSpan },
    OpenLoops,
    Brief,
    Write(ActionProposal),
}

/// A write for `fae-gate` to decide on. A proposal carries no authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionProposal {
    /// Irreversible, so it needs an approved `ActionCapsule`.
    SendDm(SendDm),
    /// Reversible and local, so it needs the policy matrix and an audit record.
    Remember(Remember),
}

/// A proposed direct message. The body can only be a verbatim [`OwnerSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SendDm {
    to: AgentId,
    to_name: Option<String>,
    body: OwnerSpan,
    taint: Taint,
}

impl SendDm {
    pub fn new(to: AgentId, to_name: Option<String>, body: OwnerSpan, taint: Taint) -> Self {
        Self {
            to,
            to_name,
            body,
            taint,
        }
    }

    pub fn to(&self) -> AgentId {
        self.to
    }

    /// Name the owner used, if they did not give the agent id itself.
    pub fn to_name(&self) -> Option<&str> {
        self.to_name.as_deref()
    }

    pub fn body(&self) -> &OwnerSpan {
        &self.body
    }

    pub fn taint(&self) -> Taint {
        self.taint
    }
}

/// A proposed note. The fact can only be a verbatim [`OwnerSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Remember {
    fact: OwnerSpan,
    taint: Taint,
    secret: bool,
}

impl Remember {
    pub fn new(fact: OwnerSpan, taint: Taint) -> Self {
        Self {
            fact,
            taint,
            secret: false,
        }
    }

    /// Mark the note as a credential.
    pub(crate) fn into_secret(self) -> Self {
        Self {
            secret: true,
            ..self
        }
    }

    /// True if the whole utterance looked like a credential. The fact alone may not: in
    /// `Save-password=x` the word that gives it away is cut off with the verb.
    pub fn is_secret(&self) -> bool {
        self.secret
    }

    pub fn fact(&self) -> &OwnerSpan {
        &self.fact
    }

    pub fn taint(&self) -> Taint {
        self.taint
    }

    pub fn into_fact(self) -> OwnerSpan {
        self.fact
    }
}

/// Why a turn needs the owner to say more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClarifyReason {
    /// The model could not tell what was asked, or its answer and the words disagree.
    Unclear,
    /// A send with no visible, uniquely known recipient.
    UnknownRecipient,
    /// A send whose exact message was not dictated.
    MissingMessage,
    /// A send whose message runs into quoted, pasted or other masked text, so it is not
    /// clear which words the owner dictated.
    MixedMessage,
    /// The owner's words start a send, but the model took the request for something else.
    SendConflict,
    /// A send in an utterance containing text that tries to steer the model.
    Hostile,
    /// Something to remember, but without the model agreeing or without any content.
    Remember,
    /// A lookup without anything to look for.
    MissingQuery,
    /// Looks like a credential, so it was not shown to the model.
    Secret,
    TooLong,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationReason {
    /// More than one request. Running only one of them would drop the others silently.
    MultipleRequests,
    /// The kind of work a larger model should do.
    Specialist(Intent),
}

/// A request set aside for a Tier-2 or specialist model.
///
/// Data only: it is private to the owner, so egress rules forbid sending it to anyone
/// else, and no transport for it exists yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dossier {
    reason: EscalationReason,
    request: OwnerText,
    taint: Taint,
}

impl Dossier {
    pub(crate) fn new(reason: EscalationReason, request: OwnerText, taint: Taint) -> Self {
        Self {
            reason,
            request,
            taint,
        }
    }

    pub fn reason(&self) -> EscalationReason {
        self.reason
    }

    pub fn request(&self) -> &OwnerText {
        &self.request
    }

    pub fn taint(&self) -> Taint {
        self.taint
    }

    pub const fn tier(&self) -> DataTier {
        DataTier::T2Private
    }
}
