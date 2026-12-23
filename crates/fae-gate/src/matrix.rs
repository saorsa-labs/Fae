use fae_membrane::AgentId;
use serde::Serialize;

/// Source of an action request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "agent_id", rename_all = "snake_case")]
pub enum Origin {
    OwnerTyped,
    OwnerSpeech,
    Model,
    Peer(AgentId),
}

/// Side-effect class of an action. Derived from the `Action` variant, never caller-supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    Read,
    Prepare,
    Draft,
    IrreversibleCommit,
}

/// Taint status tracking whether untrusted external data influenced the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Taint {
    Clean,
    Untrusted,
}

impl Taint {
    /// Combine two taint values. `Untrusted` is sticky.
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Clean, Self::Clean) => Self::Clean,
            (Self::Untrusted, _) | (_, Self::Untrusted) => Self::Untrusted,
        }
    }
}

/// Reason the authorization matrix denied a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixDenyReason {
    SpeechCannotCommit,
    PeerOriginDenied,
}

/// Result of consulting the exhaustive `Origin × Effect × Taint` matrix.
#[must_use = "authorization matrix verdicts must be checked"]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "verdict", content = "reason", rename_all = "snake_case")]
pub enum Verdict {
    Allow,
    NeedsCapsule,
    Deny(MatrixDenyReason),
}

/// Exhaustive authorization matrix over `Origin × Effect × Taint`.
///
/// Explicitly contains ZERO wildcard `_` arms. `Taint::Untrusted` never relaxes
/// any cell (and requires a visible taint banner during capsule approval).
pub fn authorise_matrix(origin: &Origin, effect: Effect, taint: Taint) -> Verdict {
    match (origin, effect, taint) {
        (Origin::OwnerTyped, Effect::Read, Taint::Clean) => Verdict::Allow,
        (Origin::OwnerTyped, Effect::Read, Taint::Untrusted) => Verdict::Allow,
        (Origin::OwnerTyped, Effect::Prepare, Taint::Clean) => Verdict::Allow,
        (Origin::OwnerTyped, Effect::Prepare, Taint::Untrusted) => Verdict::Allow,
        (Origin::OwnerTyped, Effect::Draft, Taint::Clean) => Verdict::Allow,
        (Origin::OwnerTyped, Effect::Draft, Taint::Untrusted) => Verdict::Allow,
        (Origin::OwnerTyped, Effect::IrreversibleCommit, Taint::Clean) => Verdict::NeedsCapsule,
        (Origin::OwnerTyped, Effect::IrreversibleCommit, Taint::Untrusted) => Verdict::NeedsCapsule,

        (Origin::OwnerSpeech, Effect::Read, Taint::Clean) => Verdict::Allow,
        (Origin::OwnerSpeech, Effect::Read, Taint::Untrusted) => Verdict::Allow,
        (Origin::OwnerSpeech, Effect::Prepare, Taint::Clean) => Verdict::Allow,
        (Origin::OwnerSpeech, Effect::Prepare, Taint::Untrusted) => Verdict::Allow,
        (Origin::OwnerSpeech, Effect::Draft, Taint::Clean) => Verdict::Allow,
        (Origin::OwnerSpeech, Effect::Draft, Taint::Untrusted) => Verdict::Allow,
        (Origin::OwnerSpeech, Effect::IrreversibleCommit, Taint::Clean) => {
            Verdict::Deny(MatrixDenyReason::SpeechCannotCommit)
        }
        (Origin::OwnerSpeech, Effect::IrreversibleCommit, Taint::Untrusted) => {
            Verdict::Deny(MatrixDenyReason::SpeechCannotCommit)
        }

        (Origin::Model, Effect::Read, Taint::Clean) => Verdict::Allow,
        (Origin::Model, Effect::Read, Taint::Untrusted) => Verdict::Allow,
        (Origin::Model, Effect::Prepare, Taint::Clean) => Verdict::Allow,
        (Origin::Model, Effect::Prepare, Taint::Untrusted) => Verdict::Allow,
        (Origin::Model, Effect::Draft, Taint::Clean) => Verdict::Allow,
        (Origin::Model, Effect::Draft, Taint::Untrusted) => Verdict::Allow,
        (Origin::Model, Effect::IrreversibleCommit, Taint::Clean) => Verdict::NeedsCapsule,
        (Origin::Model, Effect::IrreversibleCommit, Taint::Untrusted) => Verdict::NeedsCapsule,

        (Origin::Peer(_), Effect::Read, Taint::Clean) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::Read, Taint::Untrusted) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::Prepare, Taint::Clean) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::Prepare, Taint::Untrusted) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::Draft, Taint::Clean) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::Draft, Taint::Untrusted) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::IrreversibleCommit, Taint::Clean) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
        (Origin::Peer(_), Effect::IrreversibleCommit, Taint::Untrusted) => {
            Verdict::Deny(MatrixDenyReason::PeerOriginDenied)
        }
    }
}
