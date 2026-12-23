use serde::Serialize;

use crate::scanner::{scan, Severity};
use crate::types::{Compartment, DataTier, Label, RecipientSet};

/// Reason an egress attempt was denied. Carries structured labels only — never payload text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "reason", content = "labels", rename_all = "snake_case")]
pub enum DenyReason {
    TierForbidsEgress,
    RecipientNotAllowed,
    CompartmentMismatch,
    SensitiveContent(Vec<&'static str>),
}

/// Outcome of an egress membrane check.
#[must_use = "egress decisions must be inspected before allowing any outbound flow"]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "decision", content = "detail", rename_all = "snake_case")]
pub enum EgressDecision {
    Allow,
    Deny(DenyReason),
}

impl EgressDecision {
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow)
    }

    pub fn is_denied(&self) -> bool {
        matches!(self, Self::Deny(_))
    }
}

/// Evaluate whether `body` labeled with `label` originating from `from` may egress to `to`.
///
/// Rules (fail-closed):
/// 1. `label.compartment` must match `from`.
/// 2. Secret scan severity `>= Severity::LikelyCredential` or `one_time_code` always denies.
/// 3. `T0Secret` and `T1Sealed` never egress.
/// 4. `T2Private` may egress to `Owner` only.
/// 5. `T3Shareable(allowed)` requires `to ⊆ allowed`.
pub fn check_egress(
    label: &Label,
    from: &Compartment,
    to: &RecipientSet,
    body: &str,
) -> EgressDecision {
    if &label.compartment != from {
        return EgressDecision::Deny(DenyReason::CompartmentMismatch);
    }

    let scan_result = scan(body);
    if scan_result.severity >= Severity::LikelyCredential
        || scan_result.labels.contains(&"one_time_code")
    {
        return EgressDecision::Deny(DenyReason::SensitiveContent(scan_result.labels));
    }

    match &label.tier {
        DataTier::T0Secret | DataTier::T1Sealed => {
            EgressDecision::Deny(DenyReason::TierForbidsEgress)
        }
        DataTier::T2Private => {
            if to.is_subset_of(&RecipientSet::owner_only()) {
                EgressDecision::Allow
            } else {
                EgressDecision::Deny(DenyReason::RecipientNotAllowed)
            }
        }
        DataTier::T3Shareable(allowed) => {
            if to.is_subset_of(allowed) {
                EgressDecision::Allow
            } else {
                EgressDecision::Deny(DenyReason::RecipientNotAllowed)
            }
        }
    }
}
