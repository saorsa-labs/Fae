use crate::egress::{DenyReason, EgressDecision};
use crate::types::{Compartment, MembraneError, RecipientSet};

/// A recorded egress observation. Explicitly carries metadata only — never payload text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObserverEvent {
    pub seq: u64,
    pub compartment: Compartment,
    pub recipients: RecipientSet,
    pub allowed: bool,
    pub deny_reason: Option<DenyReason>,
}

/// Bounded in-memory RAM ledger of egress membrane decisions.
///
/// Fails closed with `MembraneError::LedgerFull` when capacity is exhausted,
/// and never stores raw message payloads.
#[derive(Debug)]
pub struct ObserverLedger {
    capacity: usize,
    next_seq: u64,
    events: Vec<ObserverEvent>,
}

impl ObserverLedger {
    /// Create a bounded observer ledger with the given maximum entry count.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            next_seq: 1,
            events: Vec::with_capacity(capacity.min(1024)),
        }
    }

    /// Record an egress decision without storing any payload text.
    pub fn record(
        &mut self,
        compartment: Compartment,
        recipients: RecipientSet,
        decision: &EgressDecision,
    ) -> Result<u64, MembraneError> {
        if self.events.len() >= self.capacity {
            return Err(MembraneError::LedgerFull {
                capacity: self.capacity,
            });
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let (allowed, deny_reason) = match decision {
            EgressDecision::Allow => (true, None),
            EgressDecision::Deny(reason) => (false, Some(reason.clone())),
        };
        self.events.push(ObserverEvent {
            seq,
            compartment,
            recipients,
            allowed,
            deny_reason,
        });
        Ok(seq)
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn events(&self) -> &[ObserverEvent] {
        &self.events
    }
}
