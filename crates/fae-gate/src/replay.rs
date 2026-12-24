use std::collections::{HashSet, VecDeque};
use std::sync::Mutex;

use fae_membrane::AgentId;

use crate::error::GateError;

/// Maximum number of envelopes remembered by [`InMemoryReplayStore`].
const MAX_SEEN_ENVELOPES: usize = 16_384;

/// Result of a replay check.
#[must_use = "a replayed envelope must be rejected"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayVerdict {
    /// Never accepted before.
    Fresh,
    /// Already accepted.
    Replayed,
}

/// Envelopes that were accepted but are not recorded yet, and will need room.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reserved {
    /// Those from the sender being checked.
    pub from_sender: usize,
    /// Those from anyone, including that sender.
    pub total: usize,
}

/// Remembers which `(sender, envelope_id)` pairs were accepted.
///
/// Checking and recording are separate steps, because an envelope is recorded only after
/// the owner has seen it. `AuditLog` closes the gap between them within one process.
pub trait ReplayStore: Send + Sync {
    /// Look a pair up without changing anything. Called only after the sender's signature
    /// verifies.
    ///
    /// Implementations must return an error if they are not certain, or if they would have
    /// no room to record the pair on top of those `reserved`. The envelope is rejected on
    /// error.
    fn check(
        &self,
        sender: &AgentId,
        envelope_id: &str,
        reserved: Reserved,
    ) -> Result<ReplayVerdict, GateError>;

    /// Record a pair, or do nothing if it is recorded already.
    ///
    /// Implementations must return `Ok` only once the pair is recorded as durably as the
    /// store promises.
    fn record(&self, sender: &AgentId, envelope_id: &str) -> Result<(), GateError>;
}

#[derive(Default)]
struct SeenEnvelopes {
    set: HashSet<(AgentId, String)>,
    order: VecDeque<(AgentId, String)>,
}

/// Process-local replay store holding the most recent 16,384 envelopes.
///
/// It forgets everything on restart, and the oldest entry once full.
#[derive(Default)]
pub struct InMemoryReplayStore {
    seen: Mutex<SeenEnvelopes>,
}

impl ReplayStore for InMemoryReplayStore {
    /// Always has room, because it evicts.
    fn check(
        &self,
        sender: &AgentId,
        envelope_id: &str,
        _: Reserved,
    ) -> Result<ReplayVerdict, GateError> {
        let seen = self.seen.lock().map_err(|_| GateError::LockPoisoned)?;
        Ok(if seen.set.contains(&(*sender, envelope_id.to_owned())) {
            ReplayVerdict::Replayed
        } else {
            ReplayVerdict::Fresh
        })
    }

    fn record(&self, sender: &AgentId, envelope_id: &str) -> Result<(), GateError> {
        let mut seen = self.seen.lock().map_err(|_| GateError::LockPoisoned)?;
        let key = (*sender, envelope_id.to_owned());
        if seen.set.contains(&key) {
            return Ok(());
        }
        if seen.order.len() >= MAX_SEEN_ENVELOPES {
            if let Some(oldest) = seen.order.pop_front() {
                seen.set.remove(&oldest);
            }
        }
        seen.set.insert(key.clone());
        seen.order.push_back(key);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_store_is_per_sender_and_evicts_oldest_first() {
        let store = InMemoryReplayStore::default();
        let a = AgentId::from_bytes([1; 32]);
        let b = AgentId::from_bytes([2; 32]);
        assert_eq!(
            store.check(&a, "0", Reserved::default()),
            Ok(ReplayVerdict::Fresh)
        );
        assert_eq!(
            store.check(&a, "0", Reserved::default()),
            Ok(ReplayVerdict::Fresh),
            "read-only"
        );
        // Recording twice takes one place, not two.
        for _ in 0..2 {
            assert_eq!(store.record(&a, "0"), Ok(()));
        }
        assert_eq!(
            store.check(&a, "0", Reserved::default()),
            Ok(ReplayVerdict::Replayed)
        );
        assert_eq!(
            store.check(&b, "0", Reserved::default()),
            Ok(ReplayVerdict::Fresh)
        );
        assert_eq!(store.record(&b, "0"), Ok(()));
        for i in 2..MAX_SEEN_ENVELOPES {
            assert_eq!(store.record(&a, &i.to_string()), Ok(()));
        }
        assert_eq!(
            store.check(&a, "0", Reserved::default()),
            Ok(ReplayVerdict::Replayed)
        );
        // Full: one more evicts only the oldest entry.
        assert_eq!(store.record(&a, "new"), Ok(()));
        assert_eq!(
            store.check(&b, "0", Reserved::default()),
            Ok(ReplayVerdict::Replayed)
        );
        assert_eq!(
            store.check(&a, "0", Reserved::default()),
            Ok(ReplayVerdict::Fresh)
        );
    }
}
