use std::collections::{HashSet, VecDeque};
use std::sync::Mutex;

use fae_membrane::AgentId;

use crate::error::GateError;

/// Maximum number of envelopes remembered by [`InMemoryReplayStore`].
const MAX_SEEN_ENVELOPES: usize = 16_384;

/// Result of a [`ReplayStore`] lookup.
#[must_use = "a replayed envelope must be rejected"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayVerdict {
    /// Not seen before, and now recorded.
    Fresh,
    /// Already recorded.
    Replayed,
}

/// Remembers which `(sender, envelope_id)` pairs were accepted.
///
/// `gate_envelope` calls this only after the sender's signature verifies.
pub trait ReplayStore: Send + Sync {
    /// Atomically check and record a pair.
    ///
    /// Implementations must return `Fresh` only once the pair is recorded as durably
    /// as the store promises, and an error whenever that is not certain. The envelope
    /// is rejected on error.
    fn check_and_insert(
        &self,
        sender: &AgentId,
        envelope_id: &str,
    ) -> Result<ReplayVerdict, GateError>;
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
    fn check_and_insert(
        &self,
        sender: &AgentId,
        envelope_id: &str,
    ) -> Result<ReplayVerdict, GateError> {
        let mut seen = self.seen.lock().map_err(|_| GateError::LockPoisoned)?;
        let key = (*sender, envelope_id.to_owned());
        if seen.set.contains(&key) {
            return Ok(ReplayVerdict::Replayed);
        }
        if seen.order.len() >= MAX_SEEN_ENVELOPES {
            if let Some(oldest) = seen.order.pop_front() {
                seen.set.remove(&oldest);
            }
        }
        seen.set.insert(key.clone());
        seen.order.push_back(key);
        Ok(ReplayVerdict::Fresh)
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
        assert_eq!(store.check_and_insert(&a, "0"), Ok(ReplayVerdict::Fresh));
        assert_eq!(store.check_and_insert(&a, "0"), Ok(ReplayVerdict::Replayed));
        assert_eq!(store.check_and_insert(&b, "0"), Ok(ReplayVerdict::Fresh));
        for i in 2..MAX_SEEN_ENVELOPES {
            assert_eq!(
                store.check_and_insert(&a, &i.to_string()),
                Ok(ReplayVerdict::Fresh)
            );
        }
        // Full: one more insert evicts only the oldest entry.
        assert_eq!(store.check_and_insert(&a, "new"), Ok(ReplayVerdict::Fresh));
        assert_eq!(store.check_and_insert(&b, "0"), Ok(ReplayVerdict::Replayed));
        assert_eq!(store.check_and_insert(&a, "0"), Ok(ReplayVerdict::Fresh));
    }
}
