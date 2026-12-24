use std::collections::HashMap;

use fae_gate::{GateError, ReplayStore, ReplayVerdict};
use fae_membrane::AgentId;

use crate::codec::{put_bytes, Reader, BAD_ENCODING};
use crate::error::VaultError;
use crate::seal::{Part, Sealer};
use crate::vault::{Vault, REPLAY_SEEN};

/// Most replay entries one vault holds.
pub const MAX_REPLAY_ENTRIES: usize = 262_144;

/// Most replay entries kept for one sender, so a single peer cannot use up the total.
pub const MAX_REPLAY_ENTRIES_PER_SENDER: usize = 16_384;

/// Live entry counts, rebuilt from the table on open.
pub(crate) struct ReplayCounts {
    per_sender: HashMap<AgentId, usize>,
    total: usize,
    pub(crate) max_total: usize,
    pub(crate) max_per_sender: usize,
}

impl Default for ReplayCounts {
    fn default() -> Self {
        Self {
            per_sender: HashMap::new(),
            total: 0,
            max_total: MAX_REPLAY_ENTRIES,
            max_per_sender: MAX_REPLAY_ENTRIES_PER_SENDER,
        }
    }
}

impl ReplayCounts {
    pub(crate) fn add(&mut self, sender: AgentId) {
        *self.per_sender.entry(sender).or_default() += 1;
        self.total += 1;
    }

    fn is_full_for(&self, sender: &AgentId) -> bool {
        self.total >= self.max_total
            || self.per_sender.get(sender).copied().unwrap_or(0) >= self.max_per_sender
    }
}

fn encode_entry(sender: &AgentId, envelope_id: &str) -> Result<Vec<u8>, VaultError> {
    let mut entry = Vec::with_capacity(36 + envelope_id.len());
    entry.extend_from_slice(sender.as_bytes());
    put_bytes(&mut entry, envelope_id.as_bytes())?;
    Ok(entry)
}

/// Verify a stored entry against its key and return its sender.
pub(crate) fn open_entry(
    sealer: &Sealer,
    token: &[u8],
    sealed: &[u8],
) -> Result<AgentId, VaultError> {
    let entry = sealer.unseal(Part::Replay, REPLAY_SEEN_NAME, token, sealed)?;
    if sealer.replay_token(&entry).as_slice() != token {
        return Err(VaultError::Corrupt("replay entry does not match its key"));
    }
    let mut r = Reader::new(&entry);
    let sender = AgentId::from_bytes(r.array().map_err(|_| BAD_ENCODING)?);
    r.str()?;
    r.finish()?;
    Ok(sender)
}

pub(crate) const REPLAY_SEEN_NAME: &str = "replay_seen";

/// Durable [`ReplayStore`] backed by a [`Vault`].
///
/// An entry is on disk before `Fresh` is returned. Entries are never evicted, because
/// a version 1 envelope has no timestamp: anything forgotten could be replayed. Once a
/// quota is reached, new envelopes are refused.
pub struct VaultReplayStore {
    vault: Vault,
}

impl VaultReplayStore {
    pub(crate) fn new(vault: Vault) -> Self {
        Self { vault }
    }

    fn check(&self, sender: &AgentId, envelope_id: &str) -> Result<ReplayVerdict, VaultError> {
        let sealer = self.vault.sealer();
        let entry = encode_entry(sender, envelope_id)?;
        let token = sealer.replay_token(&entry);
        let mut state = self.vault.lock()?;

        // The lock is held throughout, so nothing can insert between check and write.
        let txn = self.vault.begin_read()?;
        let table = txn.open_table(REPLAY_SEEN).map_err(VaultError::storage)?;
        if let Some(sealed) = table.get(token.as_slice()).map_err(VaultError::storage)? {
            open_entry(sealer, &token, sealed.value())?;
            return Ok(ReplayVerdict::Replayed);
        }
        if state.replay.is_full_for(sender) {
            return Err(VaultError::LimitExceeded("replay entries"));
        }
        let sealed = sealer.seal(Part::Replay, REPLAY_SEEN_NAME, &token, &entry)?;
        self.vault.write(&mut state, |txn| {
            let mut table = txn.open_table(REPLAY_SEEN).map_err(VaultError::storage)?;
            table
                .insert(token.as_slice(), sealed.as_slice())
                .map_err(VaultError::storage)?;
            Ok(())
        })?;
        state.replay.add(*sender);
        Ok(ReplayVerdict::Fresh)
    }
}

impl ReplayStore for VaultReplayStore {
    fn check_and_insert(
        &self,
        sender: &AgentId,
        envelope_id: &str,
    ) -> Result<ReplayVerdict, GateError> {
        self.check(sender, envelope_id).map_err(|e| match e {
            VaultError::LimitExceeded(_) => GateError::ReplayStoreFull,
            other => GateError::ReplayStoreFailed(other.to_string()),
        })
    }
}
