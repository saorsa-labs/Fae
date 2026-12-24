use std::collections::HashMap;

use fae_gate::{GateError, ReplayStore, ReplayVerdict, Reserved};
use fae_membrane::AgentId;

use crate::codec::{put_bytes, Reader, BAD_ENCODING};
use crate::error::VaultError;
use crate::seal::{Part, Sealer};
use crate::vault::{put, State, Vault, REPLAY_SEEN};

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

    fn is_full_for(&self, sender: &AgentId, reserved: Reserved) -> bool {
        let from_sender = self.per_sender.get(sender).copied().unwrap_or(0);
        self.total.saturating_add(reserved.total) >= self.max_total
            || from_sender.saturating_add(reserved.from_sender) >= self.max_per_sender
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

/// Key and plaintext of a row.
type ReplayRow = ([u8; 32], Vec<u8>);

pub(crate) const REPLAY_SEEN_NAME: &str = "replay_seen";

/// Durable [`ReplayStore`] backed by a [`Vault`].
///
/// An entry is on disk before `record` returns `Ok`. Entries are never evicted, because
/// a version 1 envelope has no timestamp: anything forgotten could be replayed. Once a
/// quota is reached, new envelopes are refused.
pub struct VaultReplayStore {
    vault: Vault,
}

impl VaultReplayStore {
    pub(crate) fn new(vault: Vault) -> Self {
        Self { vault }
    }

    /// The row that would record the pair, or `None` if it is recorded already. Fails if
    /// there is no room for it besides those `reserved`. `state`
    /// proves that the vault is locked, so nothing can change before the caller acts on
    /// the answer.
    fn missing_row(
        &self,
        state: &State,
        sender: &AgentId,
        envelope_id: &str,
        reserved: Reserved,
    ) -> Result<Option<ReplayRow>, VaultError> {
        let sealer = self.vault.sealer();
        let entry = encode_entry(sender, envelope_id)?;
        let token = sealer.replay_token(&entry);
        let txn = self.vault.begin_read()?;
        let table = txn.open_table(REPLAY_SEEN).map_err(VaultError::storage)?;
        if let Some(sealed) = table.get(token.as_slice()).map_err(VaultError::storage)? {
            open_entry(sealer, &token, sealed.value())?;
            return Ok(None);
        }
        if state.replay.is_full_for(sender, reserved) {
            return Err(VaultError::LimitExceeded("replay entries"));
        }
        Ok(Some((token, entry)))
    }

    fn insert(&self, sender: &AgentId, envelope_id: &str) -> Result<(), VaultError> {
        let mut state = self.vault.lock()?;
        // The pair may itself be reserved, so the others are not counted against it.
        let reserved = Reserved::default();
        let Some((token, entry)) = self.missing_row(&state, sender, envelope_id, reserved)? else {
            return Ok(());
        };
        let sealed = self
            .vault
            .sealer()
            .seal(Part::Replay, REPLAY_SEEN_NAME, &token, &entry)?;
        self.vault
            .write(&mut state, |txn| put(txn, REPLAY_SEEN, &token, &sealed))?;
        state.replay.add(*sender);
        Ok(())
    }
}

fn gate_error(err: VaultError) -> GateError {
    match err {
        VaultError::LimitExceeded(_) => GateError::ReplayStoreFull,
        other => GateError::ReplayStoreFailed(other.to_string()),
    }
}

impl ReplayStore for VaultReplayStore {
    fn check(
        &self,
        sender: &AgentId,
        envelope_id: &str,
        reserved: Reserved,
    ) -> Result<ReplayVerdict, GateError> {
        let state = self.vault.lock().map_err(gate_error)?;
        let missing = self
            .missing_row(&state, sender, envelope_id, reserved)
            .map_err(gate_error)?;
        Ok(match missing {
            Some(_) => ReplayVerdict::Fresh,
            None => ReplayVerdict::Replayed,
        })
    }

    fn record(&self, sender: &AgentId, envelope_id: &str) -> Result<(), GateError> {
        self.insert(sender, envelope_id).map_err(gate_error)
    }
}
