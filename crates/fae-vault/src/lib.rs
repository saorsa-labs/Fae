//! Encrypted local vault: redb storage, XChaCha20-Poly1305 sealing, an in-RAM search
//! index, and durable envelope replay protection.
//!
//! # On disk
//!
//! | Table | Key | Value |
//! | --- | --- | --- |
//! | `meta` | `header` | clear magic, schema version and vault id, plus a sealed key check |
//! | `meta` | `manifest` | sealed row count of every other table |
//! | `meta` | `inbox_read` | sealed keyed digests of the DMs last read; absent until one is |
//! | `records` | random id | sealed label box, sealed body box |
//! | `pending_edits` | random id | sealed label box, sealed body box |
//! | `replay_seen` | keyed digest | sealed `(sender, envelope_id)` |
//!
//! The file reveals row counts, sizes and random ids, and so roughly how many DMs were
//! read, but no content, compartment, tier, recipient, envelope id or DM id.
//! Restoring an older copy of the whole file is not detectable, and also rolls back replay
//! history.
//!
//! # Taint
//!
//! Taint is derived from the type written and never cleared. Tainted text loads only
//! as [`fae_membrane::UntrustedText`]; clean text loads as [`StoredText`], which is not
//! owner input and cannot enter a trusted prompt.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod codec;
mod error;
mod file;
mod index;
mod key;
mod model;
mod replay;
mod seal;
#[cfg(test)]
mod test_util;
mod vault;

pub use error::VaultError;
pub use file::read_private_file;
pub use key::VaultKey;
pub use model::{
    EditOp, EditState, LoadedText, LoopStatus, NewEdit, NewRecord, NewText, PendingEdit, Record,
    RecordId, RecordKind, StoredText,
};
pub use replay::{VaultReplayStore, MAX_REPLAY_ENTRIES, MAX_REPLAY_ENTRIES_PER_SENDER};
pub use vault::{
    Vault, MAX_PENDING_EDITS, MAX_READ_DMS, MAX_RECORDS, MAX_SEARCH_HITS, MAX_TEXT_BYTES,
};
