use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use fae_membrane::{Compartment, DataTier};
use redb::{
    Database, DatabaseError, Durability, ReadTransaction, ReadableTable, ReadableTableMetadata,
    TableDefinition, TableError, WriteTransaction,
};
use zeroize::Zeroizing;

use crate::codec::{put_bytes, put_record_kind, Reader, RowKind, RowLabel, BAD_ENCODING};
use crate::error::VaultError;
use crate::file::{create_private, open_private, sync_parent};
use crate::index::SearchIndex;
use crate::key::VaultKey;
use crate::model::{
    EditOp, EditState, LoadedText, LoopStatus, NewEdit, NewRecord, NewText, PendingEdit, Record,
    RecordId, RecordKind,
};
use crate::replay::{open_entry, ReplayCounts, VaultReplayStore, REPLAY_SEEN_NAME};
use crate::seal::{Part, Sealer, SCHEMA_VERSION, VAULT_ID_BYTES};

/// Largest text of one record or edit.
pub const MAX_TEXT_BYTES: usize = 16 * 1024;
/// Most records one vault holds.
pub const MAX_RECORDS: u64 = 65_536;
/// Most outbox entries one vault holds.
pub const MAX_PENDING_EDITS: u64 = 4_096;
/// Most results one search returns.
pub const MAX_SEARCH_HITS: usize = 50;
/// Most DMs remembered as read. Far more than one `/inbox` lists, so the ones forgotten
/// are too old to be listed again.
pub const MAX_READ_DMS: usize = 1024;
/// Longest stored `logical_id` or failure reason of a pending edit.
const MAX_STATE_TEXT_BYTES: usize = 1024;

type Table = TableDefinition<'static, &'static [u8], &'static [u8]>;

const META_NAME: &str = "meta";
const RECORDS_NAME: &str = "records";
const PENDING_EDITS_NAME: &str = "pending_edits";
const META: Table = TableDefinition::new(META_NAME);
const RECORDS: Table = TableDefinition::new(RECORDS_NAME);
const PENDING_EDITS: Table = TableDefinition::new(PENDING_EDITS_NAME);
pub(crate) const REPLAY_SEEN: Table = TableDefinition::new(REPLAY_SEEN_NAME);

const HEADER_KEY: &[u8] = b"header";
const MANIFEST_KEY: &[u8] = b"manifest";
/// Optional, and not covered by the manifest, so vaults with and without it open in every
/// version. Losing it only makes read messages count as unread.
const READ_DMS_KEY: &[u8] = b"inbox_read";
const MAGIC: &[u8; 8] = b"FAEVAULT";
const KEY_CHECK: &[u8] = b"fae.vault.key-check.v1";
/// The vault is small and mostly served from the index, so redb's 1 GiB default
/// cache would be waste.
const CACHE_BYTES: usize = 8 * 1024 * 1024;

pub(crate) struct State {
    index: SearchIndex,
    pub(crate) replay: ReplayCounts,
    next_seq: u64,
    poisoned: bool,
}

struct Inner {
    db: Database,
    sealer: Sealer,
    state: Mutex<State>,
}

/// Handle to an open encrypted vault. Clones share the same vault.
#[derive(Clone)]
pub struct Vault {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Vault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Vault")
    }
}

impl Vault {
    /// Create a new vault, failing if anything exists at `path`.
    pub fn create(path: &Path, key: &VaultKey) -> Result<Self, VaultError> {
        let db = open_database(create_private(path)?)?;
        let mut vault_id = [0u8; VAULT_ID_BYTES];
        getrandom::fill(&mut vault_id).map_err(|_| VaultError::RngFailure)?;
        let sealer = Sealer::new(key, vault_id);

        let mut header = Vec::with_capacity(128);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&SCHEMA_VERSION.to_be_bytes());
        header.extend_from_slice(&vault_id);
        header.extend_from_slice(&sealer.seal(Part::KeyCheck, META_NAME, HEADER_KEY, KEY_CHECK)?);

        let vault = Self::assemble(db, sealer, State::empty());
        let mut state = vault.lock()?;
        vault.write(&mut state, |txn| {
            for table in [RECORDS, PENDING_EDITS, REPLAY_SEEN] {
                txn.open_table(table).map_err(VaultError::storage)?;
            }
            put(txn, META, HEADER_KEY, &header)
        })?;
        drop(state);
        sync_parent(path)?;
        Ok(vault)
    }

    /// Open an existing vault, never creating one.
    ///
    /// Checks the key, decrypts every row, compares row counts with the sealed
    /// manifest, and rebuilds the search index. Any failure fails the whole open.
    pub fn open(path: &Path, key: &VaultKey) -> Result<Self, VaultError> {
        let file = open_private(path, true)?;
        // redb would silently initialise an empty file.
        if file.metadata().map_err(|e| VaultError::io(&e))?.len() == 0 {
            return Err(VaultError::NotInitialised);
        }
        let db = open_database(file)?;
        let txn = db.begin_read().map_err(VaultError::storage)?;
        let meta = match txn.open_table(META) {
            Ok(table) => table,
            Err(TableError::TableDoesNotExist(_)) => return Err(VaultError::NotInitialised),
            Err(e) => return Err(VaultError::storage(e)),
        };

        let header = meta
            .get(HEADER_KEY)
            .map_err(VaultError::storage)?
            .ok_or(VaultError::NotInitialised)?;
        let mut r = Reader::new(header.value());
        if r.array::<8>()? != *MAGIC {
            return Err(VaultError::NotInitialised);
        }
        let version = r.u16()?;
        if version != SCHEMA_VERSION {
            return Err(VaultError::UnsupportedSchemaVersion(version));
        }
        let sealer = Sealer::new(key, r.array()?);
        let check = &header.value()[MAGIC.len() + 2 + VAULT_ID_BYTES..];
        if *sealer.unseal(Part::KeyCheck, META_NAME, HEADER_KEY, check)? != KEY_CHECK {
            return Err(VaultError::WrongKeyOrCorrupt);
        }

        let manifest = meta
            .get(MANIFEST_KEY)
            .map_err(VaultError::storage)?
            .ok_or(VaultError::Corrupt("missing manifest"))?;
        let manifest = sealer.unseal(Part::Manifest, META_NAME, MANIFEST_KEY, manifest.value())?;

        let mut state = State::empty();
        let records = for_each_row(&txn, RECORDS, |id, row| {
            let record = open_record(&sealer, id, row)?;
            state.index_record(&record)
        })?;
        let edits = for_each_row(&txn, PENDING_EDITS, |id, row| {
            let edit = open_edit(&sealer, id, row)?;
            state.next_seq = state.next_seq.max(edit.seq.saturating_add(1));
            Ok(())
        })?;
        let replay = for_each_row(&txn, REPLAY_SEEN, |token, row| {
            state.replay.add(open_entry(&sealer, token, row)?);
            Ok(())
        })?;
        if *manifest != encode_manifest([records, edits, replay]) {
            return Err(VaultError::Corrupt("rows are missing or were added"));
        }
        drop((header, meta, txn));
        Ok(Self::assemble(db, sealer, state))
    }

    fn assemble(db: Database, sealer: Sealer, state: State) -> Self {
        Self {
            inner: Arc::new(Inner {
                db,
                sealer,
                state: Mutex::new(state),
            }),
        }
    }

    /// Durable replay store sharing this vault, for `AuditLog::with_replay_store`.
    pub fn replay_store(&self) -> VaultReplayStore {
        VaultReplayStore::new(self.clone())
    }

    // ── Records ─────────────────────────────────────────────────────────────────

    pub fn insert_record(&self, new: NewRecord) -> Result<(), VaultError> {
        check_text(&new.text)?;
        let mut state = self.lock()?;
        let label = RowLabel {
            label: new.label,
            kind: RowKind::Record(new.kind),
            tainted: new.text.is_tainted(),
            revision: 1,
            created_ms: new.now_ms,
            updated_ms: new.now_ms,
        };
        let key = new.id.as_bytes();
        let row = self
            .sealer()
            .seal_row(RECORDS_NAME, key, &label, new.text.as_bytes())?;
        self.write(&mut state, |txn| {
            let mut table = txn.open_table(RECORDS).map_err(VaultError::storage)?;
            if table.len().map_err(VaultError::storage)? >= MAX_RECORDS {
                return Err(VaultError::LimitExceeded("records"));
            }
            insert_new(&mut table, key, &row)
        })?;
        state.index_text(new.id, &label, new.text.as_bytes())
    }

    /// Load one record by id, including `T0Secret` ones.
    pub fn get_record(&self, id: &RecordId) -> Result<Option<Record>, VaultError> {
        let _state = self.lock()?;
        self.load_record(id)
    }

    /// Replace a record's text and return its new revision.
    ///
    /// Taint is sticky: a tainted record stays tainted whatever is written to it.
    pub fn update_record(
        &self,
        id: &RecordId,
        expected_revision: u64,
        text: NewText,
        now_ms: u64,
    ) -> Result<u64, VaultError> {
        check_text(&text)?;
        self.rewrite_record(id, expected_revision, now_ms, |label, body| {
            label.tainted |= text.is_tainted();
            *body = Zeroizing::new(text.as_bytes().to_vec());
            Ok(())
        })
    }

    /// Change the status of an open loop and return its new revision.
    pub fn set_loop_status(
        &self,
        id: &RecordId,
        expected_revision: u64,
        status: LoopStatus,
        now_ms: u64,
    ) -> Result<u64, VaultError> {
        self.rewrite_record(id, expected_revision, now_ms, |label, _| match label.kind {
            RowKind::Record(RecordKind::OpenLoop(_)) => {
                label.kind = RowKind::Record(RecordKind::OpenLoop(status));
                Ok(())
            }
            _ => Err(VaultError::NotAnOpenLoop),
        })
    }

    pub fn delete_record(&self, id: &RecordId, expected_revision: u64) -> Result<(), VaultError> {
        let mut state = self.lock()?;
        let record = self.load_record(id)?.ok_or(VaultError::NoSuchRecord)?;
        check_revision(record.revision, expected_revision)?;
        self.write(&mut state, |txn| remove(txn, RECORDS, id))?;
        state.index.remove(id);
        Ok(())
    }

    /// Loops in `scope` that are still open, oldest first. `T0Secret` loops are left
    /// out, as in [`Self::search`]; see [`Self::list_secret_open_loops`].
    pub fn list_open_loops(&self, scope: &Compartment) -> Result<Vec<Record>, VaultError> {
        self.open_loops(|record| may_list(record, scope))
    }

    /// The ids of the `T0Secret` loops in `scope` that are still open, oldest first. With
    /// them the owner can close or delete a loop whose text is never listed.
    pub fn list_secret_open_loops(&self, scope: &Compartment) -> Result<Vec<RecordId>, VaultError> {
        let loops = self.open_loops(|record| {
            record.label.tier == DataTier::T0Secret && record.label.compartment == *scope
        })?;
        Ok(loops.iter().map(|record| record.id).collect())
    }

    fn open_loops(&self, listed: impl Fn(&Record) -> bool) -> Result<Vec<Record>, VaultError> {
        let _state = self.lock()?;
        let mut loops = Vec::new();
        for_each_row(&self.begin_read()?, RECORDS, |id, row| {
            let record = open_record(self.sealer(), id, row)?;
            if record.kind == RecordKind::OpenLoop(LoopStatus::Open) && listed(&record) {
                loops.push(record);
            }
            Ok(())
        })?;
        loops.sort_by_key(|r| (r.created_ms, r.id));
        Ok(loops)
    }

    /// Case-insensitive search within one compartment. Every query term must occur.
    ///
    /// Never returns `T0Secret` records: they are not indexed, and are checked again
    /// before returning. `limit` is capped at [`MAX_SEARCH_HITS`].
    pub fn search(
        &self,
        scope: &Compartment,
        query: &str,
        limit: usize,
    ) -> Result<Vec<Record>, VaultError> {
        let state = self.lock()?;
        let mut hits = Vec::new();
        for id in state.index.search(scope, query) {
            if hits.len() >= limit.min(MAX_SEARCH_HITS) {
                break;
            }
            let record = self
                .load_record(&id)?
                .ok_or(VaultError::Corrupt("indexed record is missing"))?;
            if may_list(&record, scope) {
                hits.push(record);
            }
        }
        Ok(hits)
    }

    // ── Pending edit outbox ─────────────────────────────────────────────────────

    /// Queue an edit made while offline. An edit to a tainted record is tainted.
    pub fn enqueue_edit(&self, new: NewEdit) -> Result<RecordId, VaultError> {
        if let Some(text) = new.op.text() {
            check_text(text)?;
        }
        let mut state = self.lock()?;
        let id = RecordId::random()?;
        let mut tainted = new.op.text().is_some_and(NewText::is_tainted);
        if let EditOp::Replace { target, .. } | EditOp::Delete { target, .. } = &new.op {
            tainted |= self
                .load_record(target)?
                .is_some_and(|r| r.text.is_tainted());
        }
        let seq = state.next_seq;
        let label = RowLabel {
            label: new.label,
            kind: RowKind::Edit(EditState::Pending),
            tainted,
            revision: 1,
            created_ms: new.now_ms,
            updated_ms: new.now_ms,
        };
        let body = encode_edit(seq, &new.op, NewText::as_bytes)?;
        let row = self
            .sealer()
            .seal_row(PENDING_EDITS_NAME, id.as_bytes(), &label, &body)?;
        self.write(&mut state, |txn| {
            let mut table = txn.open_table(PENDING_EDITS).map_err(VaultError::storage)?;
            if table.len().map_err(VaultError::storage)? >= MAX_PENDING_EDITS {
                return Err(VaultError::LimitExceeded("pending edits"));
            }
            insert_new(&mut table, id.as_bytes(), &row)
        })?;
        state.next_seq = seq.saturating_add(1);
        Ok(id)
    }

    pub fn get_edit(&self, id: &RecordId) -> Result<Option<PendingEdit>, VaultError> {
        let _state = self.lock()?;
        self.load_edit(id)
    }

    /// Every outbox entry in queue order, whatever its state.
    pub fn list_edits(&self) -> Result<Vec<PendingEdit>, VaultError> {
        let _state = self.lock()?;
        let mut edits = Vec::new();
        for_each_row(&self.begin_read()?, PENDING_EDITS, |id, row| {
            edits.push(open_edit(self.sealer(), id, row)?);
            Ok(())
        })?;
        edits.sort_by_key(|e| e.seq);
        Ok(edits)
    }

    /// Entries that may be submitted now, in queue order. Excludes `Submitted`
    /// entries, whose outcome is unknown, and `Failed` ones.
    pub fn list_submittable_edits(&self) -> Result<Vec<PendingEdit>, VaultError> {
        let mut edits = self.list_edits()?;
        edits.retain(|e| e.state == EditState::Pending);
        Ok(edits)
    }

    /// `Pending` to `Submitted`. Call this before handing the edit to a transport, so a
    /// crash in between cannot cause a second submission.
    pub fn mark_edit_submitted(
        &self,
        id: &RecordId,
        logical_id: &str,
        now_ms: u64,
    ) -> Result<(), VaultError> {
        let next = EditState::Submitted {
            logical_id: logical_id.to_owned(),
        };
        self.change_edit_state(id, next, now_ms, |s| matches!(s, EditState::Pending))
    }

    /// `Pending` or `Submitted` to `Failed`, once the edit is known not to have applied.
    pub fn mark_edit_failed(
        &self,
        id: &RecordId,
        reason: &str,
        now_ms: u64,
    ) -> Result<(), VaultError> {
        let next = EditState::Failed {
            reason: reason.to_owned(),
        };
        self.change_edit_state(id, next, now_ms, |s| !matches!(s, EditState::Failed { .. }))
    }

    /// `Failed` back to `Pending`, on an explicit owner decision.
    pub fn retry_failed_edit(&self, id: &RecordId, now_ms: u64) -> Result<(), VaultError> {
        self.change_edit_state(id, EditState::Pending, now_ms, |s| {
            matches!(s, EditState::Failed { .. })
        })
    }

    /// Remove an entry that was applied or abandoned.
    pub fn remove_edit(&self, id: &RecordId) -> Result<(), VaultError> {
        let mut state = self.lock()?;
        self.write(&mut state, |txn| remove(txn, PENDING_EDITS, id))
    }

    // ── Read DMs ────────────────────────────────────────────────────────────────

    /// Those of `dm_ids` that were marked as read and not forgotten since.
    pub fn read_dms(&self, dm_ids: &[[u8; 32]]) -> Result<HashSet<[u8; 32]>, VaultError> {
        if dm_ids.is_empty() {
            return Ok(HashSet::new());
        }
        let _state = self.lock()?;
        let read: HashSet<[u8; 32]> = self.load_read_tokens()?.into_iter().collect();
        Ok(dm_ids
            .iter()
            .filter(|id| read.contains(&self.sealer().read_token(id)))
            .copied()
            .collect())
    }

    /// Remember that these DMs were read, oldest first. Only the newest [`MAX_READ_DMS`]
    /// are kept. A damaged list is replaced.
    pub fn mark_dms_read(&self, dm_ids: &[[u8; 32]]) -> Result<(), VaultError> {
        if dm_ids.is_empty() {
            return Ok(());
        }
        let mut state = self.lock()?;
        let mut tokens = match self.load_read_tokens() {
            Err(e) if e.is_corrupt() => Vec::new(),
            other => other?,
        };
        let mut known: HashSet<[u8; 32]> = tokens.iter().copied().collect();
        let before = tokens.len();
        tokens.extend(
            dm_ids
                .iter()
                .map(|id| self.sealer().read_token(id))
                .filter(|token| known.insert(*token)),
        );
        if tokens.len() == before {
            return Ok(());
        }
        let newest = &tokens[tokens.len().saturating_sub(MAX_READ_DMS)..];
        let sealed = self.sealer().seal(
            Part::ReadDms,
            META_NAME,
            READ_DMS_KEY,
            newest.as_flattened(),
        )?;
        self.write(&mut state, |txn| put(txn, META, READ_DMS_KEY, &sealed))
    }

    /// Digests of the DMs marked as read, oldest first.
    fn load_read_tokens(&self) -> Result<Vec<[u8; 32]>, VaultError> {
        let meta = self
            .begin_read()?
            .open_table(META)
            .map_err(VaultError::storage)?;
        let Some(sealed) = meta.get(READ_DMS_KEY).map_err(VaultError::storage)? else {
            return Ok(Vec::new());
        };
        let tokens =
            self.sealer()
                .unseal(Part::ReadDms, META_NAME, READ_DMS_KEY, sealed.value())?;
        let mut r = Reader::new(&tokens);
        let tokens = (0..tokens.len() / 32)
            .map(|_| r.array())
            .collect::<Result<_, _>>()?;
        r.finish()?;
        Ok(tokens)
    }

    // ── Internals ───────────────────────────────────────────────────────────────

    pub(crate) fn sealer(&self) -> &Sealer {
        &self.inner.sealer
    }

    /// Lock the vault. Every operation holds this lock, so reads always see the same
    /// data as the index.
    pub(crate) fn lock(&self) -> Result<MutexGuard<'_, State>, VaultError> {
        let state = self.inner.state.lock().map_err(|_| VaultError::Poisoned)?;
        if state.poisoned {
            return Err(VaultError::Poisoned);
        }
        Ok(state)
    }

    pub(crate) fn begin_read(&self) -> Result<ReadTransaction, VaultError> {
        self.inner.db.begin_read().map_err(VaultError::storage)
    }

    /// Run `change` in one durable transaction and reseal the manifest with it.
    ///
    /// If `change` fails nothing is written. If the commit fails, what reached the disk
    /// is uncertain, so the vault refuses all further use until reopened.
    pub(crate) fn write(
        &self,
        state: &mut State,
        change: impl FnOnce(&WriteTransaction) -> Result<(), VaultError>,
    ) -> Result<(), VaultError> {
        let mut txn = self.inner.db.begin_write().map_err(VaultError::storage)?;
        txn.set_durability(Durability::Immediate);
        change(&txn)?;
        let mut counts = [0u64; 3];
        for (count, table) in counts.iter_mut().zip([RECORDS, PENDING_EDITS, REPLAY_SEEN]) {
            let table = txn.open_table(table).map_err(VaultError::storage)?;
            *count = table.len().map_err(VaultError::storage)?;
        }
        let manifest = self.sealer().seal(
            Part::Manifest,
            META_NAME,
            MANIFEST_KEY,
            &encode_manifest(counts),
        )?;
        put(&txn, META, MANIFEST_KEY, &manifest)?;
        txn.commit().map_err(|e| {
            state.poisoned = true;
            VaultError::storage(e)
        })
    }

    fn load_record(&self, id: &RecordId) -> Result<Option<Record>, VaultError> {
        self.load(RECORDS, id, open_record)
    }

    fn load_edit(&self, id: &RecordId) -> Result<Option<PendingEdit>, VaultError> {
        self.load(PENDING_EDITS, id, open_edit)
    }

    fn load<T>(
        &self,
        table: Table,
        id: &RecordId,
        open: impl FnOnce(&Sealer, &[u8], &[u8]) -> Result<T, VaultError>,
    ) -> Result<Option<T>, VaultError> {
        let table = self
            .begin_read()?
            .open_table(table)
            .map_err(VaultError::storage)?;
        let row = table
            .get(id.as_bytes().as_slice())
            .map_err(VaultError::storage)?;
        row.map(|row| open(self.sealer(), id.as_bytes(), row.value()))
            .transpose()
    }

    fn rewrite_record(
        &self,
        id: &RecordId,
        expected_revision: u64,
        now_ms: u64,
        change: impl FnOnce(&mut RowLabel, &mut Zeroizing<Vec<u8>>) -> Result<(), VaultError>,
    ) -> Result<u64, VaultError> {
        let mut state = self.lock()?;
        let record = self.load_record(id)?.ok_or(VaultError::NoSuchRecord)?;
        check_revision(record.revision, expected_revision)?;
        let mut body = Zeroizing::new(record.text.as_bytes().to_vec());
        let mut label = RowLabel {
            label: record.label,
            kind: RowKind::Record(record.kind),
            tainted: record.text.is_tainted(),
            revision: record.revision.saturating_add(1),
            created_ms: record.created_ms,
            updated_ms: now_ms,
        };
        change(&mut label, &mut body)?;
        let row = self
            .sealer()
            .seal_row(RECORDS_NAME, id.as_bytes(), &label, &body)?;
        self.write(&mut state, |txn| put(txn, RECORDS, id.as_bytes(), &row))?;
        state.index_text(*id, &label, &body)?;
        Ok(label.revision)
    }

    fn change_edit_state(
        &self,
        id: &RecordId,
        next: EditState,
        now_ms: u64,
        allowed_from: impl FnOnce(&EditState) -> bool,
    ) -> Result<(), VaultError> {
        if let EditState::Submitted { logical_id: text } | EditState::Failed { reason: text } =
            &next
        {
            if text.len() > MAX_STATE_TEXT_BYTES {
                return Err(VaultError::LimitExceeded("edit state text"));
            }
        }
        let mut state = self.lock()?;
        let (mut label, body) = self
            .load(PENDING_EDITS, id, |sealer, key, row| {
                sealer.unseal_row(PENDING_EDITS_NAME, key, row)
            })?
            .ok_or(VaultError::NoSuchRecord)?;
        match &label.kind {
            RowKind::Edit(current) if allowed_from(current) => {}
            RowKind::Edit(_) => return Err(VaultError::InvalidTransition),
            RowKind::Record(_) => return Err(BAD_ENCODING),
        }
        label.kind = RowKind::Edit(next);
        label.revision = label.revision.saturating_add(1);
        label.updated_ms = now_ms;
        let row = self
            .sealer()
            .seal_row(PENDING_EDITS_NAME, id.as_bytes(), &label, &body)?;
        self.write(&mut state, |txn| {
            put(txn, PENDING_EDITS, id.as_bytes(), &row)
        })
    }
}

impl State {
    fn empty() -> Self {
        Self {
            index: SearchIndex::default(),
            replay: ReplayCounts::default(),
            next_seq: 1,
            poisoned: false,
        }
    }

    fn index_record(&mut self, record: &Record) -> Result<(), VaultError> {
        let text = std::str::from_utf8(record.text.as_bytes()).map_err(|_| BAD_ENCODING)?;
        self.index
            .put(record.id, &record.label, record.updated_ms, text);
        Ok(())
    }

    fn index_text(
        &mut self,
        id: RecordId,
        label: &RowLabel,
        text: &[u8],
    ) -> Result<(), VaultError> {
        let text = std::str::from_utf8(text).map_err(|_| BAD_ENCODING)?;
        self.index.put(id, &label.label, label.updated_ms, text);
        Ok(())
    }
}

/// Build the database on an already opened and checked descriptor, so redb never
/// resolves the path itself. redb also takes an exclusive lock on it.
fn open_database(file: std::fs::File) -> Result<Database, VaultError> {
    Database::builder()
        .set_cache_size(CACHE_BYTES)
        // The only format redb 3 and later can open.
        .create_with_file_format_v3(true)
        .create_file(file)
        .map_err(|e| match e {
            DatabaseError::DatabaseAlreadyOpen => VaultError::Locked,
            other => VaultError::storage(other),
        })
}

fn may_list(record: &Record, scope: &Compartment) -> bool {
    record.label.tier != DataTier::T0Secret && record.label.compartment == *scope
}

fn check_text(text: &NewText) -> Result<(), VaultError> {
    if text.as_bytes().len() > MAX_TEXT_BYTES {
        return Err(VaultError::LimitExceeded("text size"));
    }
    Ok(())
}

fn check_revision(current: u64, expected: u64) -> Result<(), VaultError> {
    if current == expected {
        Ok(())
    } else {
        Err(VaultError::RevisionConflict { current })
    }
}

pub(crate) fn put(
    txn: &WriteTransaction,
    table: Table,
    key: &[u8],
    value: &[u8],
) -> Result<(), VaultError> {
    let mut table = txn.open_table(table).map_err(VaultError::storage)?;
    table.insert(key, value).map_err(VaultError::storage)?;
    Ok(())
}

fn insert_new(
    table: &mut redb::Table<'_, &'static [u8], &'static [u8]>,
    key: &[u8],
    value: &[u8],
) -> Result<(), VaultError> {
    if table
        .insert(key, value)
        .map_err(VaultError::storage)?
        .is_some()
    {
        return Err(VaultError::AlreadyExists);
    }
    Ok(())
}

fn remove(txn: &WriteTransaction, table: Table, id: &RecordId) -> Result<(), VaultError> {
    let mut table = txn.open_table(table).map_err(VaultError::storage)?;
    let removed = table
        .remove(id.as_bytes().as_slice())
        .map_err(VaultError::storage)?;
    if removed.is_none() {
        return Err(VaultError::NoSuchRecord);
    }
    Ok(())
}

/// Visit every row of `table` and return how many there were.
fn for_each_row(
    txn: &ReadTransaction,
    table: Table,
    mut visit: impl FnMut(&[u8], &[u8]) -> Result<(), VaultError>,
) -> Result<u64, VaultError> {
    let table = match txn.open_table(table) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Err(VaultError::Corrupt("missing table")),
        Err(e) => return Err(VaultError::storage(e)),
    };
    let mut count = 0;
    for row in table.iter().map_err(VaultError::storage)? {
        let (key, value) = row.map_err(VaultError::storage)?;
        visit(key.value(), value.value())?;
        count += 1;
    }
    Ok(count)
}

fn encode_manifest(counts: [u64; 3]) -> Vec<u8> {
    counts.iter().flat_map(|c| c.to_be_bytes()).collect()
}

fn parse_id(key: &[u8]) -> Result<RecordId, VaultError> {
    key.try_into()
        .map(RecordId::from_bytes)
        .map_err(|_| BAD_ENCODING)
}

fn into_text(bytes: &[u8]) -> Result<Zeroizing<String>, VaultError> {
    std::str::from_utf8(bytes)
        .map(|s| Zeroizing::new(s.to_owned()))
        .map_err(|_| BAD_ENCODING)
}

fn open_record(sealer: &Sealer, key: &[u8], row: &[u8]) -> Result<Record, VaultError> {
    let (row, body) = sealer.unseal_row(RECORDS_NAME, key, row)?;
    let RowKind::Record(kind) = row.kind else {
        return Err(BAD_ENCODING);
    };
    Ok(Record {
        id: parse_id(key)?,
        kind,
        label: row.label,
        text: LoadedText::new(into_text(&body)?, row.tainted),
        revision: row.revision,
        created_ms: row.created_ms,
        updated_ms: row.updated_ms,
    })
}

fn encode_edit<T>(
    seq: u64,
    op: &EditOp<T>,
    text_bytes: impl Fn(&T) -> &[u8],
) -> Result<Zeroizing<Vec<u8>>, VaultError> {
    let text_len = op.text().map_or(0, |t| text_bytes(t).len());
    // Reserved up front so plaintext is never left behind by a reallocation.
    let mut out = Zeroizing::new(Vec::with_capacity(64 + text_len));
    out.extend_from_slice(&seq.to_be_bytes());
    match op {
        EditOp::Create { kind, .. } => {
            out.push(1);
            put_record_kind(&mut out, *kind);
        }
        EditOp::Replace {
            target,
            base_revision,
            ..
        } => {
            out.push(2);
            out.extend_from_slice(target.as_bytes());
            out.extend_from_slice(&base_revision.to_be_bytes());
        }
        EditOp::Delete {
            target,
            base_revision,
        } => {
            out.push(3);
            out.extend_from_slice(target.as_bytes());
            out.extend_from_slice(&base_revision.to_be_bytes());
        }
    }
    if let Some(text) = op.text() {
        put_bytes(&mut out, text_bytes(text))?;
    }
    Ok(out)
}

fn open_edit(sealer: &Sealer, key: &[u8], row: &[u8]) -> Result<PendingEdit, VaultError> {
    let (row, body) = sealer.unseal_row(PENDING_EDITS_NAME, key, row)?;
    let RowKind::Edit(state) = row.kind else {
        return Err(BAD_ENCODING);
    };
    let mut r = Reader::new(&body);
    let text = |r: &mut Reader<'_>| -> Result<LoadedText, VaultError> {
        Ok(LoadedText::new(into_text(r.bytes()?)?, row.tainted))
    };
    let seq = r.u64()?;
    let op = match r.u8()? {
        1 => EditOp::Create {
            kind: r.record_kind()?,
            text: text(&mut r)?,
        },
        2 => EditOp::Replace {
            target: r.record_id()?,
            base_revision: r.u64()?,
            text: text(&mut r)?,
        },
        3 => EditOp::Delete {
            target: r.record_id()?,
            base_revision: r.u64()?,
        },
        _ => return Err(BAD_ENCODING),
    };
    r.finish()?;
    Ok(PendingEdit {
        id: parse_id(key)?,
        seq,
        label: row.label,
        op,
        state,
        created_ms: row.created_ms,
        updated_ms: row.updated_ms,
    })
}

#[cfg(test)]
#[path = "vault_tests.rs"]
mod tests;
