use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use fae_membrane::AgentId;
use serde::{Deserialize, Serialize};

use crate::clock::{Clock, SystemClock};
use crate::error::GateError;
use crate::matrix::Effect;
use crate::replay::{InMemoryReplayStore, ReplayStore, ReplayVerdict, Reserved};

/// Longest audit line accepted when reading a log back. Real records stay far below
/// this; the cap only bounds memory on a damaged file.
const MAX_AUDIT_LINE_BYTES: usize = 1024 * 1024;

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const UNIX_O_NOFOLLOW: Option<i32> = Some(0x0100);

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64"
    )
))]
const UNIX_O_NOFOLLOW: Option<i32> = Some(0o400_000);

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc64",
        target_arch = "powerpc"
    )
))]
const UNIX_O_NOFOLLOW: Option<i32> = Some(0o100_000);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64",
                target_arch = "powerpc"
            )
        )
    ))
))]
const UNIX_O_NOFOLLOW: Option<i32> = None;

/// `O_NONBLOCK`, so opening a FIFO swapped in after the `lstat` check cannot hang.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const UNIX_O_NONBLOCK: Option<i32> = Some(0x0004);

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc64",
        target_arch = "powerpc"
    )
))]
const UNIX_O_NONBLOCK: Option<i32> = Some(0o4000);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64",
                target_arch = "powerpc"
            )
        )
    ))
))]
const UNIX_O_NONBLOCK: Option<i32> = None;

/// Flags added to every Unix open: never follow a symlink, never block on a FIFO.
#[cfg(unix)]
fn unix_open_flags() -> i32 {
    UNIX_O_NOFOLLOW.unwrap_or(0) | UNIX_O_NONBLOCK.unwrap_or(0)
}

/// Settlement outcome for an authorised mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Committed,
    Failed,
    Unknown,
}

/// Pre-image recorded before a mutation executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "sha256", rename_all = "snake_case")]
pub enum PreImage {
    ExternalNoPriorState,
    Sha256([u8; 32]),
}

/// Receipt returned after settling an authorised action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationReceipt {
    pub capsule_digest_hex: String,
    pub logical_id: String,
    pub pre_image: PreImage,
    pub outcome: Outcome,
    pub intent_wall_ms: u64,
    pub settled_wall_ms: u64,
}

/// Structured audit record persisted as a single JSONL line.
/// Never carries raw message body text or secrets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AuditRecord {
    Intent {
        logical_id: String,
        capsule_digest_hex: String,
        pre_image: PreImage,
        wall_ms: u64,
        /// DM recipient, needed to query receipts after a restart. Absent in logs
        /// written before this field existed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        recipient: Option<AgentId>,
    },
    Settlement {
        logical_id: String,
        capsule_digest_hex: String,
        outcome: Outcome,
        wall_ms: u64,
    },
    PendingDeclined {
        pending_id: String,
        wall_ms: u64,
    },
    CapsuleRejected {
        reason: String,
        wall_ms: u64,
    },
    EnvelopeAccepted {
        envelope_id: String,
        sender_hex: String,
    },
    EnvelopeRejected {
        envelope_id: String,
        sender_hex: String,
        reason: String,
    },
    /// A local vault write, or a deletion, is about to be attempted.
    LocalWriteStarted {
        op: LocalWriteOp,
        record_id: String,
        wall_ms: u64,
    },
    /// The matching attempt finished.
    LocalWriteSettled {
        op: LocalWriteOp,
        record_id: String,
        ok: bool,
        wall_ms: u64,
    },
    /// An interrupted final line was removed when the log was reopened.
    TornTailRecovered {
        discarded_bytes: u64,
        wall_ms: u64,
    },
}

/// Kind of audited, local-only write. A log that has one of the later kinds is refused by
/// versions of Fae that do not know it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalWriteOp {
    /// Store a note.
    Remember,
    /// Store an open loop.
    OpenLoop,
    /// Mark an open loop as done.
    ResolveLoop,
    /// Mark an open loop as cancelled.
    CancelLoop,
    /// Delete a note or an open loop.
    Forget,
}

impl LocalWriteOp {
    /// Like that of an `Action`, the effect follows from the kind and is never chosen by the
    /// caller. What cannot be undone needs the owner's approval, see
    /// [`Gate::delete_approved`](crate::Gate::delete_approved).
    pub const fn effect(self) -> Effect {
        match self {
            Self::Remember | Self::OpenLoop | Self::ResolveLoop | Self::CancelLoop => Effect::Draft,
            Self::Forget => Effect::IrreversibleCommit,
        }
    }
}

/// What reopening an audit log did to an unterminated final line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailRepair {
    /// The log ended cleanly.
    None,
    /// The final record was complete and only lacked its newline.
    NewlineAppended,
    /// The final line was not a valid record and was removed.
    Truncated { discarded_bytes: u64 },
}

/// Reconciled state of one authorised send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntentState {
    pub(crate) capsule_digest_hex: String,
    pub(crate) recipient: Option<AgentId>,
    pub(crate) outcome: Outcome,
}

impl IntentState {
    /// Recorded recipient, or `None` for an intent logged before recipients were.
    pub fn recipient(&self) -> Option<AgentId> {
        self.recipient
    }

    pub fn outcome(&self) -> Outcome {
        self.outcome
    }

    /// Mirror a settlement that was recorded in the audit log. As in the log, a
    /// terminal outcome is never overwritten.
    pub fn settle(&mut self, outcome: Outcome) {
        if self.outcome == Outcome::Unknown {
            self.outcome = outcome;
        }
    }
}

/// Result of [`AuditLog::open_file_and_reconcile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reconciliation {
    /// Every logged intent by `logical_id`.
    pub intents: BTreeMap<String, IntentState>,
    pub tail: TailRepair,
}

impl Reconciliation {
    /// Intents whose outcome is still unknown.
    pub fn unknown(&self) -> impl Iterator<Item = (&str, &IntentState)> {
        self.intents
            .iter()
            .filter(|(_, state)| state.outcome == Outcome::Unknown)
            .map(|(id, state)| (id.as_str(), state))
    }
}

/// Truncate and sanitize untrusted/attacker-supplied IDs before writing to audit logs.
pub(crate) fn sanitize_audit_id(raw: &str) -> String {
    raw.chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_graphic() && c != '"' && c != '\\' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Sink trait for persisting serialized JSONL audit lines.
pub trait AuditSink: Send {
    fn append_line(&mut self, line: &[u8]) -> Result<(), GateError>;
}

/// Durable append-only JSONL file sink with `0600` Unix permissions, symlink
/// rejection, single-open TOCTOU-free setup, `sync_data()`, and write-failure
/// poisoning so torn lines are never appended to.
pub struct FileAuditSink {
    file: File,
    poisoned: bool,
}

impl FileAuditSink {
    /// Open or create the audit log with `0600` permissions on Unix, rejecting
    /// symlinks, FIFOs, and other non-regular files in a single open, and repairing
    /// an unterminated final line left by an interrupted write.
    ///
    /// Earlier lines are not validated here; use
    /// [`AuditLog::open_file_and_reconcile`] for that.
    pub fn open(path: &Path) -> Result<Self, GateError> {
        Self::open_scanned(path, |_| Ok(())).map(|(sink, _)| sink)
    }

    /// Open the log and pass every complete line to `on_line`, plus the final
    /// unterminated line if it is a valid record. The file is modified only after
    /// every call succeeds.
    fn open_scanned(
        path: &Path,
        mut on_line: impl FnMut(&[u8]) -> Result<(), GateError>,
    ) -> Result<(Self, TailRepair), GateError> {
        let existed_before = match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(GateError::AuditIo(
                        "refusing to open symlink as audit log".to_owned(),
                    ));
                }
                if !meta.file_type().is_file() {
                    return Err(not_regular());
                }
                true
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(audit_io(&e)),
        };

        let file = open_regular(path)?;
        if !existed_before {
            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }

        let (complete_len, fragment) = scan_lines(&file, &mut on_line)?;
        let mut sink = Self {
            file,
            poisoned: false,
        };
        let tail = if fragment.is_empty() {
            TailRepair::None
        } else if serde_json::from_slice::<AuditRecord>(&fragment).is_ok() {
            on_line(&fragment)?;
            // Opened with O_APPEND, so this lands at EOF.
            sink.file
                .write_all(b"\n")
                .and_then(|()| sink.file.sync_data())
                .map_err(|e| audit_io(&e))?;
            TailRepair::NewlineAppended
        } else {
            // `append_line` never reported success for this line, so nothing was
            // done on the strength of it. It must be removed rather than closed with
            // a newline: later appends would leave it mid-file, where it is corruption.
            let discarded_bytes = fragment.len() as u64;
            sink.file
                .set_len(complete_len)
                .and_then(|()| sink.file.sync_data())
                .map_err(|e| audit_io(&e))?;
            let note = AuditRecord::TornTailRecovered {
                discarded_bytes,
                wall_ms: SystemClock::new().now().wall_ms,
            };
            let line = serde_json::to_vec(&note).map_err(|e| GateError::from_serde_json(&e))?;
            sink.append_line(&line)?;
            TailRepair::Truncated { discarded_bytes }
        };
        Ok((sink, tail))
    }

    #[cfg(test)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[cfg(test)]
    pub(crate) fn from_file_for_test(file: File) -> Self {
        Self {
            file,
            poisoned: false,
        }
    }
}

fn audit_io(err: &std::io::Error) -> GateError {
    GateError::AuditIo(err.to_string())
}

fn not_regular() -> GateError {
    GateError::AuditIo("audit log path is not a regular file".to_owned())
}

/// Open and validate through one descriptor. Safe even if `path` was swapped for a
/// symlink or FIFO after an earlier check.
fn open_regular(path: &Path) -> Result<File, GateError> {
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(unix_open_flags());
    }
    let file = opts.open(path).map_err(|e| audit_io(&e))?;
    let meta = file.metadata().map_err(|e| audit_io(&e))?;
    if !meta.is_file() {
        return Err(not_regular());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|e| audit_io(&e))?;
    }
    Ok(file)
}

/// Read `file` from the start, passing each newline-terminated line to `on_line`.
/// Returns the byte length of those lines and any unterminated remainder.
fn scan_lines(
    file: &File,
    on_line: &mut impl FnMut(&[u8]) -> Result<(), GateError>,
) -> Result<(u64, Vec<u8>), GateError> {
    let mut reader = BufReader::new(file);
    let mut complete_len = 0u64;
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = reader
            .by_ref()
            .take(MAX_AUDIT_LINE_BYTES as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| audit_io(&e))?;
        if line.last() != Some(&b'\n') {
            if read == MAX_AUDIT_LINE_BYTES {
                return Err(GateError::AuditCorrupt("audit line too long"));
            }
            return Ok((complete_len, line));
        }
        on_line(&line)?;
        complete_len += read as u64;
    }
}

impl AuditSink for FileAuditSink {
    fn append_line(&mut self, line: &[u8]) -> Result<(), GateError> {
        if self.poisoned {
            return Err(GateError::AuditIo(
                "audit sink poisoned after prior write/sync failure".to_owned(),
            ));
        }
        let mut buf = Vec::with_capacity(line.len() + 1);
        buf.extend_from_slice(line);
        buf.push(b'\n');
        if let Err(e) = self
            .file
            .write_all(&buf)
            .and_then(|()| self.file.sync_data())
        {
            self.poisoned = true;
            return Err(GateError::AuditIo(e.to_string()));
        }
        Ok(())
    }
}

/// Shared read handle for inspecting lines recorded in an `InMemoryAuditSink`.
#[derive(Debug, Clone)]
pub struct InMemoryAuditHandle {
    lines: Arc<Mutex<Vec<String>>>,
}

impl InMemoryAuditHandle {
    pub fn lines(&self) -> Vec<String> {
        self.lines.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

/// In-memory audit sink for deterministic tests and mock sessions.
#[derive(Debug)]
pub struct InMemoryAuditSink {
    lines: Arc<Mutex<Vec<String>>>,
}

impl InMemoryAuditSink {
    pub fn new() -> (Self, InMemoryAuditHandle) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let handle = InMemoryAuditHandle {
            lines: Arc::clone(&lines),
        };
        (Self { lines }, handle)
    }
}

impl AuditSink for InMemoryAuditSink {
    fn append_line(&mut self, line: &[u8]) -> Result<(), GateError> {
        let s = String::from_utf8(line.to_vec())
            .map_err(|_| GateError::AuditIo("non-utf8 audit line".to_owned()))?;
        let mut guard = self.lines.lock().map_err(|_| GateError::LockPoisoned)?;
        guard.push(s);
        Ok(())
    }
}

/// Thread-safe fail-closed JSONL audit log.
pub struct AuditLog {
    sink: Mutex<Box<dyn AuditSink>>,
    replay: Box<dyn ReplayStore>,
    /// Envelopes accepted by this process that are not in `replay` yet.
    unconfirmed: Mutex<BTreeSet<(AgentId, String)>>,
}

impl AuditLog {
    /// Audit to `sink`, with envelope replay protection held in memory only.
    pub fn new(sink: Box<dyn AuditSink>) -> Self {
        Self {
            sink: Mutex::new(sink),
            replay: Box::new(InMemoryReplayStore::default()),
            unconfirmed: Mutex::default(),
        }
    }

    /// Replace the replay store, typically with a durable one.
    pub fn with_replay_store(mut self, replay: Box<dyn ReplayStore>) -> Self {
        self.replay = replay;
        self
    }

    pub fn open_file(path: &Path) -> Result<Self, GateError> {
        Ok(Self::new(Box::new(FileAuditSink::open(path)?)))
    }

    /// Open the audit log and reconcile it through a single descriptor.
    ///
    /// Every newline-terminated line must parse and reconcile, or this fails without
    /// modifying the file. Only an unterminated final line is repaired: a valid
    /// record gets its newline, anything else is truncated and noted with
    /// [`AuditRecord::TornTailRecovered`].
    ///
    /// The log is not locked, so only one process may use it at a time.
    pub fn open_file_and_reconcile(path: &Path) -> Result<(Self, Reconciliation), GateError> {
        let mut reconciler = Reconciler::default();
        let (sink, tail) = FileAuditSink::open_scanned(path, |line| reconciler.feed_line(line))?;
        let reconciliation = Reconciliation {
            intents: reconciler.intents,
            tail,
        };
        Ok((Self::new(Box::new(sink)), reconciliation))
    }

    pub fn in_memory() -> (Self, InMemoryAuditHandle) {
        let (sink, handle) = InMemoryAuditSink::new();
        (Self::new(Box::new(sink)), handle)
    }

    pub fn record(&self, record: &AuditRecord) -> Result<(), GateError> {
        let serialized = serde_json::to_vec(record).map_err(|e| GateError::from_serde_json(&e))?;
        let mut guard = self.sink.lock().map_err(|_| GateError::LockPoisoned)?;
        guard.append_line(&serialized)
    }

    /// Check an envelope id and, if it is fresh, reserve it, so that this process accepts
    /// it at most once however long recording takes.
    pub(crate) fn reserve_envelope(
        &self,
        sender: &AgentId,
        envelope_id: &str,
    ) -> Result<ReplayVerdict, GateError> {
        let mut unconfirmed = self
            .unconfirmed
            .lock()
            .map_err(|_| GateError::LockPoisoned)?;
        let key = (*sender, envelope_id.to_owned());
        if unconfirmed.contains(&key) {
            return Ok(ReplayVerdict::Replayed);
        }
        let reserved = Reserved {
            from_sender: unconfirmed
                .iter()
                .filter(|(from, _)| from == sender)
                .count(),
            total: unconfirmed.len(),
        };
        let verdict = self.replay.check(sender, envelope_id, reserved)?;
        if verdict == ReplayVerdict::Fresh {
            unconfirmed.insert(key);
        }
        Ok(verdict)
    }

    /// Undo [`Self::reserve_envelope`] for an envelope that was not accepted after all.
    pub(crate) fn release_envelope(&self, sender: &AgentId, envelope_id: &str) {
        if let Ok(mut unconfirmed) = self.unconfirmed.lock() {
            unconfirmed.remove(&(*sender, envelope_id.to_owned()));
        }
    }

    /// Record every envelope accepted so far as received, which stops it from being
    /// accepted again after a restart. Call this once they have been shown to the owner.
    ///
    /// On an error, the envelopes that could not be recorded stay refused by this process
    /// and are tried again by the next call, but a later process may accept them again.
    pub fn confirm_envelopes_shown(&self) -> Result<(), GateError> {
        let mut unconfirmed = self
            .unconfirmed
            .lock()
            .map_err(|_| GateError::LockPoisoned)?;
        let mut result = Ok(());
        unconfirmed.retain(|(sender, id)| match self.replay.record(sender, id) {
            Ok(()) => false,
            Err(e) => {
                result = Err(e);
                true
            }
        });
        result
    }

    /// Reconcile a JSONL audit log into per-`logical_id` outcomes (fail-closed).
    ///
    /// Rules:
    /// - Any unparseable JSONL line fails closed with an error.
    /// - Any `Settlement` without a preceding `Intent` fails closed.
    /// - `Settlement.capsule_digest_hex` must match its `Intent.capsule_digest_hex`.
    /// - Any `Intent` without a matching `Settlement` resolves to `Outcome::Unknown`.
    /// - Terminal `Committed` (or `Failed`) outcomes are never overwritten by later
    ///   settlements; only `Outcome::Unknown` may be refined to a terminal outcome.
    pub fn reconcile_outcomes(jsonl: &str) -> Result<BTreeMap<String, Outcome>, GateError> {
        let mut reconciler = Reconciler::default();
        for line in jsonl.lines() {
            reconciler.feed_line(line.as_bytes())?;
        }
        Ok(reconciler
            .intents
            .into_iter()
            .map(|(id, state)| (id, state.outcome))
            .collect())
    }
}

/// Folds audit lines into per-`logical_id` state. Rules are documented on
/// [`AuditLog::reconcile_outcomes`].
#[derive(Default)]
struct Reconciler {
    intents: BTreeMap<String, IntentState>,
}

impl Reconciler {
    fn feed_line(&mut self, line: &[u8]) -> Result<(), GateError> {
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() {
            return Ok(());
        }
        let record = serde_json::from_slice(trimmed).map_err(|e| GateError::from_serde_json(&e))?;
        self.feed(record)
    }

    fn feed(&mut self, record: AuditRecord) -> Result<(), GateError> {
        match record {
            AuditRecord::Intent {
                logical_id,
                capsule_digest_hex,
                recipient,
                ..
            } => match self.intents.entry(logical_id) {
                Entry::Occupied(existing) => {
                    let existing = existing.get();
                    if existing.capsule_digest_hex != capsule_digest_hex {
                        return Err(GateError::AuditCorrupt(
                            "conflicting capsule_digest_hex for intent",
                        ));
                    }
                    if existing.recipient != recipient {
                        return Err(GateError::AuditCorrupt("conflicting recipient for intent"));
                    }
                }
                Entry::Vacant(slot) => {
                    slot.insert(IntentState {
                        capsule_digest_hex,
                        recipient,
                        outcome: Outcome::Unknown,
                    });
                }
            },
            AuditRecord::Settlement {
                logical_id,
                capsule_digest_hex,
                outcome,
                ..
            } => {
                let Some(state) = self.intents.get_mut(&logical_id) else {
                    return Err(GateError::AuditCorrupt(
                        "settlement without preceding intent",
                    ));
                };
                if state.capsule_digest_hex != capsule_digest_hex {
                    return Err(GateError::AuditCorrupt(
                        "settlement capsule_digest_hex does not match intent",
                    ));
                }
                state.settle(outcome);
            }
            AuditRecord::PendingDeclined { .. }
            | AuditRecord::CapsuleRejected { .. }
            | AuditRecord::EnvelopeAccepted { .. }
            | AuditRecord::EnvelopeRejected { .. }
            | AuditRecord::LocalWriteStarted { .. }
            | AuditRecord::LocalWriteSettled { .. }
            | AuditRecord::TornTailRecovered { .. } => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempLog(std::path::PathBuf);

    impl TempLog {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "fae-gate-{name}-{}.audit.jsonl",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }

        fn read(&self) -> String {
            std::fs::read_to_string(&self.0).expect("read log")
        }

        fn append(&self, bytes: &[u8]) {
            let mut content = std::fs::read(&self.0).unwrap_or_default();
            content.extend_from_slice(bytes);
            std::fs::write(&self.0, content).expect("append");
        }
    }

    impl Drop for TempLog {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn intent(id: &str) -> AuditRecord {
        AuditRecord::Intent {
            logical_id: id.to_owned(),
            capsule_digest_hex: "aa".repeat(32),
            pre_image: PreImage::ExternalNoPriorState,
            wall_ms: 1,
            recipient: Some(AgentId::from_bytes([7; 32])),
        }
    }

    fn line(record: &AuditRecord) -> String {
        serde_json::to_string(record).expect("json")
    }

    #[test]
    fn torn_tail_is_truncated_once_and_later_restarts_stay_valid() {
        let log = TempLog::new("torn");
        let (audit, first) = AuditLog::open_file_and_reconcile(&log.0).expect("create");
        assert_eq!(first.tail, TailRepair::None);
        audit.record(&intent("fae-1")).expect("record");
        drop(audit);
        // An invalid UTF-8 byte proves the fragment is handled as bytes.
        let fragment = b"{\"event\":\"settlement\",\"logical_id\":\"fae-1\xff";
        log.append(fragment);

        let (audit, second) = AuditLog::open_file_and_reconcile(&log.0).expect("repair");
        assert_eq!(
            second.tail,
            TailRepair::Truncated {
                discarded_bytes: fragment.len() as u64
            }
        );
        assert_eq!(second.unknown().count(), 1);
        audit.record(&intent("fae-2")).expect("record");
        drop(audit);
        let after_repair = log.read();
        assert!(after_repair.contains("torn_tail_recovered"));

        for _ in 0..2 {
            let (_, again) = AuditLog::open_file_and_reconcile(&log.0).expect("reopen");
            assert_eq!(again.tail, TailRepair::None);
            assert_eq!(again.unknown().count(), 2);
        }
        assert_eq!(log.read(), after_repair);
    }

    #[test]
    fn complete_final_record_without_newline_is_kept() {
        let log = TempLog::new("no-newline");
        log.append(line(&intent("fae-1")).as_bytes());
        let (_, rec) = AuditLog::open_file_and_reconcile(&log.0).expect("open");
        assert_eq!(rec.tail, TailRepair::NewlineAppended);
        let state = &rec.intents["fae-1"];
        assert_eq!(state.outcome(), Outcome::Unknown);
        assert_eq!(state.recipient(), Some(AgentId::from_bytes([7; 32])));
        assert_eq!(log.read(), format!("{}\n", line(&intent("fae-1"))));
    }

    #[test]
    fn terminated_corruption_fails_closed_and_leaves_the_file_untouched() {
        let good = line(&intent("fae-1"));
        let stray = line(&AuditRecord::Settlement {
            logical_id: "fae-9".to_owned(),
            capsule_digest_hex: "aa".repeat(32),
            outcome: Outcome::Committed,
            wall_ms: 2,
        });
        for content in [
            format!("{good}\nnot-json\n"),
            // The torn tail must not be repaired when an earlier line is bad.
            format!("not-json\n{good}\n{{\"event\":"),
            format!("{good}\n{{\"event\":\"from_the_future\"}}\n"),
            format!("{stray}\n"),
            // A valid but unreconcilable final record is corruption, not a torn write.
            stray.clone(),
        ] {
            let log = TempLog::new("corrupt");
            log.append(content.as_bytes());
            assert!(AuditLog::open_file_and_reconcile(&log.0).is_err());
            assert_eq!(log.read(), content);
        }
    }

    #[test]
    fn intents_without_a_recipient_still_parse() {
        let old = format!(
            r#"{{"event":"intent","logical_id":"fae-1","capsule_digest_hex":"{}","pre_image":{{"kind":"external_no_prior_state"}},"wall_ms":1}}"#,
            "aa".repeat(32)
        );
        let outcomes = AuditLog::reconcile_outcomes(&old).expect("old log");
        assert_eq!(outcomes["fae-1"], Outcome::Unknown);
    }

    /// Written by the binary built from 81fef10: a note, a DM that was sent, and one that was
    /// declined.
    const LOG_OF_81FEF10: &str = r#"{"event":"local_write_started","op":"remember","record_id":"9f131fa45058ab965062adf80e9bc9ea","wall_ms":1798320262885}
{"event":"local_write_settled","op":"remember","record_id":"9f131fa45058ab965062adf80e9bc9ea","ok":true,"wall_ms":1798320262896}
{"event":"intent","logical_id":"fae-1-628ebac9ea3f28f8","capsule_digest_hex":"954252fb9b18b2268f74cf18b21248fd53044e8ab83c9360f9294b6ca2064da7","pre_image":{"kind":"external_no_prior_state"},"wall_ms":1798320262902,"recipient":"4242424242424242424242424242424242424242424242424242424242424242"}
{"event":"settlement","logical_id":"fae-1-628ebac9ea3f28f8","capsule_digest_hex":"954252fb9b18b2268f74cf18b21248fd53044e8ab83c9360f9294b6ca2064da7","outcome":"committed","wall_ms":1798320262909}
{"event":"pending_declined","pending_id":"ask-2-6c0f59adf2a1fbe7","wall_ms":1798320262915}
"#;

    #[test]
    fn a_log_from_before_loops_and_deletion_still_opens_and_can_go_on() {
        let log = TempLog::new("81fef10");
        log.append(LOG_OF_81FEF10.as_bytes());
        let (audit, rec) = AuditLog::open_file_and_reconcile(&log.0).expect("old log");
        assert_eq!(rec.tail, TailRepair::None);
        assert_eq!(rec.intents.len(), 1);
        assert_eq!(
            rec.intents["fae-1-628ebac9ea3f28f8"].outcome(),
            Outcome::Committed
        );
        assert_eq!(log.read(), LOG_OF_81FEF10);

        let names = [
            (LocalWriteOp::OpenLoop, "open_loop"),
            (LocalWriteOp::ResolveLoop, "resolve_loop"),
            (LocalWriteOp::CancelLoop, "cancel_loop"),
            (LocalWriteOp::Forget, "forget"),
        ];
        for (op, name) in names {
            let started = AuditRecord::LocalWriteStarted {
                op,
                record_id: "id".to_owned(),
                wall_ms: 1,
            };
            assert!(line(&started).contains(&format!(r#""op":"{name}""#)));
            audit.record(&started).expect("record");
        }
        drop(audit);
        let (_, again) = AuditLog::open_file_and_reconcile(&log.0).expect("reopen");
        assert_eq!(again, rec);
        assert!(log.read().starts_with(LOG_OF_81FEF10));
    }

    #[cfg(unix)]
    #[test]
    fn fifo_swapped_in_after_the_lstat_check_is_rejected_without_blocking() {
        let log = TempLog::new("fifo-swap");
        assert!(std::process::Command::new("mkfifo")
            .arg(&log.0)
            .status()
            .expect("mkfifo")
            .success());
        let (tx, rx) = std::sync::mpsc::channel();
        let target = log.0.clone();
        // Off-thread so a blocking open fails the test instead of hanging it.
        std::thread::spawn(move || tx.send(open_regular(&target).map(|_| ())));
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("open must not block on a FIFO");
        assert!(matches!(res, Err(GateError::AuditIo(_))));
    }
}
