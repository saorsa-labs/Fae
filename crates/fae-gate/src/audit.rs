use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::error::GateError;

/// Maximum number of `(sender_hex, envelope_id)` pairs retained in the in-memory
/// FIFO replay-protection cache.
const MAX_SEEN_ENVELOPES: usize = 16_384;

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
    /// symlinks and non-regular files in a single open, repairing any missing
    /// trailing newline left by an interrupted prior write.
    pub fn open(path: &Path) -> Result<Self, GateError> {
        let existed_before = match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(GateError::AuditIo(
                        "refusing to open symlink as audit log".to_owned(),
                    ));
                }
                // Checked before `open()`, which could block on a FIFO or device.
                if !meta.file_type().is_file() {
                    return Err(GateError::AuditIo(
                        "audit log path is not a regular file".to_owned(),
                    ));
                }
                true
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(GateError::AuditIo(e.to_string())),
        };

        let mut opts = OpenOptions::new();
        opts.create(true).read(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
            if let Some(flags) = UNIX_O_NOFOLLOW {
                opts.custom_flags(flags);
            }
        }

        let mut file = opts
            .open(path)
            .map_err(|e| GateError::AuditIo(e.to_string()))?;

        let meta = file
            .metadata()
            .map_err(|e| GateError::AuditIo(e.to_string()))?;
        if !meta.is_file() {
            return Err(GateError::AuditIo(
                "audit log path is not a regular file".to_owned(),
            ));
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
        }

        if !existed_before {
            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }

        if meta.len() > 0 {
            file.seek(SeekFrom::End(-1))
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
            let mut last = [0u8; 1];
            file.read_exact(&mut last)
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
            if last[0] != b'\n' {
                // Handle was opened with O_APPEND so writes land atomically at EOF.
                file.write_all(b"\n")
                    .map_err(|e| GateError::AuditIo(e.to_string()))?;
                file.sync_data()
                    .map_err(|e| GateError::AuditIo(e.to_string()))?;
            }
        }

        Ok(Self {
            file,
            poisoned: false,
        })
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

#[derive(Default)]
struct SeenEnvelopes {
    set: HashSet<(String, String)>,
    order: VecDeque<(String, String)>,
}

impl SeenEnvelopes {
    fn check_and_insert(&mut self, sender_hex: &str, envelope_id: &str) -> bool {
        let key = (sender_hex.to_owned(), envelope_id.to_owned());
        if self.set.contains(&key) {
            return false;
        }
        if self.order.len() >= MAX_SEEN_ENVELOPES {
            if let Some(oldest) = self.order.pop_front() {
                self.set.remove(&oldest);
            }
        }
        self.set.insert(key.clone());
        self.order.push_back(key);
        true
    }
}

/// Thread-safe fail-closed JSONL audit log.
pub struct AuditLog {
    sink: Mutex<Box<dyn AuditSink>>,
    seen_envelopes: Mutex<SeenEnvelopes>,
}

impl AuditLog {
    pub fn new(sink: Box<dyn AuditSink>) -> Self {
        Self {
            sink: Mutex::new(sink),
            seen_envelopes: Mutex::new(SeenEnvelopes::default()),
        }
    }

    pub fn open_file(path: &Path) -> Result<Self, GateError> {
        Ok(Self::new(Box::new(FileAuditSink::open(path)?)))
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

    pub(crate) fn check_and_record_envelope_replay(
        &self,
        sender_hex: &str,
        envelope_id: &str,
    ) -> Result<bool, GateError> {
        let mut guard = self
            .seen_envelopes
            .lock()
            .map_err(|_| GateError::LockPoisoned)?;
        Ok(guard.check_and_insert(sender_hex, envelope_id))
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
        let mut intents: BTreeMap<String, String> = BTreeMap::new();
        let mut out: BTreeMap<String, Outcome> = BTreeMap::new();

        for line in jsonl.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: AuditRecord =
                serde_json::from_str(trimmed).map_err(|e| GateError::from_serde_json(&e))?;
            match rec {
                AuditRecord::Intent {
                    logical_id,
                    capsule_digest_hex,
                    ..
                } => {
                    if let Some(existing_digest) = intents.get(&logical_id) {
                        if existing_digest != &capsule_digest_hex {
                            return Err(GateError::AuditCorrupt(
                                "conflicting capsule_digest_hex for intent",
                            ));
                        }
                    } else {
                        intents.insert(logical_id.clone(), capsule_digest_hex);
                    }
                    out.entry(logical_id).or_insert(Outcome::Unknown);
                }
                AuditRecord::Settlement {
                    logical_id,
                    capsule_digest_hex,
                    outcome,
                    ..
                } => {
                    let Some(expected_digest) = intents.get(&logical_id) else {
                        return Err(GateError::AuditCorrupt(
                            "settlement without preceding intent",
                        ));
                    };
                    if expected_digest != &capsule_digest_hex {
                        return Err(GateError::AuditCorrupt(
                            "settlement capsule_digest_hex does not match intent",
                        ));
                    }
                    match out.get(&logical_id) {
                        Some(Outcome::Committed) => {
                            // Never overwrite terminal Committed.
                        }
                        Some(Outcome::Failed) => {
                            // Preserve first recorded terminal Failed outcome.
                        }
                        Some(Outcome::Unknown) | None => {
                            out.insert(logical_id, outcome);
                        }
                    }
                }
                AuditRecord::PendingDeclined { .. }
                | AuditRecord::CapsuleRejected { .. }
                | AuditRecord::EnvelopeAccepted { .. }
                | AuditRecord::EnvelopeRejected { .. } => {}
            }
        }
        Ok(out)
    }
}
