use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::error::GateError;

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

/// Durable append-only JSONL file sink with `0600` Unix permissions and `sync_data()`.
pub struct FileAuditSink {
    file: File,
}

impl FileAuditSink {
    /// Open or create the audit log with `0600` permissions on Unix and repair any
    /// missing trailing newline left by an interrupted prior write.
    pub fn open(path: &Path) -> Result<Self, GateError> {
        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }

        let mut file = opts
            .open(path)
            .map_err(|e| GateError::AuditIo(e.to_string()))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
        }

        let len = file
            .metadata()
            .map_err(|e| GateError::AuditIo(e.to_string()))?
            .len();
        if len > 0 {
            file.seek(SeekFrom::End(-1))
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
            let mut last = [0u8; 1];
            file.read_exact(&mut last)
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
            file.seek(SeekFrom::End(0))
                .map_err(|e| GateError::AuditIo(e.to_string()))?;
            if last[0] != b'\n' {
                file.write_all(b"\n")
                    .map_err(|e| GateError::AuditIo(e.to_string()))?;
                file.sync_data()
                    .map_err(|e| GateError::AuditIo(e.to_string()))?;
            }
        }

        // Re-open in O_APPEND mode so every write_all lands atomically at EOF.
        let mut append_opts = OpenOptions::new();
        append_opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            append_opts.mode(0o600);
        }
        let append_file = append_opts
            .open(path)
            .map_err(|e| GateError::AuditIo(e.to_string()))?;

        Ok(Self { file: append_file })
    }
}

impl AuditSink for FileAuditSink {
    fn append_line(&mut self, line: &[u8]) -> Result<(), GateError> {
        let mut buf = Vec::with_capacity(line.len() + 1);
        buf.extend_from_slice(line);
        buf.push(b'\n');
        self.file
            .write_all(&buf)
            .map_err(|e| GateError::AuditIo(e.to_string()))?;
        self.file
            .sync_data()
            .map_err(|e| GateError::AuditIo(e.to_string()))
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
}

impl AuditLog {
    pub fn new(sink: Box<dyn AuditSink>) -> Self {
        Self {
            sink: Mutex::new(sink),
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

    /// Reconcile a JSONL audit log into per-`logical_id` outcomes.
    ///
    /// Any `Intent` row without a matching `Settlement` row resolves to
    /// `Outcome::Unknown` (fail-closed — never `Committed`).
    pub fn reconcile_outcomes(jsonl: &str) -> BTreeMap<String, Outcome> {
        let mut out = BTreeMap::new();
        for line in jsonl.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<AuditRecord>(trimmed) {
                match rec {
                    AuditRecord::Intent { logical_id, .. } => {
                        out.entry(logical_id).or_insert(Outcome::Unknown);
                    }
                    AuditRecord::Settlement {
                        logical_id,
                        outcome,
                        ..
                    } => {
                        out.insert(logical_id, outcome);
                    }
                    AuditRecord::PendingDeclined { .. }
                    | AuditRecord::CapsuleRejected { .. }
                    | AuditRecord::EnvelopeAccepted { .. }
                    | AuditRecord::EnvelopeRejected { .. } => {}
                }
            }
        }
        out
    }
}
