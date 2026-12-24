use thiserror::Error;

/// Errors returned by `fae-vault`. Never carries keys or decrypted content.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VaultError {
    #[error("file not found")]
    NotFound,
    #[error("already exists")]
    AlreadyExists,
    #[error("refusing insecure file: {0}")]
    InsecureFile(&'static str),
    #[error("invalid vault key file (expected 64 hex characters or exactly 32 raw bytes)")]
    InvalidKeyFile,
    #[error("wrong vault key, or the vault is corrupt")]
    WrongKeyOrCorrupt,
    #[error("vault is corrupt: {0}")]
    Corrupt(&'static str),
    #[error("file is not an initialised vault")]
    NotInitialised,
    #[error("unsupported vault schema version {0}")]
    UnsupportedSchemaVersion(u16),
    #[error("vault is in use by another process")]
    Locked,
    #[error("invalid record id (expected 32 hex characters)")]
    InvalidId,
    #[error("no such record")]
    NoSuchRecord,
    #[error("record changed since it was read (now at revision {current})")]
    RevisionConflict { current: u64 },
    #[error("pending edit cannot make that state change")]
    InvalidTransition,
    #[error("record is not an open loop")]
    NotAnOpenLoop,
    #[error("limit exceeded: {0}")]
    LimitExceeded(&'static str),
    #[error("randomness generation failed")]
    RngFailure,
    #[error("encryption failed")]
    SealFailed,
    #[error("vault is unusable after an earlier write failure; reopen it")]
    Poisoned,
    #[error("vault I/O error: {0}")]
    Io(String),
    #[error("vault storage error: {0}")]
    Storage(String),
}

impl VaultError {
    /// True if what was read is damaged, so that reading it again cannot help. Any other
    /// error may pass.
    pub const fn is_corrupt(&self) -> bool {
        matches!(self, Self::WrongKeyOrCorrupt | Self::Corrupt(_))
    }

    pub(crate) fn io(err: &std::io::Error) -> Self {
        Self::Io(err.to_string())
    }

    pub(crate) fn storage(err: impl Into<redb::Error>) -> Self {
        Self::Storage(err.into().to_string())
    }
}
