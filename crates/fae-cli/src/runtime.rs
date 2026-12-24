//! Opens the durable parts of a session. The binary and the integration tests share
//! this, so what the tests exercise is the production wiring.

use fae_gate::{AuditLog, Gate, Reconciliation, SystemClock, TailRepair};
use fae_vault::{Vault, VaultError, VaultKey};

use crate::{CliConfig, VaultConfig};

/// Gate, optional vault, and what the audit log says about earlier runs.
pub struct Runtime {
    /// Its audit log uses the vault's durable replay store when there is a vault, and an
    /// in-memory one otherwise.
    pub gate: Gate,
    pub vault: Option<Vault>,
    pub reconciliation: Reconciliation,
}

/// Open the vault, then the audit log, then the gate. Any failure aborts startup.
///
/// The vault comes first because it takes an exclusive lock, which stops a second
/// process with the same configuration before it touches the audit log.
pub fn open(config: &CliConfig) -> Result<Runtime, String> {
    let vault = config.vault.as_ref().map(open_vault).transpose()?;
    let (audit, reconciliation) = match &config.audit_path {
        Some(path) => AuditLog::open_file_and_reconcile(path)
            .map_err(|e| format!("reconcile audit log: {e}"))?,
        // `parse_args` allows this only for the mock transport.
        None => (
            AuditLog::in_memory().0,
            Reconciliation {
                intents: Default::default(),
                tail: TailRepair::None,
            },
        ),
    };
    let audit = match &vault {
        Some(vault) => audit.with_replay_store(Box::new(vault.replay_store())),
        None => audit,
    };
    let gate = Gate::open(audit, Box::new(SystemClock::new()))
        .map_err(|e| format!("initialize gate: {e}"))?;
    Ok(Runtime {
        gate,
        vault,
        reconciliation,
    })
}

fn open_vault(config: &VaultConfig) -> Result<Vault, String> {
    // `symlink_metadata` so that a dangling symlink counts as existing, and is refused.
    let vault_exists = std::fs::symlink_metadata(&config.path).is_ok();
    let key = match VaultKey::load_from_file(&config.key_file) {
        Err(VaultError::NotFound) if config.init && !vault_exists => {
            VaultKey::generate_to_file(&config.key_file)
        }
        other => other,
    }
    .map_err(|e| format!("vault key file: {e}"))?;
    match Vault::open(&config.path, &key) {
        Err(VaultError::NotFound) if config.init => Vault::create(&config.path, &key),
        Err(VaultError::NotFound) => {
            return Err("open vault: file not found (use --init-vault to create one)".to_owned());
        }
        other => other,
    }
    .map_err(|e| format!("open vault: {e}"))
}
