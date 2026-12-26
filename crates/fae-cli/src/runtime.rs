//! Opens the durable parts of a session. The binary and the integration tests share
//! this, so what the tests exercise is the production wiring.

use fae_gate::{AuditLog, Gate, Reconciliation, SystemClock, TailRepair};
use fae_vault::{Vault, VaultError, VaultKey};

use crate::peers_file::Peers;
use crate::{CliConfig, TransportKind, VaultConfig};

/// Gate, optional vault, known peers, and what the audit log says about earlier runs.
pub struct Runtime {
    /// Its audit log uses the vault's durable replay store when there is a vault, and an
    /// in-memory one otherwise.
    pub gate: Gate,
    pub vault: Option<Vault>,
    pub peers: Peers,
    pub reconciliation: Reconciliation,
}

/// Load the peers, then open the vault, the audit log and the gate. Any failure aborts
/// startup.
///
/// The vault comes before the audit log because it takes an exclusive lock, which stops a second
/// process with the same configuration before it touches the audit log.
pub fn open(config: &CliConfig) -> Result<Runtime, String> {
    let peers = match &config.pinned_keys {
        Some(path) => Peers::load(path).map_err(|e| {
            let what = if config.live {
                "peers.json"
            } else {
                "pinned keys file"
            };
            format!("{what}: {e}")
        })?,
        None => Peers::default(),
    };
    // Otherwise a captured envelope would be accepted again after every restart.
    if config.transport == TransportKind::X0x && config.vault.is_none() && !peers.keys.is_empty() {
        return Err(
            "envelope keys in --pinned-keys require --vault, which keeps replay protection across restarts"
                .to_owned(),
        );
    }
    let vault = config
        .vault
        .as_ref()
        .map(|vault| open_vault(vault, config.live))
        .transpose()?;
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
        peers,
        reconciliation,
    })
}

fn open_vault(config: &VaultConfig, live: bool) -> Result<Vault, String> {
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
        // `--live` excludes `--init-vault`, so it gets the plain error below.
        Err(VaultError::NotFound) if !live => {
            return Err("open vault: file not found (use --init-vault to create one)".to_owned());
        }
        Err(VaultError::Locked) => {
            return Err("Fae is already running (vault is locked).".to_owned());
        }
        other => other,
    }
    .map_err(|e| format!("open vault: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_vault_suggests_only_what_the_mode_allows() {
        let dir = std::env::temp_dir().join(format!("fae-no-vault-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).expect("dir");
        let config = VaultConfig {
            path: dir.join("vault"),
            key_file: dir.join("key"),
            init: false,
        };
        drop(VaultKey::generate_to_file(&config.key_file).expect("key"));
        for live in [false, true] {
            let err = open_vault(&config, live).map(|_| ()).expect_err("no vault");
            assert!(err.contains("file not found"), "{err}");
            assert_eq!(err.contains("--init-vault"), !live, "{err}");
        }
        assert!(!config.path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
