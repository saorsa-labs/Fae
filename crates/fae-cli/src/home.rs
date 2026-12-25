//! What `--live` finds without being told: Fae's own folder, and `x0xd`.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use fae_butler::ButlerUrl;
use fae_vault::{read_private_file, Vault, VaultError, VaultKey};
use fae_x0x::{ApiToken, LoopbackAddr};
use serde::Deserialize;

use crate::{CliConfig, VaultConfig};

const VAULT: &str = "vault.redb";
const KEY: &str = "vault.key";
const AUDIT: &str = "audit.jsonl";
const PEERS: &str = "peers.json";
const CONFIG: &str = "config.json";
/// Holds a complete new vault and its key until both are in place. `setup.<pid>` is one that
/// is still being made.
const SETUP: &str = "setup";

const MAX_CONFIG_BYTES: usize = 64 * 1024;
const CONFIG_SCHEMA_VERSION: u16 = 1;

/// Longer than any `IP:port`.
const MAX_API_PORT_BYTES: u64 = 256;

/// `O_NOFOLLOW | O_NONBLOCK`, in case the file is swapped after it was checked. Nothing where
/// the values are not known, which leaves only that check.
#[cfg(unix)]
const OPEN_FLAGS: i32 = if cfg!(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
)) {
    0x0100 | 0x0004
} else if cfg!(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc64",
        target_arch = "powerpc"
    )
)) {
    0o100_000 | 0o4000
} else if cfg!(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64"
    )
)) {
    0o400_000 | 0o4000
} else {
    0
};

/// The folders `--live` uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dirs {
    /// Fae's own. Not `fae`, which an older app uses, nor `x0x-…`, which `x0xd` takes for
    /// one of its named instances.
    pub home: PathBuf,
    /// Where `x0xd` keeps its address and API token.
    pub x0xd: PathBuf,
}

impl Dirs {
    /// Both are in the per-user data folder, chosen as `x0xd` does.
    pub fn from_env() -> Result<Self, String> {
        // The XDG specification says to ignore a relative path.
        let absolute = |name| {
            std::env::var_os(name)
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        };
        let home = || {
            absolute("HOME")
                .ok_or("HOME is not set to an absolute path, so Fae cannot find its folder")
        };
        let data = if cfg!(target_os = "macos") {
            home()?.join("Library/Application Support")
        } else if let Some(xdg) = absolute("XDG_DATA_HOME") {
            xdg
        } else {
            home()?.join(".local/share")
        };
        Ok(Self {
            home: data.join("saorsa-fae"),
            x0xd: data.join("x0x"),
        })
    }
}

/// How `x0xd` was found, to explain later why it cannot be reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Discovery {
    pub api: LoopbackAddr,
    /// Where the API token should have been.
    pub missing_token: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigFile {
    schema_version: u16,
    #[serde(default)]
    butler_url: Option<String>,
}

/// Find `x0xd`, create Fae's folder on the first start, and fill in `config`.
///
/// Everything that can be checked is checked before anything is created.
pub fn prepare(
    config: &mut CliConfig,
    dirs: &Dirs,
) -> Result<(Discovery, Option<ApiToken>), String> {
    let home = &dirs.home;
    check_home(home)?;
    // Read even if `--butler-url` overrides it: a damaged file is never ignored.
    let butler_url = read_config(&home.join(CONFIG)).map_err(|e| format!("{CONFIG}: {e}"))?;
    config.butler_url = config.butler_url.or(butler_url);

    let port_file = dirs.x0xd.join("api.port");
    if let Some(api) = read_api_port(&port_file)
        .map_err(|e| format!("x0xd's address file {}: {e}", port_file.display()))?
    {
        config.api = api;
    }
    config.check_servers_differ()?;
    let token_file = dirs.x0xd.join("api-token");
    let token = exists(&token_file)
        .then(|| ApiToken::load_from_file(&token_file))
        .transpose()
        .map_err(|e| format!("x0xd's token file {}: {e}", token_file.display()))?;

    create_dir(home, true).map_err(|e| format!("create {}: {e}", home.display()))?;
    check_home(home)?;
    set_up_vault(home)?;

    config.vault = Some(VaultConfig {
        path: home.join(VAULT),
        key_file: home.join(KEY),
        init: false,
    });
    config.audit_path = Some(home.join(AUDIT));
    let peers = home.join(PEERS);
    config.pinned_keys = exists(&peers).then_some(peers);
    let discovery = Discovery {
        api: config.api,
        missing_token: token.is_none().then_some(token_file),
    };
    Ok((discovery, token))
}

/// Whether there is anything at `path`, even a dangling symlink or something unreadable.
fn exists(path: &Path) -> bool {
    !matches!(fs::symlink_metadata(path), Err(e) if e.kind() == io::ErrorKind::NotFound)
}

/// Refuse a folder that others can look into. None at all is fine.
fn check_home(home: &Path) -> Result<(), String> {
    let meta = match fs::symlink_metadata(home) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("{}: {e}", home.display())),
    };
    if !meta.is_dir() {
        return Err(format!(
            "{} must be a folder, not a symbolic link or anything else",
            home.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(format!(
                "{}: group or other users have access (expected mode 0700)",
                home.display()
            ));
        }
    }
    Ok(())
}

/// Create a `0700` folder. With `parents`, missing parents too, and it may exist already.
fn create_dir(path: &Path, parents: bool) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(parents);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn sync_dir(path: &Path) -> io::Result<()> {
    if cfg!(unix) {
        File::open(path)?.sync_all()?;
    }
    Ok(())
}

fn read_config(path: &Path) -> Result<Option<ButlerUrl>, String> {
    let bytes = match read_private_file(path, MAX_CONFIG_BYTES) {
        Ok(bytes) => bytes,
        Err(VaultError::NotFound) => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let file: ConfigFile = serde_json::from_slice(&bytes)
        .map_err(|e| format!("invalid JSON at line {}, column {}", e.line(), e.column()))?;
    if file.schema_version != CONFIG_SCHEMA_VERSION {
        return Err(format!(
            "unsupported schema_version {} (expected {CONFIG_SCHEMA_VERSION})",
            file.schema_version
        ));
    }
    file.butler_url
        .map(|url| ButlerUrl::parse(&url).map_err(|e| format!("butler_url: {e}")))
        .transpose()
}

/// The `IP:port` that a running `x0xd` writes down, or `None` if there is no such file.
///
/// Anyone may read it, but whoever can change it could have Fae send the API token elsewhere.
fn read_api_port(path: &Path) -> Result<Option<LoopbackAddr>, String> {
    let not_regular = || "not a regular file".to_owned();
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err(not_regular()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(OPEN_FLAGS);
    }
    let file = opts.open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err(not_regular());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o022 != 0 {
            return Err("group or other users can change it (expected mode 0644)".to_owned());
        }
    }
    let mut text = Vec::new();
    file.take(MAX_API_PORT_BYTES + 1)
        .read_to_end(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() as u64 > MAX_API_PORT_BYTES {
        return Err("file is too large".to_owned());
    }
    let text = String::from_utf8(text).map_err(|_| "not text".to_owned())?;
    LoopbackAddr::parse(text.trim())
        .map(Some)
        .map_err(|e| e.to_string())
}

/// Make sure that `home` has a vault and its key, creating them only on a first start.
///
/// They are made in a folder of their own, which appears as [`SETUP`] in one step once both
/// are complete. From then on any start can finish the job, so it may be interrupted anywhere.
/// Nothing is ever overwritten, so two first starts at once end up with one vault.
fn set_up_vault(home: &Path) -> Result<(), String> {
    let has = |name: &str| exists(&home.join(name));
    let setup = home.join(SETUP);
    // Looked for before `setup` and the vault. Another first start puts the key in place after
    // it made `setup`, and removes that only after the vault is there too.
    let left = [KEY, AUDIT].into_iter().find(|name| has(name));
    // The audit log is only made once the vault is in place. So if it is there, a vault went
    // missing, and a `setup` that was left behind must not take its place.
    if (has(AUDIT) || !has(SETUP)) && !has(VAULT) {
        if let Some(left) = left {
            return Err(format!(
                "{home} has {left} but no {VAULT}. A new vault would forget which messages were already received, so Fae does not create one. Restore {VAULT} from a backup, or move the folder away to start afresh",
                home = home.display()
            ));
        }
        if let Err(e) = make_vault(home, &setup) {
            // Unless another start was faster.
            if !has(SETUP) && !has(VAULT) {
                return Err(format!("create vault in {}: {e}", home.display()));
            }
        }
    }
    if !has(VAULT) {
        // The key first: a vault in place means that nothing is left to do.
        for name in [KEY, VAULT] {
            let failed = |e| format!("finish creating {}: {e}", home.join(name).display());
            put_in_place(&setup.join(name), &home.join(name)).map_err(|e| {
                format!(
                    "{}. If the disk does not support hard links, Fae's folder has to be on another one",
                    failed(e)
                )
            })?;
            sync_dir(home).map_err(failed)?;
        }
    }
    if !has(KEY) {
        return Err(format!(
            "{} is missing. Restore it from a backup: without it the vault cannot be read",
            home.join(KEY).display()
        ));
    }
    remove_leftovers(home);
    Ok(())
}

/// Make a vault and its key in a new folder, and give that the name `setup`.
fn make_vault(home: &Path, setup: &Path) -> Result<(), String> {
    let io = |e: io::Error| e.to_string();
    let staging = home.join(format!("{SETUP}.{}", std::process::id()));
    if exists(&staging) {
        // From an earlier process with the same id.
        fs::remove_dir_all(&staging).map_err(io)?;
    }
    create_dir(&staging, false).map_err(io)?;
    let key = VaultKey::generate_to_file(&staging.join(KEY)).map_err(|e| e.to_string())?;
    drop(Vault::create(&staging.join(VAULT), &key).map_err(|e| e.to_string())?);
    // Fails if `setup` exists, because that is never empty.
    fs::rename(&staging, setup).map_err(io)?;
    sync_dir(home).map_err(io)
}

/// Give `from` its final name, unless an earlier or a simultaneous start did.
fn put_in_place(from: &Path, to: &Path) -> io::Result<()> {
    match fs::hard_link(from, to) {
        Err(_) if exists(to) => Ok(()),
        done => done,
    }
}

/// Tidying only, so failures do not matter.
fn remove_leftovers(home: &Path) {
    for entry in fs::read_dir(home).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let ours = name
            .to_str()
            .is_some_and(|n| n == SETUP || n.strip_prefix(SETUP).is_some_and(is_pid_suffix));
        if ours {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn is_pid_suffix(suffix: &str) -> bool {
    suffix.strip_prefix('.').is_some_and(|pid| {
        // `parse` alone would accept a plus sign.
        pid.bytes().all(|b| b.is_ascii_digit()) && pid.parse::<u32>().is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_names_that_fae_makes_are_leftovers() {
        for pid in [".0", ".1", ".4294967295"] {
            assert!(is_pid_suffix(pid), "{pid}");
        }
        for other in [
            "",
            ".",
            "1",
            ".+1",
            ".-1",
            ". 1",
            ".1a",
            ".4294967296",
            ".old",
        ] {
            assert!(!is_pid_suffix(other), "{other}");
        }
    }
}
