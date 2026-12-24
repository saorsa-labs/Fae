use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::Path;

use crate::error::VaultError;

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

/// Open an existing owner-private file for reading (and writing when `write`).
///
/// Rejects symlinks, FIFOs, devices, and any group/other permission bits.
pub(crate) fn open_private(path: &Path, write: bool) -> Result<File, VaultError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => VaultError::NotFound,
        _ => VaultError::io(&e),
    })?;
    if !meta.file_type().is_file() {
        return Err(VaultError::InsecureFile("not a regular file"));
    }
    open_checked(path, write)
}

/// Open and validate through one descriptor. Safe even if `path` was swapped for a
/// symlink or FIFO after the check in [`open_private`].
fn open_checked(path: &Path, write: bool) -> Result<File, VaultError> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(write);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(unix_open_flags());
    }
    let file = opts.open(path).map_err(|e| VaultError::io(&e))?;
    let meta = file.metadata().map_err(|e| VaultError::io(&e))?;
    if !meta.is_file() {
        return Err(VaultError::InsecureFile("not a regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(VaultError::InsecureFile(
                "group or other users have access (expected mode 0600)",
            ));
        }
    }
    Ok(file)
}

/// Read a whole owner-private file of at most `max_bytes`, with the same checks as the
/// vault and its key file: no symlinks, special files, or group/other permissions.
pub fn read_private_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>, VaultError> {
    let file = open_private(path, false)?;
    let mut out = Vec::new();
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| VaultError::io(&e))?;
    if out.len() > max_bytes {
        return Err(VaultError::LimitExceeded("file is too large"));
    }
    Ok(out)
}

/// Create a new `0600` file, failing if anything already exists at `path`.
pub(crate) fn create_private(path: &Path) -> Result<File, VaultError> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(unix_open_flags());
    }
    opts.open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => VaultError::AlreadyExists,
        _ => VaultError::io(&e),
    })
}

/// Make a newly created directory entry durable.
pub(crate) fn sync_parent(path: &Path) -> Result<(), VaultError> {
    #[cfg(unix)]
    {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| VaultError::io(&e))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::test_util::TempDir;

    #[test]
    fn read_private_file_enforces_size_type_and_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new();
        let path = dir.path("private");
        std::fs::write(&path, b"12345").expect("write");
        let chmod = |mode| {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).expect("chmod");
        };
        chmod(0o640);
        assert!(matches!(
            read_private_file(&path, 5),
            Err(VaultError::InsecureFile(_))
        ));
        chmod(0o600);
        assert_eq!(read_private_file(&path, 5), Ok(b"12345".to_vec()));
        assert!(matches!(
            read_private_file(&path, 4),
            Err(VaultError::LimitExceeded(_))
        ));
        let link = dir.path("link");
        std::os::unix::fs::symlink(&path, &link).expect("symlink");
        assert!(matches!(
            read_private_file(&link, 5),
            Err(VaultError::InsecureFile(_))
        ));
        assert_eq!(
            read_private_file(&dir.path("missing"), 5),
            Err(VaultError::NotFound)
        );
    }

    #[test]
    fn fifo_swapped_in_after_the_lstat_check_is_rejected_without_blocking() {
        let dir = TempDir::new();
        let path = dir.path("swap.fifo");
        assert!(std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .expect("mkfifo")
            .success());
        let (tx, rx) = std::sync::mpsc::channel();
        // Off-thread so a blocking open fails the test instead of hanging it.
        std::thread::spawn(move || {
            let read_only = open_checked(&path, false).map(|_| ());
            let read_write = open_checked(&path, true).map(|_| ());
            tx.send([read_only, read_write])
        });
        for res in rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("open must not block on a FIFO")
        {
            assert_eq!(res, Err(VaultError::InsecureFile("not a regular file")));
        }
    }
}
