use std::fmt;
use std::io::{Read, Write};
use std::path::Path;

use zeroize::Zeroizing;

use crate::error::VaultError;
use crate::file::{create_private, open_private, sync_parent};

const KEY_BYTES: usize = 32;
const HEX_BYTES: usize = KEY_BYTES * 2;
/// 64 hex characters plus an optional `\r\n`.
const MAX_KEY_FILE_BYTES: usize = HEX_BYTES + 2;

/// 32-byte vault master key, zeroized on drop.
///
/// ```compile_fail
/// fn duplicate(key: &fae_vault::VaultKey) -> fae_vault::VaultKey {
///     key.clone()
/// }
/// ```
///
/// ```compile_fail
/// fn show(key: &fae_vault::VaultKey) -> String {
///     format!("{key}")
/// }
/// ```
pub struct VaultKey(Zeroizing<[u8; KEY_BYTES]>);

impl VaultKey {
    /// Load a key file: a regular `0600`-or-tighter file, never a symlink, holding
    /// 64 hex characters with an optional trailing newline, or exactly 32 raw bytes.
    pub fn load_from_file(path: &Path) -> Result<Self, VaultError> {
        let mut file = open_private(path, false)?;
        // One spare byte so an oversized file is detected.
        let mut buf = Zeroizing::new([0u8; MAX_KEY_FILE_BYTES + 1]);
        let mut len = 0;
        while len < buf.len() {
            match file.read(&mut buf[len..]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(VaultError::io(&e)),
            }
        }
        Self::parse(&buf[..len])
    }

    /// Generate a random key and write it as hex to a new `0600` file.
    pub fn generate_to_file(path: &Path) -> Result<Self, VaultError> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut key = Zeroizing::new([0u8; KEY_BYTES]);
        getrandom::fill(key.as_mut_slice()).map_err(|_| VaultError::RngFailure)?;
        let mut text = Zeroizing::new([b'\n'; HEX_BYTES + 1]);
        for ([hi, lo], byte) in text.as_chunks_mut::<2>().0.iter_mut().zip(key.iter()) {
            *hi = HEX[usize::from(byte >> 4)];
            *lo = HEX[usize::from(byte & 0x0f)];
        }
        let mut file = create_private(path)?;
        file.write_all(text.as_slice())
            .and_then(|()| file.sync_all())
            .map_err(|e| VaultError::io(&e))?;
        sync_parent(path)?;
        Ok(Self(key))
    }

    fn parse(raw: &[u8]) -> Result<Self, VaultError> {
        let mut key = Zeroizing::new([0u8; KEY_BYTES]);
        if raw.len() == KEY_BYTES {
            key.copy_from_slice(raw);
        } else {
            let text = raw.strip_suffix(b"\n").unwrap_or(raw);
            let text = text.strip_suffix(b"\r").unwrap_or(text);
            if text.len() != HEX_BYTES {
                return Err(VaultError::InvalidKeyFile);
            }
            for (byte, &[hi, lo]) in key.iter_mut().zip(text.as_chunks::<2>().0) {
                *byte = (nibble(hi)? << 4) | nibble(lo)?;
            }
        }
        // A zero-filled file is what a failed copy or preallocation leaves behind.
        if key.iter().all(|&b| b == 0) {
            return Err(VaultError::InvalidKeyFile);
        }
        Ok(Self(key))
    }

    pub(crate) fn as_bytes(&self) -> &[u8; KEY_BYTES] {
        &self.0
    }

    #[cfg(test)]
    pub(crate) fn for_test(byte: u8) -> Self {
        Self(Zeroizing::new([byte; KEY_BYTES]))
    }
}

fn nibble(b: u8) -> Result<u8, VaultError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(VaultError::InvalidKeyFile),
    }
}

impl fmt::Debug for VaultKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VaultKey([REDACTED])")
    }
}

#[cfg(test)]
mod tests {
    use static_assertions::assert_not_impl_any;

    use super::*;
    use crate::test_util::TempDir;

    assert_not_impl_any!(VaultKey: Clone, Copy, fmt::Display);

    #[test]
    fn accepts_hex_with_optional_newline_or_raw_bytes_only() {
        let hex = "Ab".repeat(32);
        for ok in [hex.clone(), format!("{hex}\n"), format!("{hex}\r\n")] {
            let key = VaultKey::parse(ok.as_bytes()).expect("valid");
            assert_eq!(key.as_bytes(), &[0xab; 32]);
        }
        assert_eq!(VaultKey::parse(&[7; 32]).unwrap().as_bytes(), &[7; 32]);

        for bad in [
            String::new(),
            hex[..63].to_owned(),
            format!("{hex}0"),
            format!("{hex}\n\n"),
            format!(" {hex}"),
            "zz".repeat(32),
            "00".repeat(32),
        ] {
            assert_eq!(
                VaultKey::parse(bad.as_bytes()).unwrap_err(),
                VaultError::InvalidKeyFile,
                "{bad:?}"
            );
        }
        assert!(VaultKey::parse(&[0; 32]).is_err());
        assert!(VaultKey::parse(&[7; 31]).is_err());
        assert!(VaultKey::parse(&[7; 33]).is_err());
    }

    #[test]
    fn generated_key_round_trips_is_redacted_and_never_overwritten() {
        let dir = TempDir::new();
        let path = dir.path("vault.key");
        let key = VaultKey::generate_to_file(&path).expect("generate");
        let loaded = VaultKey::load_from_file(&path).expect("load");
        assert_eq!(key.as_bytes(), loaded.as_bytes());
        assert_eq!(format!("{key:?}"), "VaultKey([REDACTED])");
        assert_eq!(
            VaultKey::generate_to_file(&path).unwrap_err(),
            VaultError::AlreadyExists
        );
        std::fs::write(&path, "a".repeat(4096)).expect("write");
        assert_eq!(
            VaultKey::load_from_file(&path).unwrap_err(),
            VaultError::InvalidKeyFile
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_loose_modes_symlinks_and_non_regular_files() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = TempDir::new();
        let path = dir.path("vault.key");
        VaultKey::generate_to_file(&path).expect("generate");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);

        let link = dir.path("link.key");
        symlink(&path, &link).expect("symlink");
        let fifo = dir.path("fifo.key");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        for bad in [&link, &fifo, &dir.path("")] {
            assert!(matches!(
                VaultKey::load_from_file(bad),
                Err(VaultError::InsecureFile(_))
            ));
        }
        for mode in [0o640, 0o604, 0o610] {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            assert!(matches!(
                VaultKey::load_from_file(&path),
                Err(VaultError::InsecureFile(_))
            ));
        }
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).unwrap();
        assert!(VaultKey::load_from_file(&path).is_ok());
    }
}
