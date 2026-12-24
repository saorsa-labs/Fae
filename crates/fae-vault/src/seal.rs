//! XChaCha20-Poly1305 sealing with associated data binding every box to its place.
//!
//! ```text
//! box       = nonce[24] || u32 len || ciphertext+tag
//! row       = 0x01 || label box || body box
//! prefix(p) = "fae.vault.aad.v1\0" || p:u8 || schema:u16 || vault_id[16]
//!             || u32 len || table || u32 len || row key
//! label AAD = prefix(LABEL)
//! body AAD  = prefix(BODY) || u32 len || label plaintext
//! ```
//!
//! Tier and compartment would leak if stored in clear, so the label is sealed too, and
//! its decrypted canonical bytes become associated data for the body.

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::codec::{put_bytes, Reader, RowLabel};
use crate::error::VaultError;
use crate::key::VaultKey;

pub(crate) const SCHEMA_VERSION: u16 = 1;
pub(crate) const VAULT_ID_BYTES: usize = 16;
const NONCE_BYTES: usize = 24;
const ROW_VERSION: u8 = 1;
const AAD_DOMAIN: &[u8] = b"fae.vault.aad.v1\0";
const AEAD_KEY_DOMAIN: &[u8] = b"fae.vault.key.aead.v1\0";
const REPLAY_KEY_DOMAIN: &[u8] = b"fae.vault.key.replay.v1\0";
const READ_KEY_DOMAIN: &[u8] = b"fae.vault.key.read.v1\0";

/// Purpose of a sealed box.
#[derive(Clone, Copy)]
pub(crate) enum Part {
    Label = 1,
    Body = 2,
    KeyCheck = 3,
    Manifest = 4,
    Replay = 5,
    ReadDms = 6,
}

/// Keys of one open vault.
pub(crate) struct Sealer {
    /// Zeroized on drop by the crate's `zeroize` feature.
    cipher: XChaCha20Poly1305,
    replay_key: Zeroizing<[u8; 32]>,
    read_key: Zeroizing<[u8; 32]>,
    vault_id: [u8; VAULT_ID_BYTES],
}

impl Sealer {
    /// Derive independent encryption and digest keys for this vault.
    pub(crate) fn new(key: &VaultKey, vault_id: [u8; VAULT_ID_BYTES]) -> Self {
        let derive =
            |domain| Zeroizing::new(hmac_sha256(key.as_bytes(), &[domain, vault_id.as_slice()]));
        Self {
            cipher: XChaCha20Poly1305::new((&*derive(AEAD_KEY_DOMAIN)).into()),
            replay_key: derive(REPLAY_KEY_DOMAIN),
            read_key: derive(READ_KEY_DOMAIN),
            vault_id,
        }
    }

    fn aad(&self, part: Part, table: &str, row_key: &[u8]) -> Result<Vec<u8>, VaultError> {
        let mut aad = Vec::with_capacity(256);
        aad.extend_from_slice(AAD_DOMAIN);
        aad.push(part as u8);
        aad.extend_from_slice(&SCHEMA_VERSION.to_be_bytes());
        aad.extend_from_slice(&self.vault_id);
        put_bytes(&mut aad, table.as_bytes())?;
        put_bytes(&mut aad, row_key)?;
        Ok(aad)
    }

    fn put_box(&self, out: &mut Vec<u8>, msg: &[u8], aad: &[u8]) -> Result<(), VaultError> {
        let mut nonce = [0u8; NONCE_BYTES];
        getrandom::fill(&mut nonce).map_err(|_| VaultError::RngFailure)?;
        let ciphertext = self
            .cipher
            .encrypt(&XNonce::from(nonce), Payload { msg, aad })
            .map_err(|_| VaultError::SealFailed)?;
        out.extend_from_slice(&nonce);
        put_bytes(out, &ciphertext)
    }

    fn take_box(&self, r: &mut Reader<'_>, aad: &[u8]) -> Result<Zeroizing<Vec<u8>>, VaultError> {
        let nonce: [u8; NONCE_BYTES] = r.array()?;
        let msg = r.bytes()?;
        self.cipher
            .decrypt(&XNonce::from(nonce), Payload { msg, aad })
            .map(Zeroizing::new)
            .map_err(|_| VaultError::WrongKeyOrCorrupt)
    }

    /// Seal a value that has no separate label.
    pub(crate) fn seal(
        &self,
        part: Part,
        table: &str,
        row_key: &[u8],
        msg: &[u8],
    ) -> Result<Vec<u8>, VaultError> {
        let mut out = Vec::new();
        self.put_box(&mut out, msg, &self.aad(part, table, row_key)?)?;
        Ok(out)
    }

    pub(crate) fn unseal(
        &self,
        part: Part,
        table: &str,
        row_key: &[u8],
        sealed: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, VaultError> {
        let mut r = Reader::new(sealed);
        let msg = self.take_box(&mut r, &self.aad(part, table, row_key)?)?;
        r.finish()?;
        Ok(msg)
    }

    pub(crate) fn seal_row(
        &self,
        table: &str,
        row_key: &[u8],
        label: &RowLabel,
        body: &[u8],
    ) -> Result<Vec<u8>, VaultError> {
        let label = label.encode()?;
        let mut out = vec![ROW_VERSION];
        self.put_box(&mut out, &label, &self.aad(Part::Label, table, row_key)?)?;
        self.put_box(&mut out, body, &self.body_aad(table, row_key, &label)?)?;
        Ok(out)
    }

    pub(crate) fn unseal_row(
        &self,
        table: &str,
        row_key: &[u8],
        row: &[u8],
    ) -> Result<(RowLabel, Zeroizing<Vec<u8>>), VaultError> {
        let mut r = Reader::new(row);
        if r.u8()? != ROW_VERSION {
            return Err(VaultError::Corrupt("unknown row version"));
        }
        let label = self.take_box(&mut r, &self.aad(Part::Label, table, row_key)?)?;
        let body = self.take_box(&mut r, &self.body_aad(table, row_key, &label)?)?;
        r.finish()?;
        Ok((RowLabel::decode(&label)?, body))
    }

    fn body_aad(&self, table: &str, row_key: &[u8], label: &[u8]) -> Result<Vec<u8>, VaultError> {
        let mut aad = self.aad(Part::Body, table, row_key)?;
        put_bytes(&mut aad, label)?;
        Ok(aad)
    }

    /// Keyed digest standing in for a replay entry on disk.
    pub(crate) fn replay_token(&self, entry: &[u8]) -> [u8; 32] {
        hmac_sha256(&self.replay_key, &[entry])
    }

    /// Keyed digest standing in for the id of a DM that was read.
    pub(crate) fn read_token(&self, dm_id: &[u8; 32]) -> [u8; 32] {
        hmac_sha256(&self.read_key, &[dm_id])
    }
}

/// HMAC-SHA256 (RFC 2104) over the concatenation of `parts`.
fn hmac_sha256(key: &[u8; 32], parts: &[&[u8]]) -> [u8; 32] {
    let mut ipad = Zeroizing::new([0x36u8; 64]);
    let mut opad = Zeroizing::new([0x5cu8; 64]);
    for ((i, o), k) in ipad.iter_mut().zip(opad.iter_mut()).zip(key) {
        *i ^= k;
        *o ^= k;
    }
    let mut inner = Sha256::new();
    inner.update(ipad.as_slice());
    for part in parts {
        inner.update(part);
    }
    let mut outer = Sha256::new();
    outer.update(opad.as_slice());
    outer.update(inner.finalize());
    outer.finalize().into()
}

#[cfg(test)]
mod tests {
    use fae_membrane::{Compartment, DataTier};
    use proptest::prelude::*;

    use super::*;
    use crate::codec::tests::any_label;

    const TABLE: &str = "records";
    const KEY: &[u8] = &[1; 16];

    fn sealer(key: u8, vault_id: u8) -> Sealer {
        Sealer::new(&VaultKey::for_test(key), [vault_id; 16])
    }

    /// Byte length of the row version plus the label box.
    fn label_end(row: &[u8]) -> usize {
        let len = u32::from_be_bytes(row[25..29].try_into().unwrap());
        29 + len as usize
    }

    #[test]
    fn hmac_matches_a_known_answer() {
        // Computed with Python's `hmac` module for key 00..1f.
        let key: [u8; 32] = std::array::from_fn(|i| i as u8);
        let tag = hmac_sha256(&key, &[b"fae ", b"vault"]);
        let hex: String = tag.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "e4920cd8b22ad39f0d2cd1e1b4285d4df2bd09861e9088b71fc455d9443d949f"
        );
    }

    #[test]
    fn associated_data_layout_is_pinned() {
        let aad = sealer(1, 0xaa)
            .aad(Part::Label, "records", &[0xbb; 2])
            .unwrap();
        let mut expected = b"fae.vault.aad.v1\0\x01\x00\x01".to_vec();
        expected.extend_from_slice(&[0xaa; 16]);
        expected.extend_from_slice(b"\0\0\0\x07records\0\0\0\x02\xbb\xbb");
        assert_eq!(aad, expected);
    }

    proptest! {
        #[test]
        fn row_round_trips_with_fresh_nonces(
            label in any_label(),
            body in proptest::collection::vec(any::<u8>(), 0..300),
        ) {
            let s = sealer(1, 1);
            let row = s.seal_row(TABLE, KEY, &label, &body).unwrap();
            let (got_label, got_body) = s.unseal_row(TABLE, KEY, &row).unwrap();
            prop_assert_eq!(&got_label, &label);
            prop_assert_eq!(&*got_body, &body);
            let again = s.seal_row(TABLE, KEY, &label, &body).unwrap();
            prop_assert_ne!(&row[1..25], &again[1..25]);
            let (a, b) = (label_end(&row), label_end(&again));
            prop_assert_ne!(&row[a..a + 24], &again[b..b + 24]);
        }

        #[test]
        fn any_changed_byte_or_length_fails(
            label in any_label(),
            at in any::<proptest::sample::Index>(),
            flip in 1u8..,
        ) {
            let s = sealer(1, 1);
            let row = s.seal_row(TABLE, KEY, &label, b"body").unwrap();
            let mut bad = row.clone();
            bad[at.index(row.len())] ^= flip;
            prop_assert!(s.unseal_row(TABLE, KEY, &bad).is_err());
            prop_assert!(s.unseal_row(TABLE, KEY, &row[..at.index(row.len())]).is_err());
            let mut longer = row;
            longer.push(flip);
            prop_assert!(s.unseal_row(TABLE, KEY, &longer).is_err());
        }

        /// A body is bound to its whole label, so pairing it with a different one
        /// sealed for the very same row fails.
        #[test]
        fn body_cannot_move_under_another_label(a in any_label(), b in any_label()) {
            prop_assume!(a != b);
            let s = sealer(1, 1);
            let row_a = s.seal_row(TABLE, KEY, &a, b"body").unwrap();
            let row_b = s.seal_row(TABLE, KEY, &b, b"body").unwrap();
            let mut spliced = row_b[..label_end(&row_b)].to_vec();
            spliced.extend_from_slice(&row_a[label_end(&row_a)..]);
            prop_assert_eq!(
                s.unseal_row(TABLE, KEY, &spliced).unwrap_err(),
                VaultError::WrongKeyOrCorrupt
            );
        }
    }

    #[test]
    fn transplants_across_every_bound_field_fail() {
        let base = RowLabel {
            label: fae_membrane::Label {
                tier: DataTier::T0Secret,
                compartment: Compartment::parse("notes").unwrap(),
            },
            kind: crate::codec::RowKind::Record(crate::RecordKind::Memory),
            tainted: true,
            revision: 1,
            created_ms: 1,
            updated_ms: 1,
        };
        let s = sealer(1, 1);
        let row = s.seal_row(TABLE, KEY, &base, b"body").unwrap();
        let denied = |res: Result<(RowLabel, _), VaultError>| {
            assert_eq!(res.unwrap_err(), VaultError::WrongKeyOrCorrupt);
        };
        // Record id, table, vault (same master key), and key.
        denied(s.unseal_row(TABLE, &[2; 16], &row));
        denied(s.unseal_row("pending_edits", KEY, &row));
        denied(sealer(1, 2).unseal_row(TABLE, KEY, &row));
        denied(sealer(2, 1).unseal_row(TABLE, KEY, &row));

        // Tier, compartment, taint, and revision, by splicing the body under a label
        // legitimately sealed for the same row.
        let mut tier = base.clone();
        tier.label.tier = DataTier::T2Private;
        let mut compartment = base.clone();
        compartment.label.compartment = Compartment::parse("work").unwrap();
        let mut taint = base.clone();
        taint.tainted = false;
        let mut revision = base.clone();
        revision.revision = 2;
        for other in [tier, compartment, taint, revision] {
            let donor = s.seal_row(TABLE, KEY, &other, b"body").unwrap();
            let mut spliced = donor[..label_end(&donor)].to_vec();
            spliced.extend_from_slice(&row[label_end(&row)..]);
            denied(s.unseal_row(TABLE, KEY, &spliced));
        }
    }

    #[test]
    fn boxes_cannot_change_purpose() {
        let s = sealer(1, 1);
        let sealed = s.seal(Part::Manifest, "meta", b"k", b"msg").unwrap();
        assert!(s.unseal(Part::Manifest, "meta", b"k", &sealed).is_ok());
        assert!(s.unseal(Part::KeyCheck, "meta", b"k", &sealed).is_err());
        assert!(s.unseal(Part::Manifest, "meta", b"j", &sealed).is_err());
    }
}
