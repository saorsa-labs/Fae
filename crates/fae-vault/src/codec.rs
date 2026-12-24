//! Canonical binary encoding: tagged variants, big-endian integers, and `u32`
//! length prefixes. Each value has exactly one encoding, and decoding rejects
//! everything else.

use fae_membrane::{AgentId, Compartment, DataTier, Label, Recipient, RecipientSet};

use crate::error::VaultError;
use crate::model::{EditState, LoopStatus, RecordId, RecordKind};

pub(crate) const BAD_ENCODING: VaultError = VaultError::Corrupt("invalid record encoding");

/// What a row holds. Part of the authenticated label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RowKind {
    Record(RecordKind),
    Edit(EditState),
}

/// Decrypted row label: everything the body ciphertext is bound to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RowLabel {
    pub(crate) label: Label,
    pub(crate) kind: RowKind,
    pub(crate) tainted: bool,
    pub(crate) revision: u64,
    pub(crate) created_ms: u64,
    pub(crate) updated_ms: u64,
}

pub(crate) fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), VaultError> {
    let len = u32::try_from(bytes.len()).map_err(|_| VaultError::LimitExceeded("field size"))?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

pub(crate) fn put_record_kind(out: &mut Vec<u8>, kind: RecordKind) {
    match kind {
        RecordKind::Memory => out.push(1),
        RecordKind::OpenLoop(status) => {
            out.push(2);
            out.push(match status {
                LoopStatus::Open => 1,
                LoopStatus::Resolved => 2,
                LoopStatus::Cancelled => 3,
            });
        }
    }
}

impl RowLabel {
    pub(crate) fn encode(&self) -> Result<Vec<u8>, VaultError> {
        let mut out = Vec::with_capacity(128);
        match &self.label.tier {
            DataTier::T0Secret => out.push(0),
            DataTier::T1Sealed => out.push(1),
            DataTier::T2Private => out.push(2),
            DataTier::T3Shareable(set) => {
                out.push(3);
                let count = u32::try_from(set.len())
                    .map_err(|_| VaultError::LimitExceeded("recipients"))?;
                out.extend_from_slice(&count.to_be_bytes());
                for recipient in set.iter() {
                    match recipient {
                        Recipient::Owner => out.push(0),
                        Recipient::Agent(id) => {
                            out.push(1);
                            out.extend_from_slice(id.as_bytes());
                        }
                    }
                }
            }
        }
        put_bytes(&mut out, self.label.compartment.as_str().as_bytes())?;
        match &self.kind {
            RowKind::Record(kind) => {
                out.push(1);
                put_record_kind(&mut out, *kind);
            }
            RowKind::Edit(state) => {
                out.push(2);
                match state {
                    EditState::Pending => out.push(1),
                    EditState::Submitted { logical_id } => {
                        out.push(2);
                        put_bytes(&mut out, logical_id.as_bytes())?;
                    }
                    EditState::Failed { reason } => {
                        out.push(3);
                        put_bytes(&mut out, reason.as_bytes())?;
                    }
                }
            }
        }
        out.push(u8::from(self.tainted));
        out.extend_from_slice(&self.revision.to_be_bytes());
        out.extend_from_slice(&self.created_ms.to_be_bytes());
        out.extend_from_slice(&self.updated_ms.to_be_bytes());
        Ok(out)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, VaultError> {
        let mut r = Reader::new(bytes);
        let tier = match r.u8()? {
            0 => DataTier::T0Secret,
            1 => DataTier::T1Sealed,
            2 => DataTier::T2Private,
            3 => {
                let count = r.u32()?;
                let mut recipients: Vec<Recipient> = Vec::new();
                for _ in 0..count {
                    let next = match r.u8()? {
                        0 => Recipient::Owner,
                        1 => Recipient::Agent(AgentId::from_bytes(r.array()?)),
                        _ => return Err(BAD_ENCODING),
                    };
                    // Strictly ascending order makes the encoding unique.
                    if recipients.last().is_some_and(|prev| *prev >= next) {
                        return Err(BAD_ENCODING);
                    }
                    recipients.push(next);
                }
                DataTier::T3Shareable(RecipientSet::new(recipients).map_err(|_| BAD_ENCODING)?)
            }
            _ => return Err(BAD_ENCODING),
        };
        let compartment = Compartment::parse(r.str()?).map_err(|_| BAD_ENCODING)?;
        let kind = match r.u8()? {
            1 => RowKind::Record(r.record_kind()?),
            2 => RowKind::Edit(match r.u8()? {
                1 => EditState::Pending,
                2 => EditState::Submitted {
                    logical_id: r.str()?.to_owned(),
                },
                3 => EditState::Failed {
                    reason: r.str()?.to_owned(),
                },
                _ => return Err(BAD_ENCODING),
            }),
            _ => return Err(BAD_ENCODING),
        };
        let tainted = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(BAD_ENCODING),
        };
        let row = Self {
            label: Label { tier, compartment },
            kind,
            tainted,
            revision: r.u64()?,
            created_ms: r.u64()?,
            updated_ms: r.u64()?,
        };
        r.finish()?;
        Ok(row)
    }
}

/// Strict cursor over an encoded value.
pub(crate) struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { rest: bytes }
    }

    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8], VaultError> {
        let (head, tail) = self.rest.split_at_checked(len).ok_or(BAD_ENCODING)?;
        self.rest = tail;
        Ok(head)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N], VaultError> {
        self.take(N)?.try_into().map_err(|_| BAD_ENCODING)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, VaultError> {
        self.array::<1>().map(|[b]| b)
    }

    pub(crate) fn u16(&mut self) -> Result<u16, VaultError> {
        self.array().map(u16::from_be_bytes)
    }

    pub(crate) fn u32(&mut self) -> Result<u32, VaultError> {
        self.array().map(u32::from_be_bytes)
    }

    pub(crate) fn u64(&mut self) -> Result<u64, VaultError> {
        self.array().map(u64::from_be_bytes)
    }

    /// Length-prefixed bytes.
    pub(crate) fn bytes(&mut self) -> Result<&'a [u8], VaultError> {
        let len = usize::try_from(self.u32()?).map_err(|_| BAD_ENCODING)?;
        self.take(len)
    }

    pub(crate) fn str(&mut self) -> Result<&'a str, VaultError> {
        std::str::from_utf8(self.bytes()?).map_err(|_| BAD_ENCODING)
    }

    pub(crate) fn record_id(&mut self) -> Result<RecordId, VaultError> {
        self.array().map(RecordId::from_bytes)
    }

    pub(crate) fn record_kind(&mut self) -> Result<RecordKind, VaultError> {
        match self.u8()? {
            1 => Ok(RecordKind::Memory),
            2 => Ok(RecordKind::OpenLoop(match self.u8()? {
                1 => LoopStatus::Open,
                2 => LoopStatus::Resolved,
                3 => LoopStatus::Cancelled,
                _ => return Err(BAD_ENCODING),
            })),
            _ => Err(BAD_ENCODING),
        }
    }

    /// Require that everything was consumed.
    pub(crate) fn finish(self) -> Result<(), VaultError> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(BAD_ENCODING)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use proptest::prelude::*;

    use super::*;

    pub(crate) fn any_label() -> impl Strategy<Value = RowLabel> {
        let recipient = prop_oneof![
            Just(Recipient::Owner),
            any::<[u8; 32]>().prop_map(|b| Recipient::Agent(AgentId::from_bytes(b))),
        ];
        let tier = prop_oneof![
            Just(DataTier::T0Secret),
            Just(DataTier::T1Sealed),
            Just(DataTier::T2Private),
            proptest::collection::vec(recipient, 1..5)
                .prop_map(|v| DataTier::T3Shareable(RecipientSet::new(v).expect("non-empty"))),
        ];
        let kind = prop_oneof![
            Just(RowKind::Record(RecordKind::Memory)),
            Just(RowKind::Record(RecordKind::OpenLoop(LoopStatus::Resolved))),
            Just(RowKind::Edit(EditState::Pending)),
            "[a-z0-9-]{0,20}"
                .prop_map(|logical_id| RowKind::Edit(EditState::Submitted { logical_id })),
            ".{0,20}".prop_map(|reason| RowKind::Edit(EditState::Failed { reason })),
        ];
        (
            tier,
            "[a-z0-9][a-z0-9._-]{0,20}",
            kind,
            any::<bool>(),
            any::<[u64; 3]>(),
        )
            .prop_map(
                |(tier, comp, kind, tainted, [revision, created_ms, updated_ms])| RowLabel {
                    label: Label {
                        tier,
                        compartment: Compartment::parse(&comp).expect("valid"),
                    },
                    kind,
                    tainted,
                    revision,
                    created_ms,
                    updated_ms,
                },
            )
    }

    proptest! {
        #[test]
        fn label_round_trips_and_rejects_trailing_or_missing_bytes(label in any_label()) {
            let bytes = label.encode().unwrap();
            prop_assert_eq!(RowLabel::decode(&bytes).unwrap(), label);
            let mut longer = bytes.clone();
            longer.push(0);
            prop_assert!(RowLabel::decode(&longer).is_err());
            prop_assert!(RowLabel::decode(&bytes[..bytes.len() - 1]).is_err());
        }

        /// Any accepted input is the canonical encoding, so distinct labels can
        /// never share associated data.
        #[test]
        fn decoder_accepts_only_canonical_bytes(
            label in any_label(),
            at in any::<proptest::sample::Index>(),
            byte in any::<u8>(),
            noise in proptest::collection::vec(any::<u8>(), 0..200),
        ) {
            let mut mutated = label.encode().unwrap();
            let at = at.index(mutated.len());
            mutated[at] = byte;
            for candidate in [mutated, noise] {
                if let Ok(decoded) = RowLabel::decode(&candidate) {
                    prop_assert_eq!(decoded.encode().unwrap(), candidate);
                }
            }
        }
    }

    #[test]
    fn rejects_unsorted_recipients_and_bad_flags() {
        let label = RowLabel {
            label: Label {
                tier: DataTier::T3Shareable(
                    RecipientSet::new([
                        Recipient::Owner,
                        Recipient::Agent(AgentId::from_bytes([1; 32])),
                    ])
                    .unwrap(),
                ),
                compartment: Compartment::parse("c").unwrap(),
            },
            kind: RowKind::Record(RecordKind::Memory),
            tainted: true,
            revision: 1,
            created_ms: 2,
            updated_ms: 3,
        };
        let good = label.encode().unwrap();

        // Swap [owner, agent] to [agent, owner].
        let mut swapped = good.clone();
        swapped[5..39].rotate_left(1);
        assert_ne!(swapped, good);
        assert_eq!(RowLabel::decode(&swapped), Err(BAD_ENCODING));

        let flag = good.len() - 25;
        assert_eq!(good[flag], 1);
        let mut bad_flag = good;
        bad_flag[flag] = 2;
        assert_eq!(RowLabel::decode(&bad_flag), Err(BAD_ENCODING));
    }
}
