use ed25519_dalek::SigningKey;
use fae_gate::{
    gate_envelope, AuditLog, Delivery, EnvelopeKind, GateError, PeerEnvelope, PinnedKeys,
    ReplayStore, ReplayVerdict, Reserved,
};
use fae_membrane::{
    AgentId, Label, OwnerInputCap, OwnerText, Recipient, RecipientSet, UntrustedText,
};

use super::*;
use crate::test_util::TempDir;

fn owner(text: &str) -> OwnerText {
    OwnerInputCap::from_local_stdin(&std::io::stdin().lock()).admit(text.to_owned())
}

fn untrusted(text: &str) -> UntrustedText {
    UntrustedText::from_external(text)
}

fn comp(name: &str) -> Compartment {
    Compartment::parse(name).unwrap()
}

fn label(tier: DataTier, compartment: &str) -> Label {
    Label {
        tier,
        compartment: comp(compartment),
    }
}

fn key() -> VaultKey {
    VaultKey::for_test(1)
}

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new() -> (Self, Vault) {
        let fixture = Self {
            dir: TempDir::new(),
        };
        let vault = Vault::create(&fixture.path(), &key()).unwrap();
        (fixture, vault)
    }

    fn path(&self) -> std::path::PathBuf {
        self.dir.path("vault.redb")
    }

    fn open(&self) -> Result<Vault, VaultError> {
        Vault::open(&self.path(), &key())
    }

    /// Edit raw tables behind the vault's back.
    fn tamper(&self, change: impl FnOnce(&WriteTransaction)) {
        let db = open_database(open_private(&self.path(), true).unwrap()).unwrap();
        let txn = db.begin_write().unwrap();
        change(&txn);
        txn.commit().unwrap();
    }
}

fn add(vault: &Vault, tier: DataTier, scope: &str, text: impl Into<NewText>, now: u64) -> RecordId {
    let id = RecordId::random().unwrap();
    vault
        .insert_record(NewRecord {
            id,
            kind: RecordKind::Memory,
            label: label(tier, scope),
            text: text.into(),
            now_ms: now,
        })
        .unwrap();
    id
}

fn found(vault: &Vault, scope: &str, query: &str) -> Vec<RecordId> {
    let hits = vault.search(&comp(scope), query, 50).unwrap();
    hits.iter().map(|r| r.id).collect()
}

fn text_of(record: &Record) -> &str {
    std::str::from_utf8(record.text.as_bytes()).unwrap()
}

#[test]
fn records_survive_reopen_with_metadata_and_taint() {
    let (fx, vault) = Fixture::new();
    let shared = DataTier::T3Shareable(
        RecipientSet::new([
            Recipient::Owner,
            Recipient::Agent(AgentId::from_bytes([3; 32])),
        ])
        .unwrap(),
    );
    let clean = add(&vault, shared.clone(), "work", owner("buy milk"), 10);
    let tainted = add(
        &vault,
        DataTier::T2Private,
        "work",
        untrusted("peer note"),
        11,
    );
    drop(vault);

    let vault = fx.open().unwrap();
    let record = vault.get_record(&clean).unwrap().unwrap();
    assert_eq!(record.label, label(shared, "work"));
    assert_eq!((record.revision, record.created_ms), (1, 10));
    assert!(matches!(&record.text, LoadedText::Stored(t) if t.as_str() == "buy milk"));
    assert!(!format!("{record:?}").contains("milk"));
    let record = vault.get_record(&tainted).unwrap().unwrap();
    assert_eq!(record.text, LoadedText::Untrusted(untrusted("peer note")));
    assert_eq!(
        vault.get_record(&RecordId::random().unwrap()).unwrap(),
        None
    );
}

#[test]
fn updates_check_revisions_keep_taint_and_reindex() {
    let (fx, vault) = Fixture::new();
    let id = add(&vault, DataTier::T2Private, "notes", untrusted("alpha"), 1);
    assert_eq!(vault.update_record(&id, 1, owner("bravo").into(), 2), Ok(2));
    assert_eq!(
        vault.update_record(&id, 1, owner("charlie").into(), 3),
        Err(VaultError::RevisionConflict { current: 2 })
    );
    assert!(found(&vault, "notes", "alpha").is_empty());
    assert_eq!(found(&vault, "notes", "bravo"), [id]);

    let clean = add(&vault, DataTier::T2Private, "notes", owner("delta"), 1);
    vault
        .update_record(&clean, 1, untrusted("echo").into(), 2)
        .unwrap();
    drop(vault);

    let vault = fx.open().unwrap();
    for id in [id, clean] {
        let record = vault.get_record(&id).unwrap().unwrap();
        assert!(record.text.is_tainted());
        assert_eq!((record.revision, record.updated_ms), (2, 2));
    }
    assert_eq!(
        vault.delete_record(&id, 1),
        Err(VaultError::RevisionConflict { current: 2 })
    );
    vault.delete_record(&id, 2).unwrap();
    assert_eq!(vault.delete_record(&id, 2), Err(VaultError::NoSuchRecord));
    assert!(found(&vault, "notes", "bravo").is_empty());
}

#[test]
fn search_is_scoped_ranked_and_never_returns_secrets() {
    let (fx, vault) = Fixture::new();
    let tier = || DataTier::T2Private;
    let old = add(&vault, tier(), "notes", owner("Tea with Ann"), 1);
    let new = add(&vault, tier(), "notes", owner("tea with BOB"), 2);
    let twice = add(&vault, tier(), "notes", owner("tea, more tea"), 0);
    let other = add(&vault, tier(), "work", owner("tea budget"), 3);
    let secret = add(
        &vault,
        DataTier::T0Secret,
        "notes",
        owner("tea safe code"),
        4,
    );

    let check = |vault: &Vault| {
        assert_eq!(found(vault, "notes", "TEA"), [twice, new, old]);
        assert_eq!(found(vault, "notes", "tea! bob?"), [new]);
        assert_eq!(found(vault, "work", "tea"), [other]);
        assert!(found(vault, "notes", "tea missing").is_empty());
        assert!(found(vault, "notes", " ?! ").is_empty());
        assert!(found(vault, "notes", "safe code").is_empty());
        assert_eq!(vault.search(&comp("notes"), "tea", 1).unwrap().len(), 1);
        assert!(!vault.lock().unwrap().index.contains(&secret));
        // Still retrievable by id.
        let record = vault.get_record(&secret).unwrap().unwrap();
        assert_eq!(text_of(&record), "tea safe code");
    };
    check(&vault);
    drop(vault);
    let vault = fx.open().unwrap();
    check(&vault);

    // Updating a secret must not index it.
    vault
        .update_record(&secret, 1, owner("tea new code").into(), 9)
        .unwrap();
    assert!(found(&vault, "notes", "code").is_empty());
    // Even a wrongly indexed secret is filtered on return.
    vault
        .lock()
        .unwrap()
        .index
        .put(secret, &label(tier(), "notes"), 9, "tea new code");
    assert!(found(&vault, "notes", "code").is_empty());
}

#[test]
fn open_loops_change_status_and_list_oldest_first() {
    let (fx, vault) = Fixture::new();
    let add_loop = |tier, scope: &str, now_ms| {
        let id = RecordId::random().unwrap();
        vault
            .insert_record(NewRecord {
                id,
                kind: RecordKind::OpenLoop(LoopStatus::Open),
                label: label(tier, scope),
                text: owner("call back").into(),
                now_ms,
            })
            .unwrap();
        id
    };
    let second = add_loop(DataTier::T2Private, "work", 2);
    let first = add_loop(DataTier::T2Private, "work", 1);
    let done = add_loop(DataTier::T2Private, "work", 0);
    add_loop(DataTier::T2Private, "home", 0);
    let secret = add_loop(DataTier::T0Secret, "work", 0);
    add_loop(DataTier::T0Secret, "home", 0);
    assert_eq!(
        vault.set_loop_status(&done, 1, LoopStatus::Resolved, 5),
        Ok(2)
    );
    let memory = add(&vault, DataTier::T2Private, "work", owner("x"), 0);
    assert_eq!(
        vault.set_loop_status(&memory, 1, LoopStatus::Resolved, 5),
        Err(VaultError::NotAnOpenLoop)
    );
    drop(vault);
    let vault = fx.open().unwrap();
    let secrets = || vault.list_secret_open_loops(&comp("work")).unwrap();
    assert_eq!(secrets(), [secret]);
    let loops = vault.list_open_loops(&comp("work")).unwrap();
    assert_eq!(
        loops.iter().map(|r| r.id).collect::<Vec<_>>(),
        [first, second]
    );
    vault
        .set_loop_status(&secret, 1, LoopStatus::Cancelled, 5)
        .unwrap();
    assert!(secrets().is_empty());
}

#[test]
fn outbox_keeps_order_and_never_offers_submitted_edits_again() {
    let (fx, vault) = Fixture::new();
    let target = add(
        &vault,
        DataTier::T2Private,
        "work",
        untrusted("peer text"),
        1,
    );
    let enqueue = |op| {
        vault
            .enqueue_edit(NewEdit {
                label: label(DataTier::T2Private, "work"),
                op,
                now_ms: 1,
            })
            .unwrap()
    };
    let create = enqueue(EditOp::Create {
        kind: RecordKind::Memory,
        text: owner("new").into(),
    });
    let replace = enqueue(EditOp::Replace {
        target,
        base_revision: 1,
        text: owner("changed").into(),
    });
    let delete = enqueue(EditOp::Delete {
        target,
        base_revision: 1,
    });
    vault.mark_edit_submitted(&create, "fae-1", 2).unwrap();
    drop(vault);

    let vault = fx.open().unwrap();
    let ids = |edits: Vec<PendingEdit>| edits.iter().map(|e| e.id).collect::<Vec<_>>();
    assert_eq!(ids(vault.list_edits().unwrap()), [create, replace, delete]);
    assert_eq!(
        ids(vault.list_submittable_edits().unwrap()),
        [replace, delete]
    );
    let submitted = vault.get_edit(&create).unwrap().unwrap();
    assert_eq!(
        submitted.state,
        EditState::Submitted {
            logical_id: "fae-1".to_owned()
        }
    );
    assert!(matches!(
        submitted.op,
        EditOp::Create { text: LoadedText::Stored(ref t), .. } if t.as_str() == "new"
    ));
    // Owner text replacing a tainted record stays tainted.
    let edit = vault.get_edit(&replace).unwrap().unwrap();
    assert!(edit.op.text().unwrap().is_tainted());

    assert_eq!(
        vault.mark_edit_submitted(&create, "fae-2", 3),
        Err(VaultError::InvalidTransition)
    );
    assert_eq!(
        vault.retry_failed_edit(&create, 3),
        Err(VaultError::InvalidTransition)
    );
    vault.mark_edit_failed(&create, "rejected", 3).unwrap();
    vault.retry_failed_edit(&create, 4).unwrap();
    assert_eq!(
        ids(vault.list_submittable_edits().unwrap()),
        [create, replace, delete]
    );
    vault.remove_edit(&create).unwrap();
    assert_eq!(vault.remove_edit(&create), Err(VaultError::NoSuchRecord));

    // The queue position keeps growing after a reopen.
    let last = vault
        .enqueue_edit(NewEdit {
            label: label(DataTier::T2Private, "work"),
            op: EditOp::Delete {
                target,
                base_revision: 1,
            },
            now_ms: 5,
        })
        .unwrap();
    assert_eq!(ids(vault.list_edits().unwrap()), [replace, delete, last]);
}

#[test]
fn limits_and_duplicate_ids_are_refused() {
    let (_fx, vault) = Fixture::new();
    let id = add(&vault, DataTier::T2Private, "notes", owner("first"), 1);
    let new = |id, text: &str| NewRecord {
        id,
        kind: RecordKind::Memory,
        label: label(DataTier::T2Private, "notes"),
        text: owner(text).into(),
        now_ms: 1,
    };
    assert_eq!(
        vault.insert_record(new(id, "second")),
        Err(VaultError::AlreadyExists)
    );
    // The refused write was rolled back and did not touch the index.
    assert_eq!(text_of(&vault.get_record(&id).unwrap().unwrap()), "first");
    assert_eq!(found(&vault, "notes", "first"), [id]);
    assert!(found(&vault, "notes", "second").is_empty());

    let fresh = RecordId::random().unwrap();
    assert_eq!(
        vault.insert_record(new(fresh, &"x".repeat(MAX_TEXT_BYTES + 1))),
        Err(VaultError::LimitExceeded("text size"))
    );
    assert!(vault
        .insert_record(new(fresh, &"x".repeat(MAX_TEXT_BYTES)))
        .is_ok());
}

#[test]
fn wrong_key_fails_even_on_an_empty_vault() {
    let (fx, vault) = Fixture::new();
    assert_eq!(fx.open().unwrap_err(), VaultError::Locked);
    drop(vault);
    assert_eq!(
        Vault::open(&fx.path(), &VaultKey::for_test(2)).unwrap_err(),
        VaultError::WrongKeyOrCorrupt
    );
    fx.open().unwrap();
}

#[test]
fn open_never_creates_and_create_never_overwrites() {
    let (fx, vault) = Fixture::new();
    drop(vault);
    assert_eq!(
        Vault::create(&fx.path(), &key()).unwrap_err(),
        VaultError::AlreadyExists
    );
    let missing = fx.dir.path("missing.redb");
    assert_eq!(
        Vault::open(&missing, &key()).unwrap_err(),
        VaultError::NotFound
    );
    assert!(!missing.exists());

    let empty = fx.dir.path("empty.redb");
    drop(create_private(&empty).unwrap());
    assert_eq!(
        Vault::open(&empty, &key()).unwrap_err(),
        VaultError::NotInitialised
    );
    assert_eq!(std::fs::metadata(&empty).unwrap().len(), 0);
}

#[test]
fn tampered_or_missing_rows_fail_the_open() {
    type Change = fn(&WriteTransaction, &RecordId, &RecordId);
    fn read(txn: &WriteTransaction, id: &RecordId) -> Vec<u8> {
        let table = txn.open_table(RECORDS).unwrap();
        let row = table.get(id.as_bytes().as_slice()).unwrap().unwrap();
        row.value().to_vec()
    }
    let changes: [Change; 5] = [
        // Flip one ciphertext bit.
        |txn, a, _| {
            let mut row = read(txn, a);
            *row.last_mut().unwrap() ^= 1;
            put(txn, RECORDS, a.as_bytes(), &row).unwrap();
        },
        // Copy one record over another.
        |txn, a, b| {
            let row = read(txn, a);
            put(txn, RECORDS, b.as_bytes(), &row).unwrap();
        },
        // Move a record into the outbox table.
        |txn, a, _| {
            let row = read(txn, a);
            put(txn, PENDING_EDITS, a.as_bytes(), &row).unwrap();
        },
        // Delete a record.
        |txn, a, _| remove(txn, RECORDS, a).unwrap(),
        // Forget replay history.
        |txn, _, _| {
            txn.delete_table(REPLAY_SEEN).unwrap();
            txn.open_table(REPLAY_SEEN).unwrap();
        },
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let (fx, vault) = Fixture::new();
        let a = add(&vault, DataTier::T2Private, "notes", owner("one"), 1);
        let b = add(&vault, DataTier::T2Private, "notes", owner("two"), 1);
        vault
            .replay_store()
            .record(&AgentId::from_bytes([1; 32]), "env")
            .unwrap();
        drop(vault);
        fx.tamper(|txn| change(txn, &a, &b));
        assert!(
            matches!(
                fx.open(),
                Err(VaultError::WrongKeyOrCorrupt | VaultError::Corrupt(_))
            ),
            "change {i}"
        );
    }
}

#[test]
fn rows_from_another_vault_with_the_same_key_are_rejected() {
    let (fx_a, a) = Fixture::new();
    let (fx_b, b) = Fixture::new();
    let id = add(&a, DataTier::T2Private, "notes", owner("one"), 1);
    b.insert_record(NewRecord {
        id,
        kind: RecordKind::Memory,
        label: label(DataTier::T2Private, "notes"),
        text: owner("two").into(),
        now_ms: 1,
    })
    .unwrap();
    drop((a, b));
    let mut donor = Vec::new();
    fx_a.tamper(|txn| {
        let table = txn.open_table(RECORDS).unwrap();
        let row = table.get(id.as_bytes().as_slice()).unwrap().unwrap();
        donor = row.value().to_vec();
    });
    fx_b.tamper(|txn| put(txn, RECORDS, id.as_bytes(), &donor).unwrap());
    assert_eq!(fx_b.open().unwrap_err(), VaultError::WrongKeyOrCorrupt);
}

#[test]
fn no_plaintext_reaches_the_disk() {
    let (fx, vault) = Fixture::new();
    let agent = AgentId::from_bytes(*b"agent-marker-0123456789-abcdefgh");
    let tier = DataTier::T3Shareable(RecipientSet::singleton(Recipient::Agent(agent)));
    let id = add(&vault, tier.clone(), "comp-marker", owner("body-marker"), 1);
    vault
        .update_record(&id, 1, untrusted("update-marker").into(), 2)
        .unwrap();
    let edit = vault
        .enqueue_edit(NewEdit {
            label: label(tier, "comp-marker"),
            op: EditOp::Create {
                kind: RecordKind::Memory,
                text: owner("edit-marker").into(),
            },
            now_ms: 1,
        })
        .unwrap();
    vault
        .mark_edit_submitted(&edit, "logical-marker", 2)
        .unwrap();
    vault
        .replay_store()
        .record(&agent, "envelope-marker")
        .unwrap();
    let dm = *b"dm-marker-0123456789-abcdefghijk";
    vault.mark_dms_read(&[dm]).unwrap();
    drop(vault);

    let raw = std::fs::read(fx.path()).unwrap();
    let hex = agent.to_hex();
    let dm_hex = AgentId::from_bytes(dm).to_hex();
    for needle in [
        b"marker".as_slice(),
        dm_hex.as_bytes(),
        agent.as_bytes(),
        hex.as_bytes(),
        key().as_bytes(),
    ] {
        assert!(!raw.windows(needle.len()).any(|w| w == needle));
    }
    // The scan itself works: the clear header is there.
    assert!(raw.windows(8).any(|w| w == MAGIC));
}

#[test]
fn replay_entries_persist_and_quotas_refuse_without_evicting() {
    let (fx, vault) = Fixture::new();
    let a = AgentId::from_bytes([1; 32]);
    let b = AgentId::from_bytes([2; 32]);
    let store = vault.replay_store();
    for _ in 0..2 {
        assert_eq!(
            store.check(&a, "1", Reserved::default()),
            Ok(ReplayVerdict::Fresh),
            "read-only"
        );
    }
    assert_eq!(store.record(&a, "1"), Ok(()));
    assert_eq!(
        store.check(&a, "1", Reserved::default()),
        Ok(ReplayVerdict::Replayed)
    );
    assert_eq!(
        store.check(&b, "1", Reserved::default()),
        Ok(ReplayVerdict::Fresh)
    );
    assert_eq!(store.record(&b, "1"), Ok(()));
    drop((store, vault));

    let vault = fx.open().unwrap();
    {
        let mut state = vault.lock().unwrap();
        state.replay.max_per_sender = 2;
        state.replay.max_total = 4;
    }
    let store = vault.replay_store();
    let full = GateError::ReplayStoreFull;
    // Recording again is free.
    assert_eq!(store.record(&a, "1"), Ok(()));
    assert_eq!(store.record(&a, "2"), Ok(()));
    // `a` hit its own quota; counts from before the reopen are included.
    assert_eq!(store.check(&a, "3", Reserved::default()), Err(full.clone()));
    assert_eq!(store.record(&a, "3"), Err(full.clone()));
    assert_eq!(store.record(&b, "2"), Ok(()));
    // Now the total is reached too.
    let c = AgentId::from_bytes([3; 32]);
    assert_eq!(store.check(&c, "1", Reserved::default()), Err(full));
    // Nothing was evicted, and what is known can still be confirmed.
    for (sender, id) in [(&a, "1"), (&a, "2"), (&b, "1"), (&b, "2")] {
        assert_eq!(
            store.check(sender, id, Reserved::default()),
            Ok(ReplayVerdict::Replayed)
        );
        assert_eq!(store.record(sender, id), Ok(()));
    }
}

#[test]
fn envelopes_awaiting_confirmation_count_against_the_quotas() {
    let (_fx, vault) = Fixture::new();
    {
        let mut state = vault.lock().unwrap();
        state.replay.max_per_sender = 2;
        state.replay.max_total = 3;
    }
    let audit = AuditLog::in_memory()
        .0
        .with_replay_store(Box::new(vault.replay_store()));
    let mut keys = PinnedKeys::new();
    let signer = SigningKey::from_bytes(&[9; 32]);
    let [a, b] = [1, 2].map(|n| AgentId::from_bytes([n; 32]));
    keys.insert(a, signer.verifying_key());
    keys.insert(b, signer.verifying_key());
    let open = |sender: AgentId, id: &str| {
        let kind = EnvelopeKind::DirectMessage;
        let env = PeerEnvelope::sign(&signer, id.to_owned(), sender, kind, "hi".to_owned());
        let raw = serde_json::to_vec(&env).unwrap();
        gate_envelope(&raw, &sender, &keys, &audit, Delivery::New).map(|_| ())
    };
    let full = Err(GateError::ReplayStoreFull);

    assert_eq!(open(a, "1"), Ok(()));
    assert_eq!(open(a, "2"), Ok(()));
    assert_eq!(open(a, "3"), full, "own quota");
    assert_eq!(open(b, "1"), Ok(()));
    assert_eq!(open(b, "2"), full, "total");
    // Everything that was accepted can be recorded, and nothing is counted twice.
    assert_eq!(audit.confirm_envelopes_shown(), Ok(()));
    let store = vault.replay_store();
    for (sender, id) in [(a, "1"), (a, "2"), (b, "1")] {
        let verdict = store.check(&sender, id, Reserved::default());
        assert_eq!(verdict, Ok(ReplayVerdict::Replayed));
    }
    vault.lock().unwrap().replay.max_total = 4;
    assert_eq!(open(b, "2"), Ok(()));
    assert_eq!(audit.confirm_envelopes_shown(), Ok(()));
}

#[test]
fn read_dms_survive_reopen_are_capped_and_optional() {
    let id = |i: usize| -> [u8; 32] {
        let mut id = [0; 32];
        id[..8].copy_from_slice(&(i as u64).to_be_bytes());
        id
    };
    let (fx, vault) = Fixture::new();
    assert!(vault.read_dms(&[id(0)]).unwrap().is_empty());
    vault.mark_dms_read(&[id(0), id(1), id(0)]).unwrap();
    drop(vault);

    let vault = fx.open().unwrap();
    let read = vault.read_dms(&[id(1), id(2), id(0)]).unwrap();
    assert_eq!(read, HashSet::from([id(0), id(1)]));
    assert_eq!(vault.load_read_tokens().unwrap().len(), 2);

    // The oldest go first. Marking one again does not write or reorder anything.
    let more: Vec<_> = (2..=MAX_READ_DMS).map(id).collect();
    vault.mark_dms_read(&more).unwrap();
    vault.mark_dms_read(&more[..5]).unwrap();
    assert_eq!(vault.load_read_tokens().unwrap().len(), MAX_READ_DMS);
    assert_eq!(
        vault.read_dms(&[id(0), id(1), id(MAX_READ_DMS)]).unwrap(),
        HashSet::from([id(1), id(MAX_READ_DMS)])
    );
    drop(vault);

    // Damage neither blocks the vault nor passes for a list, and the next mark repairs it.
    fx.tamper(|txn| put(txn, META, READ_DMS_KEY, b"junk").unwrap());
    let vault = fx.open().unwrap();
    assert!(vault.read_dms(&[id(1)]).unwrap_err().is_corrupt());
    for passing in [VaultError::Poisoned, VaultError::Storage("busy".to_owned())] {
        assert!(!passing.is_corrupt(), "{passing}");
    }
    assert!(
        vault.read_dms(&[]).unwrap().is_empty(),
        "nothing to look up"
    );
    vault.mark_dms_read(&[id(7)]).unwrap();
    assert_eq!(
        vault.read_dms(&[id(1), id(7)]).unwrap(),
        HashSet::from([id(7)])
    );
    drop(vault);

    // Versions that do not know a `meta` key ignore it, as this one ignores others.
    fx.tamper(|txn| put(txn, META, b"from_the_future", b"anything").unwrap());
    assert!(fx.open().is_ok());
}

#[test]
fn gate_envelope_rejects_a_replay_after_reopen() {
    let (fx, vault) = Fixture::new();
    let sender = AgentId::from_bytes([8; 32]);
    let signer = SigningKey::from_bytes(&[9; 32]);
    let mut keys = PinnedKeys::new();
    keys.insert(sender, signer.verifying_key());
    let raw = |signer: &SigningKey, id: &str| {
        let env = PeerEnvelope::sign(
            signer,
            id.to_owned(),
            sender,
            EnvelopeKind::DirectMessage,
            "hi".to_owned(),
        );
        serde_json::to_vec(&env).unwrap()
    };
    let audit_for = |vault: &Vault| {
        AuditLog::in_memory()
            .0
            .with_replay_store(Box::new(vault.replay_store()))
    };

    let audit = audit_for(&vault);
    let forged = raw(&SigningKey::from_bytes(&[1; 32]), "env-2");
    assert!(gate_envelope(&forged, &sender, &keys, &audit, Delivery::New).is_err());
    assert!(gate_envelope(
        &raw(&signer, "env-1"),
        &sender,
        &keys,
        &audit,
        Delivery::New
    )
    .is_ok());
    audit.confirm_envelopes_shown().unwrap();
    drop((audit, vault));

    let vault = fx.open().unwrap();
    let audit = audit_for(&vault);
    assert!(matches!(
        gate_envelope(
            &raw(&signer, "env-1"),
            &sender,
            &keys,
            &audit,
            Delivery::New
        ),
        Err(GateError::ReplayedEnvelope)
    ));
    // The forgery did not burn its id.
    assert!(gate_envelope(
        &raw(&signer, "env-2"),
        &sender,
        &keys,
        &audit,
        Delivery::New
    )
    .is_ok());

    // A store that can no longer promise durability rejects.
    vault.lock().unwrap().poisoned = true;
    assert!(matches!(
        gate_envelope(
            &raw(&signer, "env-3"),
            &sender,
            &keys,
            &audit,
            Delivery::New
        ),
        Err(GateError::ReplayStoreFailed(_))
    ));
}

#[cfg(unix)]
#[test]
fn vault_file_is_private_and_insecure_files_are_refused() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let (fx, vault) = Fixture::new();
    drop(vault);
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&fx.path()), 0o600);

    let link = fx.dir.path("link.redb");
    symlink(fx.path(), &link).unwrap();
    assert!(matches!(
        Vault::open(&link, &key()),
        Err(VaultError::InsecureFile(_))
    ));
    // Creating through a dangling symlink must not write to its target.
    let dangling = fx.dir.path("dangling.redb");
    symlink(fx.dir.path("target.redb"), &dangling).unwrap();
    assert!(Vault::create(&dangling, &key()).is_err());
    assert!(!fx.dir.path("target.redb").exists());

    std::fs::set_permissions(fx.path(), std::fs::Permissions::from_mode(0o640)).unwrap();
    assert!(matches!(fx.open(), Err(VaultError::InsecureFile(_))));
    assert_eq!(mode(&fx.path()), 0o640);
}

#[test]
fn record_ids_parse_strictly() {
    let id = RecordId::random().unwrap();
    assert_eq!(RecordId::parse(&id.to_string()), Ok(id));
    for bad in ["", "+f", &"A".repeat(32), &"a".repeat(31), &"a".repeat(33)] {
        assert_eq!(RecordId::parse(bad), Err(VaultError::InvalidId));
    }
}
