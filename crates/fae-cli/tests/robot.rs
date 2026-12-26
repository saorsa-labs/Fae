//! Headless end-to-end test: drives the real `fae --jsonl --transport x0x` binary
//! through several restarts against a fake `x0xd` on a loopback socket. Needs no
//! terminal, GUI, or audio.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::io::Write as _;
use std::time::{Duration, Instant};

use common::*;
use ed25519_dalek::SigningKey;
use fae_gate::{AuditLog, EnvelopeKind, Outcome, PeerEnvelope};
use fae_io_v1::{Choice, Input, Output, Via};
use fae_membrane::AgentId;
use fae_x0x::ENVELOPE_DM_PREFIX;

#[test]
fn memory_sends_and_receipts_survive_a_crash_and_restarts() {
    let dir = TempDir::new("main");
    let daemon = FakeDaemon::start();
    let args = args(&dir, &daemon.addr);
    let audit_path = dir.path("robot.audit.jsonl");
    let outcomes = || {
        AuditLog::reconcile_outcomes(&std::fs::read_to_string(&audit_path).expect("read audit"))
            .expect("audit log reconciles")
    };
    let peer = AgentId::from_bytes([0x42; 32]).to_hex();

    // Run 1: fresh vault. Remember, recall, and one confirmed send.
    let mut fae = Robot::start(&with_init(&args));
    assert!(fae
        .command("/remember Ann prefers oolong")
        .starts_with("Remembered (id "));
    let secret = format!("oolong shop login {}{}", "sk-", "abcdefghijklmnop");
    let reply = fae.command(&format!("/remember {secret}"));
    assert!(reply.contains("will not appear in /recall"), "{reply}");
    let recalled = fae.command("/recall oolong");
    assert!(recalled.ends_with("Ann prefers oolong"), "{recalled}");
    assert_eq!(recalled.lines().count(), 1);

    fae.send_and_approve(&peer, "first");
    let reply = fae.next_reply();
    assert!(reply.contains("outcome=committed"), "{reply}");
    let first_id = outcomes().into_keys().next().expect("one send");
    let reply = fae.command(&format!("/receipt {first_id}"));
    assert!(reply.contains("status=delivered"), "{reply}");

    // The daemon delivers the second send, but fae is killed before hearing back.
    let stalled = daemon.stall_next_send();
    fae.send_and_approve(&peer, "second");
    let second_id = stalled.recv_timeout(TIMEOUT).expect("send reached daemon");
    fae.kill();
    assert_eq!(outcomes()[&second_id], Outcome::Unknown);

    // Run 2: the crash also tore the last audit line. Both are reported, then resolved.
    append(&audit_path, b"{\"event\":\"settlement\",\"logi");
    let mut fae = Robot::start(&args);
    let notice = fae.next_reply();
    assert!(notice.contains("removed 27 trailing bytes"), "{notice}");
    let notice = fae.next_reply();
    assert!(notice.contains("1 earlier DM(s)"), "{notice}");
    assert!(
        notice.contains(&format!("{second_id} to {peer}")),
        "{notice}"
    );
    assert_eq!(fae.command("/recall oolong"), recalled);
    // The recipient comes from the audit log.
    let reply = fae.command(&format!("/receipt {second_id}"));
    assert!(reply.contains("from unknown to committed"), "{reply}");
    fae.stop();

    // Run 3: nothing left to report, and the repaired log is still valid.
    let mut fae = Robot::start(&args);
    assert_eq!(fae.command("/recall oolong"), recalled);
    fae.stop();
    assert!(outcomes().values().all(|o| *o == Outcome::Committed));
    assert_eq!(daemon.delivered(), 2);

    let audit = std::fs::read_to_string(&audit_path).expect("audit");
    assert_eq!(audit.matches("torn_tail_recovered").count(), 1);
    let vault = std::fs::read(dir.path("vault.redb")).expect("vault");
    for text in ["oolong", "sk-abc"] {
        assert!(!audit.contains(text));
        assert!(!vault.windows(text.len()).any(|w| w == text.as_bytes()));
    }
}

#[test]
fn confirm_notes_asks_before_saving_and_a_paste_saves_nothing() {
    let dir = TempDir::new("confirm-notes");
    let daemon = FakeDaemon::start();
    let mut args = with_init(&args(&dir, &daemon.addr));
    args.push("--confirm-notes".to_owned());
    let peer = AgentId::from_bytes([0x42; 32]).to_hex();
    let mut fae = Robot::start(&args);

    for text in ["/remember pasted tea", &format!("/send {peer} pasted tea")] {
        let frames = fae.paste(text);
        let [Output::Reply { text: reply }] = frames.as_slice() else {
            panic!("expected one reply, got {frames:?}");
        };
        assert!(reply.as_str().contains("not run"), "{reply}");
    }

    // Declined, approved with the digest of something else, and dropped by the next request.
    let ask = fae.say("/remember declined tea");
    assert_eq!(
        fae.decide(ask, Choice::Decline),
        "Save this note? declined tea"
    );
    assert!(matches!(fae.next(), Output::Retract { .. }));
    assert_eq!(fae.next_reply(), "Not saved.");

    let Output::Ask { ask_id, .. } = fae.say("/remember forged tea") else {
        panic!("expected an ask");
    };
    fae.write(&Input::Decide {
        ask_id,
        via: Via::Typed,
        choice: Choice::Approve,
        shown_sha256: fae_io_v1::shown_sha256("Save this note? other tea"),
    });
    assert!(matches!(fae.next(), Output::Retract { .. }));
    assert!(fae.next_reply().starts_with("Not saved: "));

    let Output::Ask { ask_id: old, .. } = fae.say("/remember dropped tea") else {
        panic!("expected an ask");
    };
    let frames = fae.say_all("/recall tea");
    assert_eq!(frames[0], Output::Retract { ask_id: old });
    assert!(
        matches!(&frames[1..], [Output::Reply { text }] if text.as_str() == "Nothing found."),
        "{frames:?}"
    );

    let ask = fae.say("/remember approved tea");
    fae.decide(ask, Choice::Approve);
    assert!(fae.next_reply().starts_with("Remembered (id "));
    let recalled = fae.command("/recall tea");
    assert!(recalled.ends_with("approved tea"), "{recalled}");
    assert_eq!(recalled.lines().count(), 1, "{recalled}");
    assert_eq!(daemon.delivered(), 0);
    fae.stop();
}

const SENDER: AgentId = AgentId::from_bytes([8; 32]);

fn signer() -> SigningKey {
    SigningKey::from_bytes(&[9; 32])
}

/// DM payload carrying an envelope signed by `key` and claiming to be from `claimed`.
fn envelope_dm(key: &SigningKey, claimed: AgentId, id: &str, body: &str) -> Vec<u8> {
    let env = PeerEnvelope::sign(
        key,
        id.to_owned(),
        claimed,
        EnvelopeKind::DirectMessage,
        body.to_owned(),
    );
    let mut dm = ENVELOPE_DM_PREFIX.to_vec();
    dm.extend(serde_json::to_vec(&env).expect("json"));
    dm
}

fn genuine(id: &str, body: &str) -> Vec<u8> {
    envelope_dm(&signer(), SENDER, id, body)
}

/// Arguments that pin [`SENDER`]'s key.
fn with_pinned_sender(dir: &TempDir, args: &[String]) -> Vec<String> {
    let path = dir.path("peers.json");
    let key = AgentId::from_bytes(signer().verifying_key().to_bytes());
    write_private(
        &path,
        &format!(
            r#"{{"schema_version":1,"peers":[{{"agent_id":"{SENDER}","envelope_key":"{key}"}}]}}"#
        ),
    );
    [args, &["--pinned-keys".to_owned(), path]].concat()
}

fn accepted(id: &str, body: &str) -> String {
    format!("[untrusted peer {SENDER}, signed envelope {id}, direct message]: {body}")
}

fn replayed() -> String {
    format!("[untrusted peer {SENDER}, signed envelope that was already received; not shown again]")
}

/// Comes before what was read earlier, in short.
const ALREADY_READ: &str = "Already read, cut short:";
const NO_UNREAD: &str = "No unread messages.";

/// What `/inbox` shows if everything in it was read before.
fn all_read(lines: &[String]) -> Vec<String> {
    [&[NO_UNREAD.to_owned(), ALREADY_READ.to_owned()], lines].concat()
}

#[test]
fn inbox_envelope_replay_is_rejected_across_restarts_and_a_crash() {
    let dir = TempDir::new("replay");
    let daemon = FakeDaemon::start();
    let args = with_pinned_sender(&dir, &args(&dir, &daemon.addr));

    // Run 1: accepted once, and refused when the same stored DM is read again.
    daemon.receive(SENDER, &genuine("env-1", "hello once"));
    let mut fae = Robot::start(&with_init(&args));
    assert_eq!(fae.lines("/inbox"), [accepted("env-1", "hello once")]);
    assert_eq!(fae.lines("/inbox"), all_read(&[replayed()]));
    fae.stop();

    // Run 2: a new process still refuses it, whoever delivers it again, and accepts a
    // new one. Then it is killed without any chance to clean up.
    daemon.receive(SENDER, &genuine("env-1", "hello once"));
    daemon.receive(SENDER, &genuine("env-2", "hello twice"));
    let mut fae = Robot::start(&args);
    assert_eq!(
        fae.lines("/inbox"),
        [
            accepted("env-2", "hello twice"),
            replayed(),
            ALREADY_READ.to_owned(),
            replayed()
        ]
    );
    fae.kill();

    // Run 3: the crash lost nothing.
    let mut fae = Robot::start(&args);
    for _ in 0..3 {
        assert_eq!(fae.lines("/inbox"), all_read(&vec![replayed(); 3]));
    }

    // The second delivery of env-1 is the only real replay. Reading it, or anything else,
    // again leaves no trace.
    let audit = || std::fs::read_to_string(dir.path("robot.audit.jsonl")).expect("audit");
    assert_eq!(audit().matches("envelope_accepted").count(), 2);
    assert_eq!(audit().matches("replayed_envelope").count(), 1);
    assert!(!audit().contains("hello"));

    // An `x0xd` that gives no ids: still refused, and every rejection is audited.
    daemon.leave_out_ids();
    assert_eq!(fae.lines("/inbox"), vec![replayed(); 3]);
    assert_eq!(audit().matches("replayed_envelope").count(), 4);
    fae.stop();
}

#[test]
fn an_envelope_whose_display_was_interrupted_is_shown_again() {
    use std::process::{Command, Stdio};
    const COUNT: usize = 3;
    let dir = TempDir::new("interrupted");
    let daemon = FakeDaemon::start();
    let args = with_pinned_sender(&dir, &args(&dir, &daemon.addr));
    // More than a pipe holds, so fae cannot finish writing while nobody reads. Within what one
    // `/inbox` shows, that takes characters that the protocol has to escape.
    let body = |i: usize| format!("body {i} \\ ").repeat(2_100);
    for i in 0..COUNT {
        daemon.receive(SENDER, &genuine(&format!("env-{i}"), &body(i)));
    }
    let audited = |what: &str| {
        std::fs::read_to_string(dir.path("robot.audit.jsonl"))
            .unwrap_or_default()
            .matches(what)
            .count()
    };

    let mut child = Command::new(env!("CARGO_BIN_EXE_fae"))
        .args(with_init(&args))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn fae");
    writeln!(
        child.stdin.as_mut().expect("stdin"),
        r#"{{"type":"say","via":"typed","text":"/inbox"}}"#
    )
    .expect("write");
    let deadline = Instant::now() + TIMEOUT;
    while audited("envelope_accepted") < COUNT {
        assert!(Instant::now() < deadline, "envelopes were not accepted");
        std::thread::sleep(Duration::from_millis(10));
    }
    // Audited, and stuck before the end of the output.
    child.kill().expect("kill");
    child.wait().expect("wait");

    // Nothing was lost, and nothing counts as read.
    let mut fae = Robot::start(&args);
    let brief = fae.command("/brief");
    assert!(brief.contains("3 unread signed envelope(s)"), "{brief}");
    let shown: String = fae
        .lines("/inbox")
        .iter()
        .map(|line| line.split_once("]: ").expect("label").1.to_owned())
        .collect();
    let bodies: String = (0..COUNT).rev().map(body).collect();
    assert_eq!(shown, bodies.replace('\\', "\\\\"));
    // Killed right after `Ready`: by then it is recorded.
    fae.kill();
    let mut fae = Robot::start(&args);
    assert_eq!(fae.lines("/inbox"), all_read(&vec![replayed(); COUNT]));
    assert_eq!(fae.command("/brief"), "Nothing needs your attention.");
    fae.stop();
    // Two records for one id are the trace of the interruption, not of a replay.
    assert_eq!(audited("envelope_accepted"), 2 * COUNT);
    assert_eq!(audited("envelope_rejected"), 0);
}

#[test]
fn brief_lists_only_what_inbox_has_not_shown() {
    const NOTHING: &str = "Nothing needs your attention.";
    let dir = TempDir::new("unread");
    let daemon = FakeDaemon::start();
    let args = with_pinned_sender(&dir, &args(&dir, &daemon.addr));
    let line = |text: &str| format!("- Recent DM from [untrusted peer {SENDER}]: {text}");
    daemon.receive(SENDER, b"first");
    daemon.receive(SENDER, &genuine("env-1", "sealed"));
    daemon.receive(SENDER, &[ENVELOPE_DM_PREFIX, b"damaged"].concat());

    let mut fae = Robot::start(&with_init(&args));
    let sealed = "- 2 unread signed envelope(s); read with /inbox";
    let brief = format!("Brief:\n{sealed}\n{}", line("first"));
    // A brief does not mark anything as read.
    for _ in 0..2 {
        assert_eq!(fae.command("/brief"), brief);
    }
    let inbox = fae.lines("/inbox");
    assert_eq!(inbox.len(), 3);
    assert_eq!(fae.command("/brief"), NOTHING);
    fae.stop();

    // Also after a restart, where only the new one is listed.
    let mut fae = Robot::start(&args);
    assert_eq!(fae.command("/brief"), NOTHING);
    daemon.receive(SENDER, b"second");
    assert_eq!(fae.command("/brief"), format!("Brief:\n{}", line("second")));
    // `/inbox` lists what was read after it, rejections included, without auditing them again.
    let again = fae.lines("/inbox");
    assert_eq!(again[0], format!("[untrusted peer {SENDER}]: second"));
    assert_eq!(again[1], ALREADY_READ);
    assert_eq!(again[2..], [inbox[0].clone(), replayed(), inbox[2].clone()]);
    assert_eq!(fae.command("/brief"), NOTHING);
    let audit = std::fs::read_to_string(dir.path("robot.audit.jsonl")).expect("audit");
    assert_eq!(audit.matches("invalid_json").count(), 1);
    assert_eq!(audit.lines().count(), 2, "{audit}");

    // Without ids there is no telling, so everything counts as unread.
    daemon.leave_out_ids();
    let brief = fae.command("/brief");
    assert!(brief.contains(sealed), "{brief}");
    assert!(brief.contains(&line("first")), "{brief}");
    fae.stop();

    let vault = std::fs::read(dir.path("vault.redb")).expect("vault");
    let id = dm_id(0);
    let raw = AgentId::parse(&id).expect("hex");
    for needle in [id.as_bytes(), raw.as_bytes()] {
        assert!(!vault.windows(needle.len()).any(|w| w == needle));
    }
}

#[test]
fn inbox_never_shows_a_rejected_envelope() {
    let dir = TempDir::new("forged");
    let daemon = FakeDaemon::start();
    let plain_args = args(&dir, &daemon.addr);
    let args = with_pinned_sender(&dir, &plain_args);
    let stranger = AgentId::from_bytes([7; 32]);
    let other_key = SigningKey::from_bytes(&[10; 32]);
    let tampered = String::from_utf8(genuine("env-1", "SECRETBODY"))
        .expect("utf8")
        .replace("SECRETBODY", "SECRETBODy");
    let truncated = [ENVELOPE_DM_PREFIX, b"{\"body\":\"SECRETBODY\""].concat();

    daemon.receive(SENDER, tampered.as_bytes());
    daemon.receive(
        SENDER,
        &envelope_dm(&other_key, SENDER, "env-1", "SECRETBODY"),
    );
    // Genuinely signed, but delivered by somebody else.
    daemon.receive(stranger, &genuine("env-1", "SECRETBODY"));
    daemon.receive(
        stranger,
        &envelope_dm(&other_key, stranger, "env-1", "SECRETBODY"),
    );
    daemon.receive(SENDER, &truncated);
    daemon.receive(SENDER, b"just a plain message");
    // None of the forgeries used up the id.
    daemon.receive(SENDER, &genuine("env-1", "the real one"));

    let mut fae = Robot::start(&with_init(&args));
    let lines = fae.lines("/inbox");
    let rejected = |who, why| format!("[untrusted peer {who}, envelope rejected: {why}");
    for (line, expected) in lines.iter().rev().zip([
        rejected(SENDER, "invalid Ed25519 signature]"),
        rejected(SENDER, "invalid Ed25519 signature]"),
        rejected(stranger, "envelope sender does not match transport sender]"),
        rejected(stranger, "no pinned verification key for sender]"),
        rejected(SENDER, "invalid JSON"),
        format!("[untrusted peer {SENDER}]: just a plain message"),
        accepted("env-1", "the real one"),
    ]) {
        assert!(line.starts_with(&expected), "{line}");
    }
    assert_eq!(lines.len(), 7);
    assert!(!lines.concat().contains("SECRETBOD"));
    fae.stop();

    // Without pinned keys, plain DMs still work and every envelope is refused.
    daemon.leave_out_ids();
    let mut fae = Robot::start(&plain_args);
    let lines = fae.lines("/inbox");
    assert_eq!(lines.len(), 7);
    let unpinned = lines
        .iter()
        .filter(|r| r.contains("no pinned verification key"));
    assert_eq!(unpinned.count(), 4);
    assert!(lines.iter().any(|r| r.ends_with("just a plain message")));
    assert!(!lines.concat().contains("the real one"));
    fae.stop();
}

#[test]
fn a_long_envelope_is_shown_in_full() {
    let dir = TempDir::new("long");
    let daemon = FakeDaemon::start();
    let args = with_pinned_sender(&dir, &args(&dir, &daemon.addr));
    // Enough plain DMs to overflow one reply come first.
    let chatter = |i: usize| format!("{i} {}", "chatter ".repeat(30));
    for i in 0..30 {
        daemon.receive(SENDER, chatter(i).as_bytes());
    }
    let body: String = (0..3000).map(|i| format!("é{i} ")).collect();
    daemon.receive(SENDER, &genuine("env-long", &body));
    let mut fae = Robot::start(&with_init(&args));

    let replies = fae.replies("/inbox");
    assert!(replies.len() > 3);
    assert!(replies.iter().all(|r| r.len() <= 4096));
    let lines = replies.iter().flat_map(|r| r.lines());
    let (envelope, plain): (Vec<&str>, Vec<&str>) =
        lines.partition(|line| line.contains("signed envelope env-long"));
    let all: Vec<String> = (0..30)
        .rev()
        .map(|i| format!("[untrusted peer {SENDER}]: {}", chatter(i)))
        .collect();
    assert_eq!(plain, all, "every plain DM, newest first and unbroken");
    let shown: String = envelope
        .iter()
        .map(|line| {
            assert!(line.starts_with(&format!(
                "[untrusted peer {SENDER}, signed envelope env-long, "
            )));
            line.split_once("]: ").expect("label").1
        })
        .collect();
    assert_eq!(shown, body);
    fae.stop();
}

#[test]
fn pinned_keys_fail_closed_at_startup() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("pinned");
    let full = with_init(&with_pinned_sender(&dir, &args(&dir, "127.0.0.1:12700")));
    let peers = dir.path("peers.json");
    let without_vault = [
        "--jsonl",
        "--transport",
        "x0x",
        "--audit",
        &dir.path("a.audit.jsonl"),
        "--pinned-keys",
        &peers,
    ]
    .map(str::to_owned);

    // Without a vault, replay protection would end with the process.
    assert!(startup_error(&without_vault).contains("require --vault"));
    let saved = std::fs::read_to_string(&peers).expect("read");
    write_private(&peers, &saved.replace("agent_id", "agent"));
    let err = startup_error(&full);
    assert!(err.contains("pinned keys file: invalid JSON"), "{err}");
    write_private(&peers, &saved);
    std::fs::set_permissions(&peers, std::fs::Permissions::from_mode(0o644)).expect("chmod");
    assert!(startup_error(&full).contains("insecure file"));
    std::fs::remove_file(&peers).expect("remove");
    assert!(startup_error(&full).contains("not found"));
    // Nothing was created by any failed start.
    assert_eq!(std::fs::read_dir(&dir.0).expect("dir").count(), 0);

    // Names alone need no vault.
    write_private(
        &peers,
        &format!(r#"{{"schema_version":1,"peers":[{{"agent_id":"{SENDER}","name":"Eve"}}]}}"#),
    );
    Robot::start(&without_vault).stop();
}

#[test]
fn startup_fails_closed() {
    let dir = TempDir::new("closed");
    let args = args(&dir, "127.0.0.1:12700");
    let audit_path = dir.path("robot.audit.jsonl");

    // A missing vault is an error, and nothing is created, unless asked for.
    startup_error(&args);
    assert_eq!(std::fs::read_dir(&dir.0).expect("dir").count(), 0);
    Robot::start(&with_init(&args)).stop();
    // `--init-vault` on an existing vault just opens it.
    Robot::start(&with_init(&args)).stop();

    // With the vault present, a missing key is never replaced by a new one.
    let key = dir.path("vault.key");
    let saved = dir.path("saved.key");
    std::fs::rename(&key, &saved).expect("move key");
    assert!(startup_error(&with_init(&args)).contains("vault key file"));
    assert!(!std::path::Path::new(&key).exists());
    fae_vault::VaultKey::generate_to_file(std::path::Path::new(&key)).expect("other key");
    assert!(startup_error(&args).contains("wrong vault key"));
    std::fs::rename(&saved, &key).expect("restore key");

    // Damage before the last line of the audit log is not repaired.
    append(&audit_path, b"garbage\n");
    let before = std::fs::read(&audit_path).expect("audit");
    assert!(startup_error(&args).contains("reconcile audit log"));
    assert_eq!(std::fs::read(&audit_path).expect("audit"), before);
}
