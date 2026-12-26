//! Reading and sending messages with the real `fae --jsonl` binary against a fake `x0xd`:
//! what `/inbox` shows, what then counts as read, and sending to people by name.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ed25519_dalek::SigningKey;
use fae_gate::{EnvelopeKind, PeerEnvelope};
use fae_io_v1::{Choice, Output};
use fae_membrane::AgentId;
use fae_x0x::ENVELOPE_DM_PREFIX;

const ANN: AgentId = AgentId::from_bytes([0x41; 32]);
const ANN_SMITH: AgentId = AgentId::from_bytes([0x42; 32]);
const STRANGER: AgentId = AgentId::from_bytes([0x43; 32]);

const NOTHING: &str = "Nothing needs your attention.";
const INCOMPLETE: &str = "The list of messages is incomplete, because x0xd ";
/// The largest payload that `x0xd` accepts.
const LARGEST: usize = 49_152;

struct Setup {
    dir: TempDir,
    daemon: FakeDaemon,
    args: Vec<String>,
}

/// Ann's envelope key.
fn signer() -> SigningKey {
    SigningKey::from_bytes(&[9; 32])
}

fn setup(name: &str) -> Setup {
    let dir = TempDir::new(name);
    let daemon = FakeDaemon::start();
    let peers = dir.path("peers.json");
    let key = AgentId::from_bytes(signer().verifying_key().to_bytes());
    write_private(
        &peers,
        &format!(
            r#"{{"schema_version":1,"peers":[
                {{"agent_id":"{ANN}","name":"Ann","envelope_key":"{key}"}},
                {{"agent_id":"{ANN_SMITH}","name":"Ann Smith"}}]}}"#
        ),
    );
    let mut args = args(&dir, &daemon.addr);
    // Creates the vault on the first start, and changes nothing later.
    args.extend(["--pinned-keys", &peers, "--init-vault"].map(str::to_owned));
    Setup { dir, daemon, args }
}

impl Setup {
    /// How often `event` is in the audit log.
    fn audited(&self, event: &str) -> usize {
        std::fs::read_to_string(self.dir.path("robot.audit.jsonl"))
            .expect("audit")
            .matches(event)
            .count()
    }
}

fn envelope(id: &str, body: &str) -> Vec<u8> {
    let envelope = PeerEnvelope::sign(
        &signer(),
        id.to_owned(),
        ANN,
        EnvelopeKind::DirectMessage,
        body.to_owned(),
    );
    let json = serde_json::to_vec(&envelope).expect("json");
    [ENVELOPE_DM_PREFIX, &json].concat()
}

/// `text` as `/inbox` shows it, from somebody without a name.
fn from_stranger(text: &str) -> String {
    format!("[untrusted peer {STRANGER}]: {text}")
}

/// The text in `lines`, all of which must be labelled as coming from [`STRANGER`].
fn unlabelled(lines: &[String]) -> String {
    let label = format!("[untrusted peer {STRANGER}");
    lines
        .iter()
        .map(|line| {
            assert!(line.starts_with(&label), "{line}");
            line.split_once("]: ").expect("label").1
        })
        .collect()
}

#[test]
fn an_oversized_event_is_reported_and_hides_no_other_message() {
    for place in 0..3 {
        let s = setup(&format!("oversized-{place}"));
        // Words, because one long token would be redacted.
        let largest = &"word ".repeat(LARGEST)[..LARGEST];
        let mut dms = vec!["one".as_bytes(), largest.as_bytes()];
        let too_large = vec![b'x'; 100_000];
        dms.insert(place, &too_large);
        for dm in dms {
            s.daemon.receive(STRANGER, dm);
        }
        let mut fae = Robot::start(&s.args);
        let skipped = "1 event(s) from x0xd were too large to read, and were skipped. Any of them may be a message.";
        assert!(fae.command("/brief").contains(skipped));
        let lines = fae.lines("/inbox");
        assert_eq!(lines[0], skipped);
        assert_eq!(lines.last(), Some(&from_stranger("one")));
        assert_eq!(unlabelled(&lines[1..lines.len() - 1]), *largest);
        // Everything that could be read was, but something may be missing.
        assert_eq!(fae.command("/brief"), skipped);
        fae.stop();
    }
}

#[test]
fn a_list_that_was_cut_short_is_never_taken_for_all_there_is() {
    // At the same time, because each waits for its own timeout.
    std::thread::scope(|scope| {
        for (ending, why) in [
            (Ending::Stalls, "stopped sending before the end"),
            (Ending::Drops, "closed the connection before the end"),
            (Ending::Pings, "took too long to send them all"),
        ] {
            scope.spawn(move || {
                let s = setup(&format!("cut-short-{ending:?}"));
                s.daemon.end_events_with(ending);
                let incomplete = format!("{INCOMPLETE}{why}. Try again.");
                // What did arrive is shown all the same.
                s.daemon.receive(STRANGER, b"hi");
                let mut fae = Robot::start(&s.args);
                assert_eq!(
                    fae.lines("/inbox"),
                    [incomplete.clone(), from_stranger("hi")]
                );
                assert_eq!(fae.command("/brief"), incomplete);
                // And nothing is said once all of it arrives.
                s.daemon.end_events_with(Ending::Live);
                assert_eq!(fae.command("/brief"), NOTHING);
                fae.stop();
            });
        }
    });
}

#[test]
fn a_long_message_is_shown_whole_and_then_counts_as_read() {
    let s = setup("long-text");
    let text: String = (0..1000).map(|i| format!("é{i:03} ")).collect();
    assert_eq!(text.chars().count(), 5000);
    // One that has to be escaped, and a secret, which is withheld in full text too.
    s.daemon.receive(STRANGER, text.as_bytes());
    s.daemon.receive(STRANGER, "a\n[ok]\u{202e}b".as_bytes());
    s.daemon.receive(STRANGER, b"my password=hunter2");

    let mut fae = Robot::start(&s.args);
    assert!(fae.command("/brief").contains("é000 "));
    let lines = fae.lines("/inbox");
    assert!(!lines.concat().contains("hunter2"), "{lines:?}");
    assert_eq!(lines[1], from_stranger("a\\n[ok]\\u{202e}b"));
    assert!(lines.len() > 3);
    assert_eq!(unlabelled(&lines[2..]), text);
    assert_eq!(fae.command("/brief"), NOTHING);
    fae.stop();

    let mut fae = Robot::start(&s.args);
    assert_eq!(fae.command("/brief"), NOTHING);
    // Now only the beginning of it, unless asked for that peer.
    let again = fae.lines("/inbox");
    assert_eq!(again[0], "No unread messages.");
    let start: String = text.chars().take(256).collect();
    assert_eq!(again.last(), Some(&from_stranger(&format!("{start}..."))));
    assert_eq!(fae.lines(&format!("/inbox {STRANGER}")), lines);
    fae.stop();
}

#[test]
fn what_does_not_fit_stays_unread_and_its_envelopes_unopened() {
    let s = setup("budget");
    let body = |i: usize| format!("{i} {}", "word ".repeat(4_000));
    // Six of about 20 kB each. Three fit at a time.
    for i in 0..6 {
        if i % 2 == 0 {
            s.daemon
                .receive(ANN, &envelope(&format!("env-{i}"), &body(i)));
        } else {
            s.daemon.receive(STRANGER, body(i).as_bytes());
        }
    }
    let numbers = |lines: &[String]| -> Vec<usize> {
        let starts = lines.iter().filter(|line| !line.contains(", continued]: "));
        starts
            .filter_map(|line| line.split_once("]: ")?.1.split_once(' ')?.0.parse().ok())
            .collect()
    };
    let mut fae = Robot::start(&s.args);
    let lines = fae.lines("/inbox");
    assert_eq!(numbers(&lines), [5, 4, 3]);
    let more = "3 more unread message(s) did not fit. Run /inbox again to see them.";
    assert_eq!(lines.last().map(String::as_str), Some(more));
    assert_eq!(s.audited("envelope_accepted"), 1);
    let brief = fae.command("/brief");
    assert!(brief.contains("2 unread signed envelope(s)"), "{brief}");
    assert!(brief.contains(": 1 word"), "{brief}");
    assert!(!brief.contains(": 3 word"), "{brief}");
    fae.kill();

    // Also in another process.
    let mut fae = Robot::start(&s.args);
    let lines = fae.lines("/inbox");
    assert_eq!(numbers(&lines)[..3], [2, 1, 0]);
    assert!(!lines.concat().contains("did not fit"));
    assert_eq!(s.audited("envelope_accepted"), 3);
    assert_eq!(s.audited("envelope_rejected"), 0);
    assert_eq!(fae.command("/brief"), NOTHING);

    // Without ids nothing can be marked as read, so there is no next time for the rest.
    s.daemon.leave_out_ids();
    for _ in 0..2 {
        let lines = fae.lines("/inbox");
        let last = lines.last().expect("a line");
        assert!(last.contains("will not be shown"), "{last}");
    }
    fae.stop();
}

#[test]
fn of_two_dms_with_the_same_envelope_the_newer_is_the_replay() {
    let s = setup("same-envelope");
    s.daemon
        .receive_at(ANN, 1_798_207_380_000, &envelope("env-1", "once"));
    s.daemon
        .receive_at(ANN, 1_798_207_440_000, &envelope("env-1", "once"));
    let mut fae = Robot::start(&s.args);
    let label = "[untrusted peer \"Ann\", agent 41414141..., 2026-12-25 14:";
    assert_eq!(
        fae.lines("/inbox"),
        [
            format!("{label}04 UTC, signed envelope that was already received; not shown again]"),
            format!("{label}03 UTC, signed envelope env-1, direct message]: once"),
        ]
    );
    fae.stop();
}

#[test]
fn the_older_dm_with_the_same_envelope_counts_even_if_only_the_newer_fits() {
    let s = setup("same-envelope-later");
    let sealed = envelope("env-1", &"once ".repeat(6_000));
    s.daemon.receive_at(ANN, 1_798_207_380_000, &sealed);
    s.daemon.receive(STRANGER, "word ".repeat(8_000).as_bytes());
    s.daemon.receive_at(ANN, 1_798_207_440_000, &sealed);

    // The newest would fit first, but it waits for the oldest.
    let mut fae = Robot::start(&s.args);
    let lines = fae.lines("/inbox");
    let more = "2 more unread message(s) did not fit. Run /inbox again to see them.";
    assert_eq!(lines.last().map(String::as_str), Some(more));
    unlabelled(&lines[..lines.len() - 1]);
    assert_eq!(s.audited("envelope_accepted"), 0);
    assert_eq!(s.audited("replayed_envelope"), 0);
    fae.stop();

    let mut fae = Robot::start(&s.args);
    let lines = fae.lines("/inbox");
    let label = "[untrusted peer \"Ann\", agent 41414141..., 2026-12-25 14:";
    assert_eq!(
        lines[0],
        format!("{label}04 UTC, signed envelope that was already received; not shown again]")
    );
    let genuine = format!("{label}03 UTC, signed envelope env-1, direct message]: once ");
    assert!(lines[1].starts_with(&genuine), "{}", lines[1]);
    assert_eq!(s.audited("envelope_accepted"), 1);
    assert_eq!(s.audited("replayed_envelope"), 1);
    assert_eq!(fae.command("/brief"), NOTHING);
    fae.stop();
}

#[test]
fn sent_messages_do_not_crowd_out_received_ones() {
    let s = setup("sent-rows");
    for i in 0..110 {
        s.daemon.receive(STRANGER, format!("in {i}").as_bytes());
        for _ in 0..3 {
            s.daemon.sent(STRANGER, b"out");
        }
    }
    let mut fae = Robot::start(&s.args);
    let newest: Vec<String> = (10..110)
        .rev()
        .map(|i| from_stranger(&format!("in {i}")))
        .collect();
    // The first ten can never be shown, so it says that they are there.
    let older = older(10);
    let lines = fae.lines("/inbox");
    assert_eq!(lines[0], older);
    assert_eq!(lines[1..], newest);
    // A few of those that were read before, newest first.
    let none = "No unread messages among those that Fae could look at.";
    let mut again = vec![&older[..], none, "Already read, cut short:"];
    again.extend(newest[..5].iter().map(String::as_str));
    assert_eq!(fae.lines("/inbox"), again);
    assert_eq!(
        fae.lines("/inbox Ann"),
        [
            &older[..],
            "No messages from \"Ann\", agent 41414141... among those that Fae could look at."
        ]
    );
    // Everything else was read, but that is no all-clear.
    assert_eq!(fae.command("/brief"), older);
    fae.stop();
}

/// What is said about `count` received messages that are too old to be looked at.
fn older(count: usize) -> String {
    format!("The list of messages may be incomplete: {count} older received message(s) that may be unread are not among the newest 100, which are all that Fae looks at.")
}

#[test]
fn older_messages_that_were_read_are_not_reported() {
    let s = setup("older-read");
    let receive = |range: std::ops::Range<usize>| {
        for i in range {
            s.daemon.receive(STRANGER, format!("in {i}").as_bytes());
        }
    };
    // The oldest 20 are read, and then 100 more come and are read.
    let mut fae = Robot::start(&s.args);
    receive(0..20);
    assert_eq!(fae.lines("/inbox").len(), 20);
    receive(20..120);
    assert_eq!(fae.lines("/inbox")[0], from_stranger("in 119"));
    for _ in 0..2 {
        assert_eq!(fae.command("/brief"), NOTHING);
        assert_eq!(fae.lines("/inbox")[0], "No unread messages.");
        // Also in another process, which knows it from the vault.
        fae.stop();
        fae = Robot::start(&s.args);
    }

    // One of them without an id, or with one that was never shown: it may be unread.
    let unknown = [None, Some("ab".repeat(32))];
    for id in unknown {
        s.daemon.set_id(7, id);
        assert_eq!(fae.command("/brief"), older(1));
        assert_eq!(fae.lines("/inbox")[0], older(1));
    }
    // The same DM again, among those left out and among those kept, counts once or not at all.
    s.daemon.set_id(8, Some("ab".repeat(32)));
    assert_eq!(fae.command("/brief"), older(1));
    s.daemon.set_id(60, Some("ab".repeat(32)));
    let brief = fae.command("/brief");
    assert!(brief.ends_with("]: in 60"), "{brief}");
    for i in [7, 8, 60] {
        s.daemon.set_id(i, Some(dm_id(i)));
    }
    assert_eq!(fae.command("/brief"), NOTHING);

    // A message that nobody has read and that is pushed out is reported.
    receive(120..121);
    receive(121..221);
    assert_eq!(fae.lines("/inbox")[0], older(1));
    assert_eq!(fae.command("/brief"), older(1));
    fae.stop();
}

#[test]
fn only_received_messages_can_be_too_old_to_be_looked_at() {
    let s = setup("window");
    for _ in 0..100 {
        s.daemon.receive(STRANGER, b"in");
    }
    for _ in 0..399 {
        s.daemon.sent(STRANGER, b"out");
    }
    let mut fae = Robot::start(&s.args);
    // All 499 of them were looked at.
    assert_eq!(fae.lines("/inbox"), vec![from_stranger("in"); 100]);
    assert_eq!(fae.command("/brief"), NOTHING);
    // From 500 on `x0xd` may have more than it sends, whoever sent them.
    let full = "The list of messages may be incomplete: x0xd sent 500 stored messages, received and sent, which is the most that it sends. If it has older ones, some of them may be unread.";
    for _ in 0..2 {
        s.daemon.sent(STRANGER, b"out");
        assert_eq!(fae.command("/brief"), full);
        assert_eq!(fae.lines("/inbox")[0], full);
    }
    s.daemon.receive(STRANGER, b"new");
    // By now 2 of the 101 that were received are beyond the 500.
    let brief = fae.command("/brief");
    assert!(brief.contains("]: new\n"), "{brief}");
    assert!(brief.ends_with(full), "{brief}");
    fae.stop();
}

#[test]
fn messages_are_sent_and_found_by_name() {
    let s = setup("names");
    let mut fae = Robot::start(&s.args);
    for (command, name, id, text) in [
        ("/send Ann hi", "Ann", ANN, "hi"),
        ("/send ann   Smithy says hi", "Ann", ANN, "Smithy says hi"),
        ("/send ann smith hi", "Ann Smith", ANN_SMITH, "hi"),
        (&format!("/send {ANN} hi"), "Ann", ANN, "hi"),
    ] {
        let ask = fae.say(command);
        assert_eq!(
            fae.decide(ask, Choice::Approve),
            format!("Send DM to \"{name}\", agent {id} (compartment: dm): {text}")
        );
        assert!(fae.next_reply().contains("outcome=committed"));
        assert_eq!(s.daemon.last_sent(), Some((id.to_hex(), text.to_owned())));
    }
    // Somebody without a name is shown as before.
    let ask = fae.say(&format!("/send {STRANGER} hi"));
    assert_eq!(
        fae.decide(ask, Choice::Decline),
        format!("Send DM to {STRANGER} (compartment: dm): hi")
    );
    assert!(matches!(fae.next(), Output::Retract { .. }));
    fae.next_reply();

    let sent = s.daemon.delivered();
    for (command, why) in [
        ("/send Bob hi", "Unknown recipient"),
        ("/send Anna hi", "Unknown recipient"),
        ("/send Ann-Marie hi", "Unknown recipient"),
        ("/send 41414141 hi", "Unknown recipient"),
        (&format!("/send {ANN}0 hi"), "Unknown recipient"),
        // Not "Smith" to Ann.
        ("/send Ann Smith", "Usage"),
        ("/send Ann  Smith hi", "Ambiguous recipient"),
        ("/send Ann", "Usage"),
        ("/send Ann, hi", "Usage"),
        (&format!("/send {ANN}"), "Usage"),
    ] {
        let reply = fae.command(command);
        assert!(reply.starts_with(why), "{command}: {reply}");
        assert!(reply.ends_with("Nothing was sent."), "{command}: {reply}");
    }
    assert_eq!(s.daemon.delivered(), sent);

    // The receipt of the third one.
    let audit = std::fs::read_to_string(s.dir.path("robot.audit.jsonl")).expect("audit");
    let id = audit
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("json"))
        .find(|record| record["recipient"] == ANN_SMITH.to_hex())
        .expect("intent")["logical_id"]
        .as_str()
        .expect("id")
        .to_owned();
    let delivered = format!("Receipt for {id} to {ANN_SMITH}: status=delivered");
    for who in ["", " ANN SMITH", &format!(" {ANN_SMITH}")] {
        assert_eq!(fae.command(&format!("/receipt {id}{who}")), delivered);
    }
    let reply = fae.command(&format!("/receipt {id} Ann"));
    assert!(reply.starts_with("No receipt for"), "{reply}");
    assert!(fae
        .command(&format!("/receipt {id} Ann Smith too"))
        .starts_with("Unknown peer"));

    // Reading by name, whether read before or not.
    s.daemon.receive(ANN, b"from Ann");
    s.daemon.receive(ANN_SMITH, b"from Ann Smith");
    let from_ann = ["[untrusted peer \"Ann\", agent 41414141...]: from Ann"];
    for who in ["ann", "Ann", &ANN.to_hex()] {
        assert_eq!(fae.lines(&format!("/inbox {who}")), from_ann);
    }
    let brief = fae.command("/brief");
    assert!(!brief.contains("from Ann\n"), "{brief}");
    assert!(brief.ends_with("[untrusted peer \"Ann Smith\", agent 42424242...]: from Ann Smith"));
    assert_eq!(
        fae.command(&format!("/inbox {STRANGER}")),
        format!("No messages from {STRANGER} among the last 100 that were received.")
    );
    assert!(fae.command("/inbox Bob").starts_with("Unknown peer"));
    // A pasted command is still not run, whomever it names.
    let frames = fae.paste("/send Ann hi");
    assert!(
        matches!(&frames[..], [Output::Reply { text }] if text.as_str().contains("not run")),
        "{frames:?}"
    );
    assert_eq!(s.daemon.delivered(), sent);
    fae.stop();
}
