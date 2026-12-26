//! Open loops, deleting, `/peers` and `/status` with the real `fae --jsonl` binary against a
//! fake `x0xd`, across restarts.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ed25519_dalek::SigningKey;
use fae_io_v1::{Choice, Input, Output, Via};
use fae_membrane::AgentId;

const NOTHING: &str = "Nothing needs your attention.";
const NO_LOOPS: &str = "No open loops.";

struct Setup {
    dir: TempDir,
    _daemon: FakeDaemon,
    args: Vec<String>,
}

fn setup(name: &str) -> Setup {
    let dir = TempDir::new(&format!("memory-{name}"));
    let daemon = FakeDaemon::start();
    let args = with_init(&args(&dir, &daemon.addr));
    Setup {
        dir,
        _daemon: daemon,
        args,
    }
}

impl Setup {
    fn start(&self) -> Robot {
        Robot::start(&self.args)
    }

    fn asking(&self) -> Robot {
        Robot::start(&[&self.args[..], &["--confirm-notes".to_owned()]].concat())
    }

    fn audit(&self) -> String {
        std::fs::read_to_string(self.dir.path("robot.audit.jsonl")).expect("audit")
    }

    /// How many finished writes of the kind `op` are in the audit log.
    fn settled(&self, op: &str) -> usize {
        let settled = format!(r#""local_write_settled","op":"{op}""#);
        self.audit().matches(&settled).count()
    }
}

/// The id in a reply such as "Remembered (id …).".
fn id_in(reply: &str) -> String {
    let (_, rest) = reply.split_once("(id ").expect(reply);
    rest[..32].to_owned()
}

fn approve(fae: &mut Robot, command: &str) -> (String, String) {
    let ask = fae.say(command);
    let shown = fae.decide(ask, Choice::Approve);
    (shown, fae.next_reply())
}

#[test]
fn open_loops_last_until_they_are_closed() {
    let s = setup("loops");
    for (command, op, closed) in [
        ("/done", "resolve_loop", "Done"),
        ("/cancel", "cancel_loop", "Cancelled"),
    ] {
        let mut fae = s.start();
        assert_eq!(fae.command("/loops"), NO_LOOPS);
        let id = id_in(&fae.command("/loop Follow up with Ann"));
        let listed = format!("[{id}] Follow up with Ann");
        let brief = "Brief:\n- Follow up with Ann";
        for _ in 0..2 {
            assert_eq!(fae.command("/loops"), listed);
            assert_eq!(fae.command("/brief"), brief);
            fae.stop();
            fae = s.start();
        }

        assert_eq!(
            fae.command(&format!("{command} {id}")),
            format!("{closed} (id {id}).")
        );
        for _ in 0..2 {
            assert_eq!(fae.command("/loops"), NO_LOOPS);
            assert_eq!(fae.command("/brief"), NOTHING);
            fae.stop();
            fae = s.start();
        }
        // It cannot be closed twice, either way.
        for again in ["/done", "/cancel"] {
            let reply = fae.command(&format!("{again} {id}"));
            assert!(reply.starts_with("That loop "), "{reply}");
            assert!(reply.ends_with("Nothing was changed."), "{reply}");
        }
        assert_eq!(s.settled(op), 1);
        fae.stop();
    }
    assert_eq!(s.settled("open_loop"), 2);
    assert!(!s.audit().contains("Ann"));
}

#[test]
fn with_confirm_notes_loops_are_saved_and_closed_only_if_approved() {
    let s = setup("loops-asked");
    let mut fae = s.asking();
    let declined = |fae: &mut Robot, command: &str, expected: &str| {
        let ask = fae.say(command);
        assert_eq!(fae.decide(ask, Choice::Decline), expected);
        assert!(matches!(fae.next(), Output::Retract { .. }));
        fae.next_reply()
    };
    let save = "Save this open loop? Call Ann";
    assert_eq!(declined(&mut fae, "/loop Call Ann", save), "Not saved.");
    assert_eq!(fae.command("/loops"), NO_LOOPS);
    assert_eq!(s.audit(), "");

    let (shown, reply) = approve(&mut fae, "/loop Call Ann");
    assert_eq!(shown, save);
    let id = id_in(&reply);
    for (command, question) in [
        ("/done", "Mark this open loop as done?"),
        ("/cancel", "Cancel this open loop?"),
    ] {
        let command = format!("{command} {id}");
        let Output::Ask { shown, .. } = fae.say(&command) else {
            panic!("expected an ask");
        };
        assert!(
            shown.as_str().starts_with(&format!("{question} [{id}, ")),
            "{shown}"
        );
        assert!(shown.as_str().ends_with("] Call Ann"), "{shown}");
        // The next request drops the question.
        let frames = fae.say_all("/loops");
        assert!(matches!(frames[0], Output::Retract { .. }), "{frames:?}");
        assert_eq!(declined(&mut fae, &command, shown.as_str()), "Not changed.");
        assert_eq!(fae.command("/loops"), format!("[{id}] Call Ann"));
    }
    let (_, reply) = approve(&mut fae, &format!("/done {id}"));
    assert_eq!(reply, format!("Done (id {id})."));
    assert_eq!(fae.command("/loops"), NO_LOOPS);
    assert_eq!((s.settled("open_loop"), s.settled("resolve_loop")), (1, 1));
    fae.stop();
}

#[test]
fn notes_and_loops_are_deleted_only_if_approved() {
    let s = setup("forget");
    // Without `--confirm-notes`, and it asks all the same.
    let mut fae = s.start();
    let note = id_in(&fae.command("/remember scratch tea"));
    let open = id_in(&fae.command("/loop scratch call"));
    for (id, what, text) in [
        (&note, "note", "scratch tea"),
        (&open, "open loop", "scratch call"),
    ] {
        let command = format!("/forget {id}");
        let before = s.audit();
        let Output::Ask {
            ask_id,
            shown,
            shown_sha256,
        } = fae.say(&command)
        else {
            panic!("expected an ask");
        };
        assert!(!ask_id.as_str().starts_with("note-"), "{ask_id}");
        assert_eq!(shown_sha256, fae_io_v1::shown_sha256(shown.as_str()));
        let start = format!("Delete this {what} for good? [{id}, saved ");
        assert!(shown.as_str().starts_with(&start), "{shown}");
        assert!(shown.as_str().ends_with(&format!("] {text}")), "{shown}");
        fae.write(&Input::Decide {
            ask_id,
            via: Via::Speech,
            choice: Choice::Approve,
            shown_sha256,
        });
        assert!(matches!(fae.next(), Output::Retract { .. }));
        assert!(fae.next_reply().starts_with("Nothing was deleted: "));

        let Output::Ask { ask_id, .. } = fae.say(&command) else {
            panic!("expected an ask");
        };
        fae.write(&Input::Decide {
            ask_id,
            via: Via::Typed,
            choice: Choice::Approve,
            shown_sha256: fae_io_v1::shown_sha256("something else"),
        });
        assert!(matches!(fae.next(), Output::Retract { .. }));
        assert!(fae.next_reply().starts_with("Nothing was deleted: "));

        let ask = fae.say(&command);
        fae.decide(ask, Choice::Decline);
        assert!(matches!(fae.next(), Output::Retract { .. }));
        assert_eq!(fae.next_reply(), "Nothing was deleted.");
        for frames in [fae.paste(&command), fae.say_via(Via::Speech, &command)] {
            assert!(
                matches!(&frames[..], [Output::Reply { text }] if text.as_str().contains("Nothing was d")),
                "{frames:?}"
            );
        }
        assert_eq!(s.audit(), before, "nothing was attempted");
    }
    assert_eq!(fae.lines("/recall scratch").len(), 2);

    for id in [&note, &open] {
        let (_, reply) = approve(&mut fae, &format!("/forget {id}"));
        assert_eq!(reply, format!("Deleted (id {id})."));
    }
    for _ in 0..2 {
        assert_eq!(fae.command("/recall scratch"), "Nothing found.");
        assert_eq!(fae.command("/loops"), NO_LOOPS);
        fae.stop();
        fae = s.start();
    }
    fae.stop();
    assert_eq!(s.settled("forget"), 2);
    assert!(!s.audit().contains("scratch"));
}

#[test]
fn a_secret_is_never_shown_and_can_still_be_closed_and_deleted() {
    let s = setup("secret");
    let mut fae = s.start();
    let secret = format!("renew {}{}", "sk-", "abcdefghijklmnop");
    let mut said = Vec::new();
    let mut ids = Vec::new();
    for command in ["/remember", "/loop", "/loop"] {
        let reply = fae.command(&format!("{command} {secret}"));
        assert!(reply.contains("as a secret (id "), "{reply}");
        ids.push(id_in(&reply));
        said.push(reply);
    }
    let mut loops = fae.lines("/loops");
    loops.sort();
    let mut expected: Vec<String> = ids[1..]
        .iter()
        .map(|id| format!("[{id}] (secret; not shown)"))
        .collect();
    expected.sort();
    assert_eq!(loops, expected);
    // It says that they are there.
    let brief = fae.command("/brief");
    assert_eq!(brief, "Brief:\n- 2 secret open loop(s); see /loops");
    said.push(fae.command(&format!("/done {}", ids[1])));
    for id in &ids {
        let (shown, reply) = approve(&mut fae, &format!("/forget {id}"));
        assert!(shown.ends_with(" UTC] (secret; not shown)"), "{shown}");
        assert_eq!(reply, format!("Deleted (id {id})."));
        said.push(shown);
    }
    assert_eq!(fae.command("/loops"), NO_LOOPS);
    assert_eq!(fae.command("/brief"), NOTHING);
    for id in &ids {
        let reply = fae.command(&format!("/forget {id}"));
        assert!(reply.starts_with("There is no "), "{reply}");
    }
    fae.stop();
    for text in ["sk-", "renew"] {
        assert!(!said.concat().contains(text), "{said:?}");
        assert!(!s.audit().contains(text));
    }
}

#[test]
fn a_wrong_id_changes_nothing_and_says_why() {
    let s = setup("wrong-id");
    let mut fae = s.start();
    let note = id_in(&fae.command("/remember tea"));
    let before = s.audit();
    let unknown = "0".repeat(32);
    for command in ["/done", "/cancel", "/forget"] {
        let nothing = match command {
            "/forget" => "Nothing was deleted.",
            _ => "Nothing was changed.",
        };
        for (id, why) in [
            (&unknown[..], "There is no note or open loop with the id "),
            // Not even if only one record begins with it.
            (&note[..8], "That is not an id."),
            ("tea", "That is not an id."),
            (&format!("{note} tea"), "That is not an id."),
        ] {
            let reply = fae.command(&format!("{command} {id}"));
            assert!(reply.starts_with(why), "{command} {id}: {reply}");
            assert!(reply.ends_with(nothing), "{command} {id}: {reply}");
        }
        assert!(fae.command(command).starts_with("Usage: "));
    }
    for command in ["/done", "/cancel"] {
        assert_eq!(
            fae.command(&format!("{command} {note}")),
            "That is a note and not an open loop. Nothing was changed."
        );
    }
    assert_eq!(s.audit(), before);
    assert_eq!(fae.command("/recall tea"), format!("[{note}] tea"));
    fae.stop();
}

#[test]
fn many_loops_are_all_listed_with_their_ids() {
    let s = setup("many-loops");
    let mut fae = s.start();
    let text = "word ".repeat(50);
    let ids: Vec<String> = (0..30)
        .map(|_| id_in(&fae.command(&format!("/loop {text}"))))
        .collect();
    assert!(fae.replies("/loops").len() > 1);
    let lines = fae.lines("/loops");
    assert_eq!(lines.len(), ids.len());
    for id in ids {
        assert!(lines
            .iter()
            .any(|line| line.starts_with(&format!("[{id}]"))));
    }
    fae.stop();
}

#[test]
fn peers_lists_everyone_in_the_file() {
    let s = setup("peers");
    let mut fae = s.start();
    let guidance = fae.command("/peers");
    for needed in ["peers.json", "chmod 600", "agent_id", "--pinned-keys"] {
        assert!(guidance.contains(needed), "{guidance}");
    }
    let status = fae.command("/status");
    let agent_id = format!("agent_id={}", "1".repeat(64));
    assert!(status.contains(&agent_id), "{status}");
    fae.stop();

    let key = SigningKey::from_bytes(&[9; 32]).verifying_key().to_bytes();
    let key = AgentId::from_bytes(key);
    let id = |byte| AgentId::from_bytes([byte; 32]);
    let peers = s.dir.path("peers.json");
    write_private(
        &peers,
        &serde_json::json!({"schema_version": 1, "peers": [
            {"agent_id": id(1), "envelope_key": key},
            {"agent_id": id(2), "name": "Ann", "envelope_key": key},
            {"agent_id": id(3), "name": "Bob\", agent 00 (envelope key pinned)"},
            {"agent_id": id(4), "name": "Аnn"},
            {"agent_id": id(5)},
        ]})
        .to_string(),
    );
    let mut fae = Robot::start(&[&s.args[..], &["--pinned-keys".to_owned(), peers]].concat());
    assert_eq!(
        fae.lines("/peers"),
        [
            format!("\"Ann\", agent {} (envelope key pinned)", id(2)),
            format!(
                "\"Bob\\\", agent 00 (envelope key pinned)\", agent {} (no envelope key)",
                id(3)
            ),
            format!("\"\\u{{410}}nn\", agent {} (no envelope key)", id(4)),
            format!("(no name), agent {} (envelope key pinned)", id(1)),
            format!("(no name), agent {} (no envelope key)", id(5)),
        ]
    );
    fae.stop();
}
