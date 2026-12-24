//! Headless end-to-end test: drives the real `fae --jsonl --transport x0x` binary
//! through several restarts against a fake `x0xd` on a loopback socket. Needs no
//! terminal, GUI, or audio.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use ed25519_dalek::SigningKey;
use fae_cli::{parse_args, runtime};
use fae_gate::{
    gate_envelope, AuditLog, EnvelopeKind, GateError, Outcome, PeerEnvelope, PinnedKeys,
};
use fae_io_v1::{BoundedText, Choice, Input, Output, State, Via};
use fae_membrane::AgentId;

const TIMEOUT: Duration = Duration::from_secs(20);

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fae-robot-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().expect("utf8 path").to_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct DaemonState {
    /// `logical_id` to recipient of every DM accepted by `/direct/send`.
    delivered: HashMap<String, String>,
    /// While set, sends are delivered but never answered; the id goes to this channel.
    stall: Option<Sender<String>>,
}

/// Fake `x0xd` with the response shapes of `fae_x0x::MockTransport`.
struct FakeDaemon {
    addr: String,
    state: Arc<Mutex<DaemonState>>,
}

impl FakeDaemon {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let state = Arc::new(Mutex::new(DaemonState::default()));
        let shared = Arc::clone(&state);
        // Runs until the test process exits.
        thread::spawn(move || {
            for sock in listener.incoming().flatten() {
                let shared = Arc::clone(&shared);
                thread::spawn(move || serve(sock, &shared));
            }
        });
        Self { addr, state }
    }

    fn stall_next_send(&self) -> Receiver<String> {
        let (tx, rx) = mpsc::channel();
        self.state.lock().unwrap().stall = Some(tx);
        rx
    }

    fn delivered(&self) -> usize {
        self.state.lock().unwrap().delivered.len()
    }
}

fn serve(sock: TcpStream, state: &Mutex<DaemonState>) {
    let mut reader = BufReader::new(sock);
    let mut request = String::new();
    reader.read_line(&mut request).expect("request line");
    let mut body_len = 0;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).expect("header");
        if header.trim().is_empty() {
            break;
        }
        if let Some(len) = header.to_ascii_lowercase().strip_prefix("content-length:") {
            body_len = len.trim().parse().expect("length");
        }
    }
    let mut body = vec![0; body_len];
    reader.read_exact(&mut body).expect("body");

    let mut parts = request.split(' ');
    let (method, target) = (parts.next().unwrap(), parts.next().unwrap());
    let (status, reply) = match (method, target.strip_prefix("/direct/receipts/")) {
        ("POST", None) if target == "/direct/send" => {
            let sent: serde_json::Value = serde_json::from_slice(&body).expect("json");
            assert_eq!(sent["require_durable_app_ack"], true);
            let field = |name: &str| sent[name].as_str().expect("string").to_owned();
            let logical_id = field("logical_id");
            let stall = {
                let mut state = state.lock().unwrap();
                state
                    .delivered
                    .insert(logical_id.clone(), field("agent_id"));
                state.stall.take()
            };
            if let Some(stalled) = stall {
                stalled.send(logical_id).expect("test is waiting");
                // Hold the connection open until the client is gone.
                let _ = reader.read(&mut [0; 1]);
                return;
            }
            let reply = r#"{"ok":true,"path":"gossip_inbox","retries_used":0,"request_id":"cc","require_ack":null}"#;
            ("200 OK", reply.to_owned())
        }
        ("GET", Some(rest)) => {
            let (id, agent) = rest.split_once("?agent_id=").expect("agent_id query");
            if state.lock().unwrap().delivered.get(id).map(String::as_str) == Some(agent) {
                let reply = format!(
                    r#"{{"ok":true,"logical_id":"{id}","agent_id":"{agent}","request_id":"aa","status":"delivered"}}"#
                );
                ("200 OK", reply)
            } else {
                ("404 Not Found", r#"{"ok":false}"#.to_owned())
            }
        }
        _ => ("404 Not Found", r#"{"ok":false}"#.to_owned()),
    };
    let _ = write!(
        reader.get_mut(),
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{reply}",
        reply.len()
    );
}

/// A running `fae --jsonl` process.
struct Robot {
    child: Child,
    stdin: Option<ChildStdin>,
    frames: Receiver<Output>,
}

impl Robot {
    /// Start the binary and wait for its first frame, which must be `Ready`.
    fn start(args: &[String]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_fae"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn fae");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let (tx, frames) = mpsc::channel();
        thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                let frame = serde_json::from_str(&line)
                    .unwrap_or_else(|e| panic!("not a protocol frame ({e}): {line}"));
                if tx.send(frame).is_err() {
                    break;
                }
            }
        });
        let robot = Self {
            stdin: child.stdin.take(),
            child,
            frames,
        };
        assert_eq!(
            robot.next(),
            Output::Status {
                state: State::Ready
            }
        );
        robot
    }

    fn next(&self) -> Output {
        self.frames.recv_timeout(TIMEOUT).expect("frame from fae")
    }

    fn next_reply(&self) -> String {
        match self.next() {
            Output::Reply { text } => text.into_inner(),
            other => panic!("expected a reply, got {other:?}"),
        }
    }

    fn write(&mut self, input: &Input) {
        let line = serde_json::to_string(input).expect("json");
        writeln!(self.stdin.as_mut().expect("open stdin"), "{line}").expect("write");
    }

    /// Send a command and return the single frame between `Thinking` and `Ready`.
    fn say(&mut self, text: &str) -> Output {
        self.write(&Input::Say {
            via: Via::Typed,
            text: BoundedText::new(text).expect("fits"),
        });
        let status = |state| Output::Status { state };
        assert_eq!(self.next(), status(State::Thinking), "after {text}");
        let frame = self.next();
        assert_eq!(self.next(), status(State::Ready), "after {text}");
        frame
    }

    fn command(&mut self, text: &str) -> String {
        match self.say(text) {
            Output::Reply { text } => text.into_inner(),
            other => panic!("expected a reply to {text}, got {other:?}"),
        }
    }

    /// Propose a DM and approve exactly what was shown.
    fn send_and_approve(&mut self, peer: &str, body: &str) {
        let Output::Ask {
            ask_id,
            shown,
            shown_sha256,
        } = self.say(&format!("/send {peer} {body}"))
        else {
            panic!("expected an ask");
        };
        assert!(shown.as_str().contains(body));
        self.write(&Input::Decide {
            ask_id,
            via: Via::Typed,
            choice: Choice::Approve,
            shown_sha256: fae_io_v1::shown_sha256(shown.as_str()),
        });
        assert_eq!(shown_sha256, fae_io_v1::shown_sha256(shown.as_str()));
    }

    /// Stop cleanly, asserting that nothing else was said.
    fn stop(mut self) {
        self.write(&Input::Stop {});
        assert_eq!(
            self.next(),
            Output::Status {
                state: State::Stopped
            }
        );
        assert!(self.child.wait().expect("wait").success());
    }

    fn kill(mut self) {
        self.child.kill().expect("kill");
        self.child.wait().expect("wait");
    }
}

impl Drop for Robot {
    /// Do not leave a child behind when an assertion fails.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn args(dir: &TempDir, api: &str) -> Vec<String> {
    [
        "--jsonl",
        "--transport",
        "x0x",
        "--api",
        api,
        "--audit",
        &dir.path("robot.audit.jsonl"),
        "--vault",
        &dir.path("vault.redb"),
        "--vault-key-file",
        &dir.path("vault.key"),
    ]
    .map(str::to_owned)
    .to_vec()
}

fn with_init(args: &[String]) -> Vec<String> {
    let mut args = args.to_vec();
    args.push("--init-vault".to_owned());
    args
}

/// Run `fae` expecting a startup failure, and return its stderr.
fn startup_error(args: &[String]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_fae"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run fae");
    assert!(!out.status.success());
    assert!(out.stdout.is_empty(), "no protocol output before failing");
    String::from_utf8(out.stderr).expect("utf8")
}

fn append(path: &str, bytes: &[u8]) {
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .expect("open");
    file.write_all(bytes).expect("append");
}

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

/// `fae` has no command or frame that takes a peer envelope yet, and adding one just for
/// a test would be a hole in production. So this accepts the envelope at library level,
/// through the same `runtime::open` the binary calls with the same arguments, and runs the
/// real binary on the same files in between.
#[test]
fn envelope_replay_is_rejected_across_restarts_of_the_production_wiring() {
    let dir = TempDir::new("replay");
    let args = args(&dir, "127.0.0.1:12700");
    let open = |args: &[String]| {
        let config = parse_args(args, false).expect("valid arguments");
        runtime::open(&config).expect("open runtime")
    };
    let sender = AgentId::from_bytes([8; 32]);
    let signer = SigningKey::from_bytes(&[9; 32]);
    let mut keys = PinnedKeys::new();
    keys.insert(sender, signer.verifying_key());
    let envelope = |id: &str| {
        let env = PeerEnvelope::sign(
            &signer,
            id.to_owned(),
            sender,
            EnvelopeKind::DirectMessage,
            "hello".to_owned(),
        );
        serde_json::to_vec(&env).expect("json")
    };

    let runtime = open(&with_init(&args));
    gate_envelope(&envelope("env-1"), &sender, &keys, runtime.gate.audit()).expect("fresh");
    drop(runtime);

    Robot::start(&args).stop();

    let runtime = open(&args);
    assert!(matches!(
        gate_envelope(&envelope("env-1"), &sender, &keys, runtime.gate.audit()),
        Err(GateError::ReplayedEnvelope)
    ));
    gate_envelope(&envelope("env-2"), &sender, &keys, runtime.gate.audit()).expect("fresh");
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
