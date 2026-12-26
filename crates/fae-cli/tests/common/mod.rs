//! Drives the real `fae --jsonl` binary against fakes on ephemeral loopback ports.

// Each test binary uses a different part of this module.
#![allow(dead_code)]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use fae_io_v1::{BoundedText, Choice, Input, Output, State, Via};
use fae_membrane::AgentId;

pub const TIMEOUT: Duration = Duration::from_secs(20);

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fae-robot-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        Self(dir)
    }

    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().expect("utf8 path").to_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
pub struct DaemonState {
    /// `logical_id` to recipient of every DM accepted by `/direct/send`.
    delivered: HashMap<String, String>,
    /// Recipient and text of the latest of them.
    last_sent: Option<(String, String)>,
    /// While set, sends are delivered but never answered; the id goes to this channel.
    stall: Option<Sender<String>>,
    /// Stored DMs, replayed by `/direct/events`.
    stored: Vec<StoredDm>,
    /// What follows the stored DMs.
    ending: Ending,
    /// Leave out `msg_id`, like `x0xd` before 0.65.
    no_ids: bool,
    /// While set, answer 401 to requests without this bearer token.
    token: Option<String>,
    /// While set, answer 403 with this reason to every other request.
    refusal: Option<String>,
}

struct StoredDm {
    /// The other agent, whoever sent it.
    peer: AgentId,
    direction: &'static str,
    received_at_ms: Option<u64>,
    payload: Vec<u8>,
    /// `None` if `x0xd` gives it none.
    id: Option<String>,
}

/// How `/direct/events` goes on after the stored DMs.
#[derive(Clone, Copy, Debug, Default)]
pub enum Ending {
    /// With the `live` event, like the real daemon.
    #[default]
    Live,
    /// The connection stays open, but nothing more comes.
    Stalls,
    /// The connection is closed.
    Drops,
    /// Only keepalive comments come.
    Pings,
}

/// Fake `x0xd` with the response shapes of `fae_x0x::MockTransport`.
pub struct FakeDaemon {
    pub addr: String,
    state: Arc<Mutex<DaemonState>>,
}

impl FakeDaemon {
    pub fn start() -> Self {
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

    pub fn stall_next_send(&self) -> Receiver<String> {
        let (tx, rx) = mpsc::channel();
        self.state.lock().unwrap().stall = Some(tx);
        rx
    }

    pub fn delivered(&self) -> usize {
        self.state.lock().unwrap().delivered.len()
    }

    pub fn leave_out_ids(&self) {
        self.state.lock().unwrap().no_ids = true;
    }

    pub fn require_token(&self, token: &str) {
        self.state.lock().unwrap().token = Some(token.to_owned());
    }

    pub fn refuse(&self, reason: &str) {
        self.state.lock().unwrap().refusal = Some(reason.to_owned());
    }

    /// Store a DM that `x0xd` verified as coming from `sender`.
    pub fn receive(&self, sender: AgentId, payload: &[u8]) {
        self.store(sender, "inbound", None, payload);
    }

    /// Like [`Self::receive`], also with the time.
    pub fn receive_at(&self, sender: AgentId, ms: u64, payload: &[u8]) {
        self.store(sender, "inbound", Some(ms), payload);
    }

    /// Store a DM that was sent from here, which `x0xd` keeps in the same place.
    pub fn sent(&self, to: AgentId, payload: &[u8]) {
        self.store(to, "outbound", None, payload);
    }

    fn store(&self, peer: AgentId, direction: &'static str, ms: Option<u64>, payload: &[u8]) {
        let stored = &mut self.state.lock().unwrap().stored;
        // Every signed DM has its own id, which reading it again does not change.
        let id = Some(dm_id(stored.len()));
        stored.push(StoredDm {
            peer,
            direction,
            received_at_ms: ms,
            payload: payload.to_vec(),
            id,
        });
    }

    /// Give the DM in place `index` this id from now on.
    pub fn set_id(&self, index: usize, id: Option<String>) {
        self.state.lock().unwrap().stored[index].id = id;
    }

    pub fn end_events_with(&self, ending: Ending) {
        self.state.lock().unwrap().ending = ending;
    }

    /// Who the latest DM accepted by `/direct/send` went to, and what it said.
    pub fn last_sent(&self) -> Option<(String, String)> {
        self.state.lock().unwrap().last_sent.clone()
    }
}

/// The `msg_id` of the DM stored in place `index`, unless it was changed.
pub fn dm_id(index: usize) -> String {
    format!("{index:08x}{}", "d1c2b3a4".repeat(7))
}

/// A request as far as the fakes care.
struct Request {
    line: String,
    bearer: Option<String>,
    body: Vec<u8>,
}

fn read_request(reader: &mut BufReader<TcpStream>) -> Request {
    let mut line = String::new();
    reader.read_line(&mut line).expect("request line");
    let mut body_len = 0;
    let mut bearer = None;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).expect("header");
        if header.trim().is_empty() {
            break;
        }
        if let Some(len) = header.to_ascii_lowercase().strip_prefix("content-length:") {
            body_len = len.trim().parse().expect("length");
        }
        if let Some(token) = header.strip_prefix("Authorization: Bearer ") {
            bearer = Some(token.trim().to_owned());
        }
    }
    let mut body = vec![0; body_len];
    reader.read_exact(&mut body).expect("body");
    Request { line, bearer, body }
}

fn answer_json(reader: &mut BufReader<TcpStream>, status: &str, reply: &str) {
    let _ = write!(
        reader.get_mut(),
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{reply}",
        reply.len()
    );
}

fn serve(sock: TcpStream, state: &Mutex<DaemonState>) {
    let mut reader = BufReader::new(sock);
    let Request { line, bearer, body } = read_request(&mut reader);
    let token = state.lock().unwrap().token.clone();
    if token.is_some() && token != bearer {
        return answer_json(&mut reader, "401 Unauthorized", r#"{"ok":false}"#);
    }
    let refusal = state.lock().unwrap().refusal.clone();
    if let Some(reason) = refusal {
        let reply = serde_json::json!({"ok": false, "error": reason}).to_string();
        return answer_json(&mut reader, "403 Forbidden", &reply);
    }

    let mut parts = line.split(' ');
    let (method, target) = (parts.next().unwrap(), parts.next().unwrap());
    if let Some(backfill) = target.strip_prefix("/direct/events?backfill=") {
        // The newest DMs of either direction, oldest first, and never more than 500.
        let backfill: usize = backfill.parse().expect("backfill");
        let mut events = String::new();
        let state = state.lock().unwrap();
        let first = state.stored.len().saturating_sub(backfill.min(500));
        for dm in state.stored.iter().skip(first) {
            let mut event = serde_json::json!({
                "sender": dm.peer.to_hex(),
                "verified": true,
                "direction": dm.direction,
                "payload": BASE64.encode(&dm.payload),
            });
            if let Some(id) = dm.id.as_ref().filter(|_| !state.no_ids) {
                event["msg_id"] = id.as_str().into();
            }
            if let Some(ms) = dm.received_at_ms {
                event["received_at"] = ms.into();
            }
            events.push_str(&format!("event: history_direct_message\ndata: {event}\n\n"));
        }
        let ending = state.ending;
        drop(state);
        if matches!(ending, Ending::Live) {
            events.push_str("event: live\ndata: {}\n\n");
        }
        let _ = write!(
            reader.get_mut(),
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n{events}"
        );
        match ending {
            Ending::Drops => {}
            Ending::Pings => {
                while reader.get_mut().write_all(b": ping\n\n").is_ok() {
                    thread::sleep(Duration::from_millis(100));
                }
            }
            // Like the real daemon, keep the stream open until the client leaves.
            Ending::Live | Ending::Stalls => {
                let _ = reader.read(&mut [0; 1]);
            }
        }
        return;
    }
    let (status, reply) = match (method, target.strip_prefix("/direct/receipts/")) {
        ("POST", None) if target == "/direct/send" => {
            let sent: serde_json::Value = serde_json::from_slice(&body).expect("json");
            assert_eq!(sent["require_durable_app_ack"], true);
            let field = |name: &str| sent[name].as_str().expect("string").to_owned();
            let logical_id = field("logical_id");
            let stall = {
                let mut state = state.lock().unwrap();
                let text = BASE64.decode(field("payload")).expect("base64");
                let text = String::from_utf8(text).expect("utf8");
                state.last_sent = Some((field("agent_id"), text));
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
        ("GET", None) if target == "/health" => {
            let reply = r#"{"ok":true,"status":"healthy","version":"fake-0.67.1","peers":3,"send_ready_peers":2,"uptime_secs":42}"#;
            ("200 OK", reply.to_owned())
        }
        ("GET", None) if target == "/status" => {
            let agent = "1".repeat(64);
            let reply = format!(
                r#"{{"ok":true,"status":"connected","version":"fake-0.67.1","uptime_secs":42,"agent_id":"{agent}","peers":3,"send_ready_peers":2,"warnings":[]}}"#
            );
            ("200 OK", reply)
        }
        _ => ("404 Not Found", r#"{"ok":false}"#.to_owned()),
    };
    answer_json(&mut reader, status, &reply);
}

/// A running `fae --jsonl` process.
pub struct Robot {
    child: Child,
    stdin: Option<ChildStdin>,
    frames: Receiver<Output>,
}

impl Robot {
    /// Start the binary and wait for its first frame, which must be `Ready`.
    pub fn start(args: &[String]) -> Self {
        Self::spawn(Command::new(env!("CARGO_BIN_EXE_fae")).args(args))
    }

    /// Like [`Self::start`], for a command that is already set up.
    pub fn spawn(command: &mut Command) -> Self {
        let mut child = command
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

    pub fn next(&self) -> Output {
        self.frames.recv_timeout(TIMEOUT).expect("frame from fae")
    }

    pub fn next_reply(&self) -> String {
        match self.next() {
            Output::Reply { text } => text.into_inner(),
            other => panic!("expected a reply, got {other:?}"),
        }
    }

    pub fn write(&mut self, input: &Input) {
        let line = serde_json::to_string(input).expect("json");
        writeln!(self.stdin.as_mut().expect("open stdin"), "{line}").expect("write");
    }

    /// Send a line and return every frame between `Thinking` and `Ready`.
    pub fn say_via(&mut self, via: Via, text: &str) -> Vec<Output> {
        let bounded = BoundedText::new(text).expect("fits");
        self.turn(&Input::Say { via, text: bounded }, text)
    }

    /// Like [`Self::say_via`], for pasted text.
    pub fn paste(&mut self, text: &str) -> Vec<Output> {
        let bounded = BoundedText::new(text).expect("fits");
        self.turn(&Input::Pasted { text: bounded }, text)
    }

    fn turn(&mut self, input: &Input, text: &str) -> Vec<Output> {
        self.write(input);
        let status = |state| Output::Status { state };
        assert_eq!(self.next(), status(State::Thinking), "after {text}");
        let mut frames = Vec::new();
        loop {
            match self.next() {
                frame if frame == status(State::Ready) => return frames,
                frame => frames.push(frame),
            }
        }
    }

    pub fn say_all(&mut self, text: &str) -> Vec<Output> {
        self.say_via(Via::Typed, text)
    }

    /// Send a command that is answered with a single frame, and return it.
    pub fn say(&mut self, text: &str) -> Output {
        let mut frames = self.say_all(text);
        assert_eq!(frames.len(), 1, "after {text}: {frames:?}");
        frames.remove(0)
    }

    /// Send a command answered only with replies, and return their text.
    pub fn replies(&mut self, text: &str) -> Vec<String> {
        self.say_all(text)
            .into_iter()
            .map(|frame| match frame {
                Output::Reply { text } => text.into_inner(),
                other => panic!("expected only replies to {text}, got {other:?}"),
            })
            .collect()
    }

    /// Like [`Self::replies`], as the lines in all of them.
    pub fn lines(&mut self, text: &str) -> Vec<String> {
        let replies = self.replies(text);
        let lines = replies.iter().flat_map(|reply| reply.lines());
        lines.map(str::to_owned).collect()
    }

    pub fn command(&mut self, text: &str) -> String {
        match self.say(text) {
            Output::Reply { text } => text.into_inner(),
            other => panic!("expected a reply to {text}, got {other:?}"),
        }
    }

    /// Propose a DM and approve exactly what was shown.
    pub fn send_and_approve(&mut self, peer: &str, body: &str) {
        let ask = self.say(&format!("/send {peer} {body}"));
        assert!(self.decide(ask, Choice::Approve).contains(body));
    }

    /// Answer a confirmation and return the text it showed.
    pub fn decide(&mut self, ask: Output, choice: Choice) -> String {
        let Output::Ask {
            ask_id,
            shown,
            shown_sha256,
        } = ask
        else {
            panic!("expected an ask, got {ask:?}");
        };
        assert_eq!(shown_sha256, fae_io_v1::shown_sha256(shown.as_str()));
        self.write(&Input::Decide {
            ask_id,
            via: Via::Typed,
            choice,
            shown_sha256,
        });
        shown.into_inner()
    }

    /// Stop cleanly, asserting that nothing else was said.
    pub fn stop(mut self) {
        self.write(&Input::Stop {});
        assert_eq!(
            self.next(),
            Output::Status {
                state: State::Stopped
            }
        );
        assert!(self.child.wait().expect("wait").success());
    }

    pub fn kill(mut self) {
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

pub fn args(dir: &TempDir, api: &str) -> Vec<String> {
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

pub fn with_init(args: &[String]) -> Vec<String> {
    let mut args = args.to_vec();
    args.push("--init-vault".to_owned());
    args
}

/// Run `fae` expecting a startup failure, and return its stderr.
pub fn startup_error(args: &[String]) -> String {
    spawn_error(Command::new(env!("CARGO_BIN_EXE_fae")).args(args))
}

/// Like [`startup_error`], for a command that is already set up.
pub fn spawn_error(command: &mut Command) -> String {
    let out = command.stdin(Stdio::null()).output().expect("run fae");
    assert!(!out.status.success());
    assert!(out.stdout.is_empty(), "no protocol output before failing");
    String::from_utf8(out.stderr).expect("utf8")
}

/// Run `fae` with `input` already waiting on its stdin, and return its stdout.
pub fn pipe_to_repl(args: &[String], input: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fae"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn fae");
    let mut stdin = child.stdin.take().expect("stdin");
    stdin.write_all(input.as_bytes()).expect("write");
    drop(stdin);
    let out = child.wait_with_output().expect("wait");
    assert!(out.status.success());
    String::from_utf8(out.stdout).expect("utf8")
}

pub fn append(path: &str, bytes: &[u8]) {
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .expect("open");
    file.write_all(bytes).expect("append");
}

/// Write an owner-private file.
pub fn write_private(path: &str, contents: &str) {
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .expect("create");
    file.write_all(contents.as_bytes()).expect("write");
}

/// How the fake model server answers.
#[derive(Clone)]
pub enum Llama {
    /// A normal completion with this content.
    Says(String),
    /// These raw bytes instead of a completion.
    Raw(String),
    /// Accept the request and never answer.
    Stalls,
    /// Relay everything to this server.
    Forward(SocketAddr),
}

struct LlamaState {
    answer: Llama,
    requests: Vec<serde_json::Value>,
    /// What the server behind [`Llama::Forward`] answered, and how long it took.
    relayed: Vec<(String, Duration)>,
}

/// Pass a completion request on, and return the raw response.
fn relay(server: SocketAddr, body: &[u8]) -> std::io::Result<String> {
    let mut sock = TcpStream::connect_timeout(&server, TIMEOUT)?;
    sock.set_read_timeout(Some(TIMEOUT))?;
    write!(
        sock,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {server}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )?;
    sock.write_all(body)?;
    let mut response = String::new();
    sock.read_to_string(&mut response)?;
    Ok(response)
}

/// The text the model produced, or the whole response if it is not a completion.
fn completion_text(response: &str) -> String {
    response
        .split_once("\r\n\r\n")
        .and_then(|(_, body)| serde_json::from_str::<serde_json::Value>(body).ok())
        .and_then(|body| {
            Some(
                body["choices"][0]["message"]["content"]
                    .as_str()?
                    .to_owned(),
            )
        })
        .unwrap_or_else(|| response.to_owned())
}

/// Fake `llama-server` that serves `POST /v1/chat/completions` and records every request.
pub struct FakeLlama {
    pub url: String,
    state: Arc<Mutex<LlamaState>>,
}

impl FakeLlama {
    pub fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}", listener.local_addr().expect("addr"));
        let state = Arc::new(Mutex::new(LlamaState {
            answer: Llama::Says(String::new()),
            requests: Vec::new(),
            relayed: Vec::new(),
        }));
        let shared = Arc::clone(&state);
        thread::spawn(move || {
            for sock in listener.incoming().flatten() {
                let mut reader = BufReader::new(sock);
                let Request { line, body, .. } = read_request(&mut reader);
                assert_eq!(line, "POST /v1/chat/completions HTTP/1.1\r\n");
                let answer = {
                    let mut state = shared.lock().unwrap();
                    let request = serde_json::from_slice(&body).expect("json");
                    state.requests.push(request);
                    state.answer.clone()
                };
                let response = match answer {
                    Llama::Says(content) => {
                        let body = serde_json::json!({
                            "object": "chat.completion",
                            "choices": [{
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content}
                            }]
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                            body.len()
                        )
                    }
                    Llama::Raw(raw) => raw,
                    Llama::Forward(server) => {
                        let start = Instant::now();
                        let response = relay(server, &body).unwrap_or_else(|e| {
                            let problem = format!("relay failed: {e}");
                            format!(
                                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\n\r\n{problem}",
                                problem.len()
                            )
                        });
                        let answer = (completion_text(&response), start.elapsed());
                        shared.lock().unwrap().relayed.push(answer);
                        response
                    }
                    Llama::Stalls => {
                        let _ = reader.read(&mut [0; 1]);
                        continue;
                    }
                };
                let _ = reader.get_mut().write_all(response.as_bytes());
            }
        });
        Self { url, state }
    }

    pub fn set(&self, answer: Llama) {
        self.state.lock().unwrap().answer = answer;
    }

    /// Classify everything as `intent` from now on.
    pub fn classify(&self, intent: &str) {
        self.set(Llama::Says(format!(
            r#"{{"intent":"{intent}","more":false}}"#
        )));
    }

    pub fn calls(&self) -> usize {
        self.state.lock().unwrap().requests.len()
    }

    /// Every answer relayed from a real server, with how long it took.
    pub fn relayed(&self) -> Vec<(String, Duration)> {
        self.state.lock().unwrap().relayed.clone()
    }

    /// Everything sent to the model after the first `calls` calls.
    pub fn requests_since(&self, calls: usize) -> String {
        serde_json::to_string(&self.state.lock().unwrap().requests[calls..]).expect("json")
    }

    /// Everything the model was told in the latest request besides the fixed prompt.
    pub fn last_user_message(&self) -> String {
        let state = self.state.lock().unwrap();
        let request = state.requests.last().expect("a request");
        request["messages"][1]["content"]
            .as_str()
            .expect("user message")
            .to_owned()
    }
}
