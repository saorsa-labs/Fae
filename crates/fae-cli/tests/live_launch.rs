//! `fae --live` as an app starts it: no paths, only `HOME`. Drives the real binary against a
//! fake `x0xd` that it has to find by itself, in a temporary home.

#![cfg(unix)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::ffi::OsString;
use std::fs;
use std::net::TcpListener;
use std::os::unix::fs::{symlink, DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use common::*;
use fae_io_v1::{Choice, Output};
use fae_membrane::AgentId;

const JSONL: [&str; 3] = ["--jsonl", "--confirm-notes", "--live"];
const TOKEN: &str = "0123456789abcdef";
const FILES: [&str; 3] = ["vault.redb", "vault.key", "audit.jsonl"];

/// A user's home folder in which `x0xd` has run.
struct User {
    dir: TempDir,
    /// Where data folders go, as on this platform.
    data: PathBuf,
}

impl User {
    fn new(name: &str, api: &str) -> Self {
        let dir = TempDir::new(&format!("live-{name}"));
        let data = dir.0.join(if cfg!(target_os = "macos") {
            "Library/Application Support"
        } else {
            "xdg"
        });
        let user = Self { dir, data };
        fs::create_dir_all(user.x0xd("")).expect("x0x dir");
        // The real files: an address that anyone may read, and a private token.
        fs::write(user.x0xd("api.port"), format!("{api}\n")).expect("api.port");
        write_private(user.x0xd("api-token").to_str().unwrap(), TOKEN);
        user
    }

    fn x0xd(&self, name: &str) -> PathBuf {
        self.data.join("x0x").join(name)
    }

    fn home(&self) -> PathBuf {
        self.data.join("saorsa-fae")
    }

    fn file(&self, name: &str) -> PathBuf {
        self.home().join(name)
    }

    fn write(&self, name: &str, contents: &str) {
        write_private(self.file(name).to_str().unwrap(), contents);
    }

    fn make_home(&self) {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(self.home())
            .expect("home");
    }

    /// `fae` with nothing of the developer's own environment to find.
    fn fae(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_fae"));
        command
            .args(args)
            .env_clear()
            .env("HOME", &self.dir.0)
            .env("XDG_DATA_HOME", self.dir.0.join("xdg"));
        command
    }

    fn start(&self) -> Robot {
        Robot::spawn(&mut self.fae(&JSONL))
    }

    /// Fail to start, with one plain line that says `expected`.
    fn refused(&self, expected: &str) {
        self.refused_with(&JSONL, expected);
    }

    fn refused_with(&self, args: &[&str], expected: &str) {
        let err = spawn_error(&mut self.fae(args));
        assert!(err.contains(expected), "wanted {expected:?}, got {err}");
        assert_eq!(err.lines().count(), 1, "{err}");
    }

    fn names(&self) -> Vec<OsString> {
        let mut names: Vec<_> = fs::read_dir(self.home())
            .expect("home")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        names.sort();
        names
    }

    fn assert_complete(&self) {
        let mode = |path: &Path| fs::symlink_metadata(path).expect("exists").mode() & 0o7777;
        assert_eq!(mode(&self.home()), 0o700);
        for name in FILES {
            assert_eq!(mode(&self.file(name)), 0o600, "{name}");
        }
        assert_eq!(self.names(), ["audit.jsonl", "vault.key", "vault.redb"]);
    }
}

fn chmod(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("chmod");
}

fn move_file(from: &Path, to: &Path) {
    fs::rename(from, to).expect("move");
}

fn remember(fae: &mut Robot, text: &str) {
    let ask = fae.say(&format!("/remember {text}"));
    fae.decide(ask, Choice::Approve);
    assert!(fae.next_reply().starts_with("Remembered (id "));
}

/// An address on which nothing listens.
fn dead_address() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.local_addr().expect("addr").to_string()
}

#[test]
fn an_empty_home_is_set_up_and_everything_persists() {
    let daemon = FakeDaemon::start();
    daemon.require_token(TOKEN);
    let user = User::new("first", &daemon.addr);
    let peer = AgentId::from_bytes([0x42; 32]).to_hex();

    let mut fae = user.start();
    user.assert_complete();
    let status = fae.command("/status");
    assert!(status.contains("version=fake-0.67.1"), "{status}");
    let help = fae.command("hello");
    assert!(help.contains("butler_url in Fae's config.json"), "{help}");

    let ask = fae.say("/remember declined tea");
    fae.decide(ask, Choice::Decline);
    assert!(matches!(fae.next(), Output::Retract { .. }));
    assert_eq!(fae.next_reply(), "Not saved.");
    remember(&mut fae, "Ann prefers oolong tea");
    fae.stop();

    // The daemon gets a message, but fae dies before it hears back.
    let mut fae = user.start();
    let recalled = fae.command("/recall tea");
    assert!(recalled.ends_with("Ann prefers oolong tea"), "{recalled}");
    assert_eq!(recalled.lines().count(), 1, "{recalled}");
    let stalled = daemon.stall_next_send();
    fae.send_and_approve(&peer, "hello");
    let id = stalled.recv_timeout(TIMEOUT).expect("send reached daemon");
    fae.kill();

    let mut fae = user.start();
    let notice = fae.next_reply();
    assert!(notice.contains("1 earlier DM(s)"), "{notice}");
    assert!(notice.contains(&format!("{id} to {peer}")), "{notice}");
    assert_eq!(fae.command("/recall tea"), recalled);
    fae.stop();
    user.assert_complete();
}

#[test]
fn without_xdg_data_home_the_folder_is_below_home() {
    let user = User::new("plain-home", &dead_address());
    let base = if cfg!(target_os = "macos") {
        "Library/Application Support"
    } else {
        ".local/share"
    };
    // The specification says to ignore a relative path.
    for relative in [false, true] {
        let mut command = user.fae(&JSONL);
        command.env_remove("XDG_DATA_HOME").current_dir(&user.dir.0);
        if relative {
            command.env("XDG_DATA_HOME", "relative");
        }
        Robot::spawn(&mut command).stop();
        assert!(user.dir.0.join(base).join("saorsa-fae/vault.redb").exists());
        assert!(!user.dir.0.join("relative").exists());
    }
    for home in [None, Some(""), Some("relative")] {
        let mut command = user.fae(&JSONL);
        command.env_remove("XDG_DATA_HOME").env_remove("HOME");
        command.envs(home.map(|home| ("HOME", home)));
        assert!(spawn_error(&mut command).contains("HOME is not set"));
    }
}

#[test]
fn a_first_start_can_be_interrupted_at_any_step() {
    let user = User::new("steps", &dead_address());
    let mut fae = user.start();
    remember(&mut fae, "tea");
    fae.stop();
    let setup = user.file("setup");
    let recalls = || {
        let mut fae = user.start();
        assert!(fae.command("/recall tea").ends_with("tea"));
        fae.stop();
        user.assert_complete();
    };

    // The vault and its key are complete, and none, one or both are in place.
    for in_place in [&[][..], &["vault.key"], &["vault.key", "vault.redb"]] {
        fs::create_dir(&setup).expect("setup");
        fs::remove_file(user.file("audit.jsonl")).expect("remove audit");
        for name in ["vault.key", "vault.redb"] {
            move_file(&user.file(name), &setup.join(name));
            if in_place.contains(&name) {
                fs::hard_link(setup.join(name), user.file(name)).expect("link");
            }
        }
        recalls();
    }

    // Not complete yet, so there was nothing to lose.
    for name in FILES {
        fs::remove_file(user.file(name)).expect("remove");
    }
    let partial = user.file("setup.4294967295");
    fs::create_dir(&partial).expect("partial");
    write_private(partial.join("vault.key").to_str().unwrap(), "0123");
    let mut fae = user.start();
    assert_eq!(fae.command("/recall tea"), "Nothing found.");
    fae.stop();
    user.assert_complete();

    // Killed before it created anything in its folder.
    fs::remove_dir_all(user.home()).expect("remove home");
    user.make_home();
    user.start().stop();
    user.assert_complete();
}

#[test]
fn a_first_start_killed_at_any_time_leaves_the_next_one_working() {
    const STEPS: u32 = 20;
    let user = User::new("killed", &dead_address());
    let spawn = || -> Child {
        user.fae(&JSONL)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn")
    };
    let began = Instant::now();
    user.start().kill();
    let whole = began.elapsed();
    fs::remove_dir_all(user.home()).expect("remove home");
    for step in 0..STEPS {
        let mut child = spawn();
        std::thread::sleep(whole * step / STEPS);
        child.kill().expect("kill");
        child.wait().expect("wait");
        user.start().stop();
        user.assert_complete();
        fs::remove_dir_all(user.home()).expect("remove home");
    }
}

#[test]
fn simultaneous_first_starts_end_up_with_one_vault() {
    for round in 0..5 {
        let user = User::new(&format!("race-{round}"), &dead_address());
        let children: Vec<Child> = (0..6)
            .map(|_| {
                user.fae(&JSONL)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn")
            })
            .collect();
        for child in children {
            let out = child.wait_with_output().expect("wait");
            let err = String::from_utf8(out.stderr).expect("utf8");
            assert!(
                out.status.success() || err.contains("Fae is already running"),
                "{err}"
            );
        }
        let mut fae = user.start();
        remember(&mut fae, "tea");
        fae.stop();
        let mut fae = user.start();
        assert!(fae.command("/recall tea").ends_with("tea"));
        fae.stop();
        user.assert_complete();
    }
}

#[test]
fn a_second_instance_is_refused() {
    let user = User::new("second", &dead_address());
    let mut first = user.start();
    user.refused("Fae is already running (vault is locked).");
    remember(&mut first, "tea");
    first.stop();
    user.start().stop();
}

#[test]
fn a_vault_that_went_missing_is_never_replaced() {
    let user = User::new("missing", &dead_address());
    user.start().stop();
    let away = |name: &str| user.dir.0.join(format!("saved-{name}"));

    move_file(&user.file("vault.redb"), &away("vault.redb"));
    user.refused("has vault.key but no vault.redb");
    move_file(&user.file("vault.key"), &away("vault.key"));
    user.refused("has audit.jsonl but no vault.redb");
    assert_eq!(user.names(), ["audit.jsonl"]);
    // Nor is a missing key.
    move_file(&away("vault.redb"), &user.file("vault.redb"));
    user.refused("vault.key is missing");
    assert_eq!(user.names(), ["audit.jsonl", "vault.redb"]);
    move_file(&away("vault.key"), &user.file("vault.key"));
    user.start().stop();
}

#[test]
fn a_leftover_setup_does_not_replace_a_vault_that_went_missing() {
    let user = User::new("leftover", &dead_address());
    // Copies of a complete first setup, which failed to be tidied away.
    user.start().stop();
    let setup = user.file("setup");
    fs::create_dir(&setup).expect("setup");
    for name in ["vault.key", "vault.redb"] {
        fs::copy(user.file(name), setup.join(name)).expect("copy");
    }
    let saved = user.dir.0.join("saved");
    move_file(&user.file("vault.redb"), &saved);

    user.refused("has vault.key but no vault.redb");
    assert_eq!(user.names(), ["audit.jsonl", "setup", "vault.key"]);
    fs::remove_file(user.file("vault.key")).expect("remove key");
    user.refused("has audit.jsonl but no vault.redb");
    assert_eq!(user.names(), ["audit.jsonl", "setup"]);

    // With the vault back, the leftover is only tidied away.
    fs::copy(setup.join("vault.key"), user.file("vault.key")).expect("restore key");
    move_file(&saved, &user.file("vault.redb"));
    user.start().stop();
    user.assert_complete();
}

#[test]
fn an_unsafe_home_is_refused() {
    let user = User::new("unsafe", &dead_address());
    let expected = "group or other users have access";
    user.make_home();
    for mode in [0o750, 0o701, 0o755] {
        chmod(&user.home(), mode);
        user.refused(expected);
        assert!(user.names().is_empty());
    }
    fs::remove_dir(user.home()).expect("remove home");

    let elsewhere = user.dir.0.join("elsewhere");
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&elsewhere)
        .expect("dir");
    symlink(&elsewhere, user.home()).expect("symlink");
    user.refused("must be a folder");
    fs::remove_file(user.home()).expect("remove link");
    assert_eq!(fs::read_dir(&elsewhere).expect("dir").count(), 0);
    fs::write(user.home(), "").expect("file");
    user.refused("must be a folder");
}

#[test]
fn a_bad_address_or_token_of_x0xd_is_refused_before_anything_is_created() {
    let user = User::new("x0xd-files", "127.0.0.1:12700");
    let port = user.x0xd("api.port");
    let bad = "x0xd's address file";
    for text in [
        "",
        "12700",
        "localhost:12700",
        "127.0.0.1:0",
        "0.0.0.0:12700",
        "192.168.1.2:12700",
        "[::ffff:127.0.0.1]:12700",
        "127.0.0.1:12700\n127.0.0.1:1",
        &"1".repeat(10_000),
    ] {
        fs::write(&port, text).expect("write");
        user.refused(bad);
    }
    fs::write(&port, [0xff; 4]).expect("write");
    user.refused(bad);
    fs::remove_file(&port).expect("remove");
    symlink("elsewhere", &port).expect("symlink");
    user.refused("not a regular file");
    fs::remove_file(&port).expect("remove");
    fs::create_dir(&port).expect("dir");
    user.refused("not a regular file");
    fs::remove_dir(&port).expect("remove");
    // Must not wait for somebody to write to it.
    assert!(Command::new("mkfifo")
        .arg(&port)
        .status()
        .expect("mkfifo")
        .success());
    user.refused("not a regular file");
    fs::remove_file(&port).expect("remove");
    fs::write(&port, dead_address()).expect("write");
    // Whoever can change it could collect the token.
    for mode in [0o664, 0o646, 0o620, 0o602] {
        chmod(&port, mode);
        user.refused("group or other users can change it");
    }
    chmod(&port, 0o644);

    let token = user.x0xd("api-token");
    for mode in [0o640, 0o604] {
        chmod(&token, mode);
        user.refused("insecure permissions");
    }
    chmod(&token, 0o600);
    let saved = user.x0xd("saved-token");
    move_file(&token, &saved);
    symlink(&saved, &token).expect("symlink");
    user.refused("x0xd's token file");
    assert!(!user.home().exists());
}

#[test]
fn config_and_peers_are_optional_and_strict() {
    let daemon = FakeDaemon::start();
    let user = User::new("config", &daemon.addr);
    let llama = FakeLlama::start();
    let other = FakeLlama::start();
    let config = |url: &str| format!(r#"{{"schema_version":1,"butler_url":"{url}"}}"#);
    let peer = AgentId::from_bytes([8; 32]);
    let peers = format!(r#"{{"schema_version":1,"peers":[{{"agent_id":"{peer}","name":"Ann"}}]}}"#);
    // Written by hand before the first start.
    user.make_home();
    user.write("config.json", &config(&llama.url));
    user.write("peers.json", &peers);

    let mut fae = user.start();
    llama.classify("send");
    let mut frames = fae.say_all("Text Ann that I am late");
    let shown = fae.decide(frames.pop().expect("an ask"), Choice::Decline);
    assert!(shown.contains(&peer.to_hex()), "{shown}");
    assert_eq!((llama.calls(), other.calls()), (1, 0));
    fae.kill();
    // The option wins over a clean file.
    let args = [&JSONL[..], &["--butler-url", &other.url]].concat();
    let mut fae = Robot::spawn(&mut user.fae(&args));
    fae.say_all("Hello");
    assert_eq!((llama.calls(), other.calls()), (1, 1));
    fae.stop();

    for (text, expected) in [
        ("", "invalid JSON"),
        (r#"{"butler_url":"http://127.0.0.1:1"}"#, "invalid JSON"),
        (r#"{"schema_version":2}"#, "unsupported schema_version 2"),
        (r#"{"schema_version":1,"butler":"x"}"#, "invalid JSON"),
        (&config("http://localhost:1"), "butler_url"),
        (&config("http://192.168.1.2:1"), "butler_url"),
        (
            &config(&format!("http://{}", daemon.addr)),
            "must be different servers",
        ),
    ] {
        user.write("config.json", text);
        user.refused(expected);
    }
    // The option does not hide a damaged file.
    user.write("config.json", "{");
    user.refused_with(&args, "config.json: invalid JSON");
    user.write("config.json", r#"{"schema_version":1}"#);
    user.start().stop();
    chmod(&user.file("config.json"), 0o644);
    user.refused("config.json: refusing insecure file");
    chmod(&user.file("config.json"), 0o600);

    user.write("peers.json", &peers.replace("name", "nick"));
    user.refused("peers.json: invalid JSON");
    user.write("peers.json", &peers);
    chmod(&user.file("peers.json"), 0o644);
    user.refused("peers.json: refusing insecure file");
}

#[test]
fn an_unreachable_x0xd_is_explained_and_notes_still_work() {
    let api = dead_address();
    let user = User::new("down", &api);
    let mut fae = user.start();
    remember(&mut fae, "tea");
    assert!(fae.command("/recall tea").ends_with("tea"));
    for command in ["/status", "/inbox", "/brief"] {
        let reply = fae.command(command);
        assert!(reply.contains(&format!("x0xd at {api}")), "{reply}");
        assert!(reply.contains("Start x0xd if it is not running"), "{reply}");
    }
    let peer = AgentId::from_bytes([0x42; 32]);
    assert_send_and_receipt_explain(&mut fae, &peer, &["Start x0xd if it is not running"]);
    fae.stop();

    // Never started, so there is no folder either.
    fs::remove_dir_all(user.x0xd("")).expect("remove x0x dir");
    let mut fae = user.start();
    assert!(fae.command("/recall tea").ends_with("tea"));
    fae.stop();

    // Running, but its token was not there yet, or is another one by now.
    let daemon = FakeDaemon::start();
    daemon.require_token("another");
    fs::create_dir(user.x0xd("")).expect("x0x dir");
    fs::write(user.x0xd("api.port"), &daemon.addr).expect("api.port");
    let mut fae = user.start();
    let reply = fae.command("/status");
    assert!(reply.contains("API token was not at "), "{reply}");
    assert!(reply.contains("then restart Fae"), "{reply}");
    fae.stop();
    write_private(user.x0xd("api-token").to_str().unwrap(), TOKEN);
    let mut fae = user.start();
    let reply = fae.command("/status");
    assert!(reply.contains("does not accept the API token"), "{reply}");
    assert_send_and_receipt_explain(&mut fae, &peer, &["does not accept", "Restart Fae"]);
    fae.stop();
    assert_eq!(daemon.delivered(), 0);
}

#[test]
fn a_refusal_by_x0xd_is_not_blamed_on_the_token() {
    let daemon = FakeDaemon::start();
    daemon.require_token(TOKEN);
    let user = User::new("refusal", &daemon.addr);
    let mut fae = user.start();
    let reason = "reserved payloads are not allowed";
    daemon.refuse(reason);
    let peer = AgentId::from_bytes([0x42; 32]);
    fae.send_and_approve(&peer.to_hex(), "hello");
    let sent = fae.next_reply();
    assert!(sent.starts_with("Send failed (logical_id="), "{sent}");
    assert!(sent.ends_with(&format!("http=403): {reason}")), "{sent}");
    assert_eq!(
        fae.command(&format!("/receipt fae-1 {peer}")),
        format!("Receipt for fae-1 not checked: x0xd refused the request: {reason}. This does not mean the DM failed.")
    );
    fae.stop();
    assert_eq!(daemon.delivered(), 0);
}

/// Both say what is wrong with `x0xd` in the same words as `/status`, and neither says more about
/// the DM than is known.
fn assert_send_and_receipt_explain(fae: &mut Robot, peer: &AgentId, advice: &[&str]) {
    fae.send_and_approve(&peer.to_hex(), "hello");
    let sent = fae.next_reply();
    assert!(sent.starts_with("Send failed: cannot use x0xd"), "{sent}");
    let receipt = fae.command(&format!("/receipt fae-1 {peer}"));
    assert!(receipt.contains("cannot use x0xd at"), "{receipt}");
    assert!(
        receipt.ends_with("does not mean the DM failed."),
        "{receipt}"
    );
    assert!(!receipt.contains("limited time"), "{receipt}");
    for part in advice {
        assert!(
            sent.contains(part) && receipt.contains(part),
            "{sent}\n{receipt}"
        );
    }
}

#[test]
fn going_live_has_to_be_asked_for() {
    let user = User::new("explicit", &dead_address());
    for args in [
        &[][..],
        &["--jsonl"],
        &["--jsonl", "--confirm-notes"],
        &["--butler-url", "http://127.0.0.1:1"],
    ] {
        user.refused_with(args, "refusing implicit live transport");
    }
    for other in [
        &["--transport", "mock"][..],
        &["--api", "127.0.0.1:1"],
        &["--audit", "a"],
        &["--init-vault"],
    ] {
        let args = [&JSONL[..], other].concat();
        user.refused_with(&args, "--live cannot be combined with");
    }
    assert!(!user.home().exists());
}
