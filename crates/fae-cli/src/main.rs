//! `fae` binary: interactive text-only REPL and `--jsonl` headless protocol mode.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use std::io::{self, BufRead, IsTerminal, Write};
use std::process::ExitCode;

use fae_butler::{Butler, LlamaClient};
use fae_cli::runtime::{self, Runtime};
use fae_cli::{parse_args, Session, TransportKind, COMMANDS};
use fae_io_v1::{read_bounded_line, BoundedText, Choice, Input, Output, Via, MAX_LINE_BYTES};
use fae_membrane::{escape_for_display, OwnerInputCap};
use fae_x0x::{ApiToken, LoopbackHttp, MockTransport, X0xClient, X0xTransport};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("fae: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let config = parse_args(std::env::args().skip(1), io::stdin().is_terminal())?;
    let runtime = runtime::open(&config)?;
    // Only a client: fae never starts a model server or downloads a model.
    let butler = config
        .butler_url
        .map(|url| Butler::new(LlamaClient::new(url)));

    match config.transport {
        TransportKind::Mock => {
            let client = X0xClient::new(MockTransport::new());
            drive_session(runtime, client, butler, config.jsonl)
        }
        TransportKind::X0x => {
            let token = match &config.token_file {
                Some(path) => {
                    Some(ApiToken::load_from_file(path).map_err(|e| format!("load token: {e}"))?)
                }
                None => None,
            };
            let client = X0xClient::new(LoopbackHttp::new(config.api, token));
            drive_session(runtime, client, butler, config.jsonl)
        }
    }
}

fn drive_session<T: X0xTransport>(
    runtime: Runtime,
    client: X0xClient<T>,
    butler: Option<Butler>,
    jsonl: bool,
) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let input_cap = OwnerInputCap::from_local_stdin(&reader);
    let mut session = Session::new(runtime.gate, client, input_cap)
        .with_vault(runtime.vault)
        .with_peers(runtime.peers)
        .with_butler(butler)
        .with_reconciliation(runtime.reconciliation);

    if jsonl {
        return session.run_jsonl(&mut reader, &mut writer);
    }

    run_interactive(&mut session, &mut reader, &mut writer)
}

fn run_interactive<T: X0xTransport, R: BufRead, W: Write>(
    session: &mut Session<T>,
    reader: &mut R,
    writer: &mut W,
) -> Result<(), String> {
    writeln!(writer, "Fae (text-only). Commands: {COMMANDS}, /quit").map_err(|e| e.to_string())?;
    for notice in session.startup_notices() {
        if let Output::Reply { text } = notice {
            writeln!(writer, "{text}").map_err(|e| e.to_string())?;
        }
    }

    let mut pending_ask: Option<(fae_io_v1::AskId, fae_io_v1::Sha256Hex)> = None;

    loop {
        if pending_ask.is_some() {
            write!(writer, "confirm [approve/decline]> ").map_err(|e| e.to_string())?;
        } else {
            write!(writer, "fae> ").map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())?;

        let line = match read_bounded_line(reader, MAX_LINE_BYTES) {
            Ok(Some(line)) => line,
            Ok(None) => {
                let _ = session.retract_all_and_stop();
                writeln!(writer).map_err(|e| e.to_string())?;
                return Ok(());
            }
            // Stop rather than resume: the unread tail of an oversized line
            // would otherwise be parsed as fresh commands or approvals.
            Err(e) => {
                let _ = session.retract_all_and_stop();
                return Err(format!(
                    "input error: {}",
                    escape_for_display(&e.to_string())
                ));
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            let _ = session.retract_all_and_stop();
            return Ok(());
        }

        let input = if let Some((ask_id, digest)) = pending_ask.take() {
            let choice = match trimmed.to_ascii_lowercase().as_str() {
                "approve" | "yes" | "y" => Choice::Approve,
                _ => Choice::Decline,
            };
            Input::Decide {
                ask_id,
                via: Via::Typed,
                choice,
                shown_sha256: digest,
            }
        } else {
            let text = match BoundedText::<4096>::new(trimmed) {
                Ok(t) => t,
                Err(e) => {
                    writeln!(writer, "error: {e}").map_err(|err| err.to_string())?;
                    continue;
                }
            };
            Input::Say {
                via: Via::Typed,
                text,
            }
        };

        for out in session.handle_input(input) {
            match out {
                Output::Reply { text } => {
                    writeln!(writer, "{text}").map_err(|e| e.to_string())?;
                }
                Output::Ask {
                    ask_id,
                    shown,
                    shown_sha256,
                } => {
                    writeln!(writer, "CONFIRM ({ask_id}): {shown}").map_err(|e| e.to_string())?;
                    writeln!(writer, "sha256: {shown_sha256}").map_err(|e| e.to_string())?;
                    pending_ask = Some((ask_id, shown_sha256));
                }
                Output::Retract { ask_id } => {
                    writeln!(writer, "[retracted {ask_id}]").map_err(|e| e.to_string())?;
                }
                Output::Status { .. } => {}
            }
        }
        if session.is_stopped() {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use fae_gate::{AuditLog, Gate, ManualClock};
    use fae_membrane::AgentId;

    use super::*;

    fn drive(input: Vec<u8>) -> (Result<(), String>, String, MockTransport) {
        let gate = Gate::open(
            AuditLog::in_memory().0,
            Box::new(ManualClock::new(100_000, 0)),
        )
        .expect("gate");
        let transport = MockTransport::new();
        let cap = OwnerInputCap::from_local_stdin(&io::stdin().lock());
        let mut session = Session::new(gate, X0xClient::new(transport.clone()), cap);
        let mut out = Vec::new();
        let res = run_interactive(&mut session, &mut Cursor::new(input), &mut out);
        (res, String::from_utf8(out).expect("utf8"), transport)
    }

    #[test]
    fn interactive_approve_sends_once_and_other_answers_decline() {
        let peer = AgentId::from_bytes([0x42; 32]).to_hex();
        let (res, out, transport) = drive(format!("/send {peer} hi\nyes\n/quit\n").into_bytes());
        assert!(res.is_ok());
        assert!(out.contains("Sent DM"), "{out}");
        assert_eq!(transport.recorded_calls().len(), 1);

        let (res, out, transport) = drive(format!("/send {peer} hi\nnope\n").into_bytes());
        assert!(res.is_ok());
        assert!(out.contains("Declined."), "{out}");
        assert!(transport.recorded_calls().is_empty());
    }

    #[test]
    fn interactive_shows_startup_notices_before_the_first_prompt() {
        let path =
            std::env::temp_dir().join(format!("fae-notice-{}.audit.jsonl", std::process::id()));
        std::fs::write(&path, "{\"event\":").expect("seed torn log");
        let (audit, reconciliation) = AuditLog::open_file_and_reconcile(&path).expect("open");
        let gate = Gate::open(audit, Box::new(ManualClock::new(1, 0))).expect("gate");
        let cap = OwnerInputCap::from_local_stdin(&io::stdin().lock());
        let mut session = Session::new(gate, X0xClient::new(MockTransport::new()), cap)
            .with_reconciliation(reconciliation);
        let mut out = Vec::new();
        run_interactive(&mut session, &mut Cursor::new(b"/quit\n"), &mut out).expect("run");
        let out = String::from_utf8(out).expect("utf8");
        let notice = out.find("removed 9 trailing bytes").expect("notice shown");
        assert!(notice < out.find("fae> ").expect("prompt"), "{out}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn interactive_oversized_line_stops_without_running_its_tail() {
        let peer = AgentId::from_bytes([0x42; 32]).to_hex();
        let mut input = format!("/send {peer} hi\n").into_bytes();
        // The bytes just past the cap would read as an approval if resumed.
        input.extend(std::iter::repeat_n(b'x', MAX_LINE_BYTES + 1));
        input.extend_from_slice(b"yes\nyes\n");
        let (res, _, transport) = drive(input);
        assert!(res.unwrap_err().contains("input error"));
        assert!(transport.recorded_calls().is_empty());
    }
}
