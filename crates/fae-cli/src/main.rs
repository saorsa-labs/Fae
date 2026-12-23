//! `fae` binary: interactive text-only REPL and `--jsonl` headless protocol mode.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use fae_cli::{parse_args, Session, TransportKind};
use fae_gate::{AuditLog, Gate, SystemClock};
use fae_io_v1::{BoundedText, Choice, Input, Output, Via};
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
    let config = parse_args(std::env::args().skip(1))?;
    let audit = match &config.audit_path {
        Some(path) => AuditLog::open_file(path).map_err(|e| format!("open audit log: {e}"))?,
        None => AuditLog::in_memory().0,
    };
    let gate = Gate::open(audit, Box::new(SystemClock::new()))
        .map_err(|e| format!("initialize gate: {e}"))?;

    match config.transport {
        TransportKind::Mock => {
            let client = X0xClient::new(MockTransport::new());
            let mut session = Session::new(gate, client);
            drive_session(&mut session, config.jsonl)
        }
        TransportKind::X0x => {
            let token = match &config.token_file {
                Some(path) => {
                    Some(ApiToken::load_from_file(path).map_err(|e| format!("load token: {e}"))?)
                }
                None => None,
            };
            let client = X0xClient::new(LoopbackHttp::new(config.api, token));
            let mut session = Session::new(gate, client);
            drive_session(&mut session, config.jsonl)
        }
    }
}

fn drive_session<T: X0xTransport>(session: &mut Session<T>, jsonl: bool) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();

    if jsonl {
        return session.run_jsonl(&mut reader, &mut writer);
    }

    run_interactive(session, &mut reader, &mut writer)
}

fn run_interactive<T: X0xTransport, R: BufRead, W: Write>(
    session: &mut Session<T>,
    reader: &mut R,
    writer: &mut W,
) -> Result<(), String> {
    writeln!(
        writer,
        "Fae PR 1 (text-only). Commands: /status, /inbox, /send <64-hex-agent-id> <text>, /quit"
    )
    .map_err(|e| e.to_string())?;

    let mut pending_ask: Option<(fae_io_v1::AskId, fae_io_v1::Sha256Hex)> = None;
    let mut line = String::new();

    loop {
        if pending_ask.is_some() {
            write!(writer, "confirm [approve/decline]> ").map_err(|e| e.to_string())?;
        } else {
            write!(writer, "fae> ").map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())?;

        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            let _ = session.retract_all_and_stop();
            writeln!(writer).map_err(|e| e.to_string())?;
            return Ok(());
        }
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
