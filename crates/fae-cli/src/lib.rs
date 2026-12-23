//! Minimal text-only CLI and JSONL session driver wiring
//! `fae-io-v1 -> fae-gate -> fae-membrane -> fae-x0x`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;

use fae_gate::{Action, Gate, Origin, Outcome, PendingId, Taint};
use fae_io_v1::{
    encode_output_line, parse_input_line, read_bounded_line, shown_sha256, AskId, BoundedText,
    Choice, Input, Output, Sha256Hex, State, Via, MAX_LINE_BYTES, PROTOCOL_VERSION,
};
use fae_membrane::{AgentId, Compartment, DataTier, Label, OwnerText, Recipient, RecipientSet};
use fae_x0x::{LoopbackAddr, SendOutcome, X0xClient, X0xTransport};

/// Selected backend transport for `fae`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    Mock,
    X0x,
}

/// Parsed CLI configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliConfig {
    pub jsonl: bool,
    pub transport: TransportKind,
    pub api: LoopbackAddr,
    pub token_file: Option<PathBuf>,
    pub audit_path: Option<PathBuf>,
}

/// Parse command-line arguments (excluding `argv[0]`).
///
/// In `--jsonl` mode, `--transport mock|x0x` MUST be explicitly provided so
/// headless stdin cannot silently mutate a live `x0xd` daemon by accident.
pub fn parse_args<I, S>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut jsonl = false;
    let mut transport: Option<TransportKind> = None;
    let mut api = LoopbackAddr::parse("127.0.0.1:12700")
        .map_err(|e| format!("internal default loopback error: {e}"))?;
    let mut token_file = None;
    let mut audit_path = None;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_ref() {
            "--jsonl" => jsonl = true,
            "--transport" => {
                let val = iter.next().ok_or_else(|| {
                    "missing value for --transport (expected mock|x0x)".to_owned()
                })?;
                transport = Some(match val.as_ref() {
                    "mock" => TransportKind::Mock,
                    "x0x" => TransportKind::X0x,
                    other => {
                        return Err(format!(
                            "invalid --transport {other:?} (expected mock or x0x)"
                        ));
                    }
                });
            }
            "--api" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --api (expected <ip>:<port>)".to_owned())?;
                api = LoopbackAddr::parse(val.as_ref())
                    .map_err(|e| format!("invalid --api address: {e}"))?;
            }
            "--token-file" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --token-file".to_owned())?;
                token_file = Some(PathBuf::from(val.as_ref()));
            }
            "--audit" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --audit".to_owned())?;
                audit_path = Some(PathBuf::from(val.as_ref()));
            }
            "--help" | "-h" => {
                return Err(usage_text().to_owned());
            }
            other => {
                return Err(format!("unknown argument {other:?}\n{}", usage_text()));
            }
        }
    }

    let transport = match (jsonl, transport) {
        (true, None) => {
            return Err(
                "--jsonl requires explicit --transport mock|x0x (refusing implicit live transport)"
                    .to_owned(),
            );
        }
        (_, Some(t)) => t,
        (false, None) => TransportKind::X0x,
    };

    Ok(CliConfig {
        jsonl,
        transport,
        api,
        token_file,
        audit_path,
    })
}

pub fn usage_text() -> &'static str {
    "Usage: fae [--jsonl] [--transport mock|x0x] [--api 127.0.0.1:12700] [--token-file PATH] [--audit PATH]"
}

/// Text-only session coordinating `fae-io-v1`, `fae-gate`, `fae-membrane`, and `fae-x0x`.
pub struct Session<T: X0xTransport> {
    gate: Gate,
    client: X0xClient<T>,
    open_asks: BTreeMap<String, PendingId>,
    stopped: bool,
}

impl<T: X0xTransport> Session<T> {
    pub fn new(gate: Gate, client: X0xClient<T>) -> Self {
        Self {
            gate,
            client,
            open_asks: BTreeMap::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn client(&self) -> &X0xClient<T> {
        &self.client
    }

    /// Process a single `fae-io-v1` `Input` frame and return the resulting `Output` frames.
    pub fn handle_input(&mut self, input: Input) -> Vec<Output> {
        if self.stopped {
            return vec![Output::Status {
                state: State::Stopped,
            }];
        }

        match input {
            Input::Hello { version } => {
                if version != PROTOCOL_VERSION {
                    vec![reply_truncated(&format!(
                        "Unsupported protocol version {version}; expected {PROTOCOL_VERSION}."
                    ))]
                } else {
                    vec![Output::Status {
                        state: State::Ready,
                    }]
                }
            }
            Input::Say { via, text } => self.handle_say(via, text),
            Input::Decide {
                ask_id,
                via,
                choice,
                shown_sha256,
            } => self.handle_decide(ask_id, via, choice, shown_sha256),
            Input::Stop {} => self.retract_all_and_stop(),
        }
    }

    /// Retract all open asks and transition cleanly to `State::Stopped`.
    pub fn retract_all_and_stop(&mut self) -> Vec<Output> {
        let mut out = Vec::new();
        let pending_ids: Vec<(String, PendingId)> =
            std::mem::take(&mut self.open_asks).into_iter().collect();
        for (ask_str, pending_id) in pending_ids {
            let _ = self.gate.decline(&pending_id);
            if let Ok(ask_id) = AskId::new(ask_str) {
                out.push(Output::Retract { ask_id });
            }
        }
        self.stopped = true;
        out.push(Output::Status {
            state: State::Stopped,
        });
        out
    }

    fn handle_say(&mut self, via: Via, text: BoundedText<4096>) -> Vec<Output> {
        let mut out = vec![Output::Status {
            state: State::Thinking,
        }];
        let owner_text = OwnerText::from_owner_input(text.into_inner());
        let trimmed = owner_text.as_str().trim();

        if trimmed == "/status" {
            let msg = match (self.client.health(), self.client.status()) {
                (Ok(h), Ok(s)) => format!(
                    "x0xd health={} version={} healthy={} connected_peers={}",
                    h.status,
                    h.version.as_deref().unwrap_or("unknown"),
                    s.healthy,
                    s.connected_peers
                ),
                (Err(e), _) | (_, Err(e)) => format!("Status error: {e}"),
            };
            out.push(reply_truncated(&msg));
        } else if trimmed == "/inbox" {
            let msg = match self.client.dm_events().and_then(|mut s| s.collect_all()) {
                Ok(dms) if dms.is_empty() => "Inbox is empty.".to_owned(),
                Ok(dms) => {
                    let mut lines = Vec::with_capacity(dms.len());
                    for dm in dms {
                        let preview = dm.body.redacted_preview(256);
                        lines.push(format!("[untrusted peer {}]: {preview}", dm.sender));
                    }
                    lines.join("\n")
                }
                Err(e) => format!("Inbox error: {e}"),
            };
            out.push(reply_truncated(&msg));
        } else if let Some(rest) = trimmed.strip_prefix("/send ") {
            out.extend(self.handle_send_command(via, rest));
        } else {
            out.push(reply_truncated(
                "Fae PR 1 (text-only): supported commands are /status, /inbox, /send <64-hex-agent-id> <text>.",
            ));
        }

        out.push(Output::Status {
            state: State::Ready,
        });
        out
    }

    fn handle_send_command(&mut self, via: Via, rest: &str) -> Vec<Output> {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let Some(agent_str) = parts.next() else {
            return vec![reply_truncated(
                "Usage: /send <64-hex-agent-id> <message text>",
            )];
        };
        let Some(body_raw) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            return vec![reply_truncated(
                "Usage: /send <64-hex-agent-id> <message text>",
            )];
        };

        let to = match AgentId::parse(agent_str) {
            Ok(id) => id,
            Err(e) => return vec![reply_truncated(&format!("Invalid recipient: {e}"))],
        };
        let comp = match Compartment::parse("dm") {
            Ok(c) => c,
            Err(e) => return vec![reply_truncated(&format!("Internal compartment error: {e}"))],
        };

        let origin = match via {
            Via::Typed => Origin::OwnerTyped,
            Via::Speech => Origin::OwnerSpeech,
        };
        let action = Action::SendDm {
            to,
            body: body_raw.to_owned(),
            label: Label {
                tier: DataTier::T3Shareable(RecipientSet::singleton(Recipient::Agent(to))),
                compartment: comp.clone(),
            },
            from_compartment: comp,
        };

        match self.gate.propose(origin, Taint::Clean, action) {
            Ok(pending) => {
                let ask_id_str = pending.id().as_str().to_owned();
                let Ok(ask_id) = AskId::new(ask_id_str.clone()) else {
                    let _ = self.gate.decline(pending.id());
                    return vec![reply_truncated("Internal ask_id length error.")];
                };
                let Ok(shown) = BoundedText::<4096>::new(pending.shown()) else {
                    let _ = self.gate.decline(pending.id());
                    return vec![reply_truncated("Approval prompt exceeded 4096 bytes.")];
                };
                let digest = shown_sha256(shown.as_str());
                self.open_asks.insert(ask_id_str, pending.id().clone());
                vec![Output::Ask {
                    ask_id,
                    shown,
                    shown_sha256: digest,
                }]
            }
            Err(e) => vec![reply_truncated(&format!("Denied: {e}"))],
        }
    }

    fn handle_decide(
        &mut self,
        ask_id: AskId,
        via: Via,
        choice: Choice,
        digest: Sha256Hex,
    ) -> Vec<Output> {
        let Some(pending_id) = self.open_asks.remove(ask_id.as_str()) else {
            return vec![reply_truncated("No pending confirmation with that ask_id.")];
        };

        if via == Via::Speech {
            let _ = self.gate.decline(&pending_id);
            return vec![
                Output::Retract { ask_id },
                reply_truncated("Denied: speech input cannot approve commits in PR 1."),
            ];
        }

        match choice {
            Choice::Decline => {
                let _ = self.gate.decline(&pending_id);
                vec![Output::Retract { ask_id }, reply_truncated("Declined.")]
            }
            Choice::Pick(_) => {
                let _ = self.gate.decline(&pending_id);
                vec![
                    Output::Retract { ask_id },
                    reply_truncated("Denied: pick choice is not valid for DM confirmation."),
                ]
            }
            Choice::Approve => {
                let capsule = match self.gate.approve(&pending_id, *digest.as_bytes()) {
                    Ok(c) => c,
                    Err(e) => {
                        return vec![
                            Output::Retract { ask_id },
                            reply_truncated(&format!("Approval rejected: {e}")),
                        ];
                    }
                };
                let auth = match self.gate.authorise(capsule) {
                    Ok(a) => a,
                    Err(e) => {
                        return vec![
                            Output::Retract { ask_id },
                            reply_truncated(&format!("Authorization denied: {e}")),
                        ];
                    }
                };

                let send_res = self.client.send_dm(&auth);
                let (outcome, reply_msg) = match send_res {
                    Ok(SendOutcome::Committed { logical_id }) => (
                        Outcome::Committed,
                        format!("Sent DM (logical_id={logical_id}, outcome=committed)."),
                    ),
                    Ok(SendOutcome::Unknown {
                        logical_id,
                        http_status,
                    }) => (
                        Outcome::Unknown,
                        format!(
                            "DM outcome unknown (logical_id={logical_id}, http={http_status}); check /direct/receipt before retrying."
                        ),
                    ),
                    Err(e) => (Outcome::Failed, format!("Send failed: {e}")),
                };

                if let Err(e) = self.gate.settle(auth, outcome) {
                    return vec![reply_truncated(&format!(
                        "{reply_msg} (warning: audit settle error: {e})"
                    ))];
                }
                vec![reply_truncated(&reply_msg)]
            }
        }
    }

    /// Run headless `--jsonl` protocol loop over `reader` and `writer`.
    ///
    /// Emits strictly valid `fae-io-v1` JSONL lines to `writer`. EOF acts as
    /// `Input::Stop {}` and retracts all open asks.
    pub fn run_jsonl<R: BufRead, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<(), String> {
        write_outputs(
            writer,
            &[Output::Status {
                state: State::Ready,
            }],
        )?;

        loop {
            let line = match read_bounded_line(reader, MAX_LINE_BYTES) {
                Ok(Some(l)) => l,
                Ok(None) => {
                    if !self.stopped {
                        let outputs = self.retract_all_and_stop();
                        write_outputs(writer, &outputs)?;
                    }
                    return Ok(());
                }
                Err(e) => {
                    write_outputs(writer, &[reply_truncated(&format!("Frame error: {e}"))])?;
                    let outputs = self.retract_all_and_stop();
                    write_outputs(writer, &outputs)?;
                    return Ok(());
                }
            };

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let input = match parse_input_line(trimmed) {
                Ok(inp) => inp,
                Err(e) => {
                    write_outputs(writer, &[reply_truncated(&format!("Invalid input: {e}"))])?;
                    continue;
                }
            };

            let outputs = self.handle_input(input);
            write_outputs(writer, &outputs)?;
            if self.stopped {
                return Ok(());
            }
        }
    }
}

fn write_outputs<W: Write>(writer: &mut W, outputs: &[Output]) -> Result<(), String> {
    for output in outputs {
        let encoded = encode_output_line(output).map_err(|e| e.to_string())?;
        writer
            .write_all(encoded.as_bytes())
            .and_then(|()| writer.write_all(b"\n"))
            .map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

fn reply_truncated(msg: &str) -> Output {
    if let Ok(text) = BoundedText::<4096>::new(msg) {
        return Output::Reply { text };
    }
    let mut end = 0;
    for (idx, ch) in msg.char_indices() {
        if idx + ch.len_utf8() > 4090 {
            break;
        }
        end = idx + ch.len_utf8();
    }
    let truncated = format!("{}...", &msg[..end]);
    let text = BoundedText::<4096>::new(truncated).unwrap_or_else(|_| BoundedText::<4096>::empty());
    Output::Reply { text }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use fae_gate::{AuditLog, Gate, ManualClock};
    use fae_membrane::AgentId;
    use fae_x0x::{MockTransport, X0xClient};

    use super::*;

    fn new_mock_session() -> (Session<MockTransport>, MockTransport) {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(100_000, 0))).expect("gate");
        let transport = MockTransport::new();
        let client = X0xClient::new(transport.clone());
        (Session::new(gate, client), transport)
    }

    #[test]
    fn jsonl_mode_requires_explicit_transport() {
        assert!(parse_args(["--jsonl"]).is_err());
        let cfg = parse_args(["--jsonl", "--transport", "mock"]).expect("valid");
        assert!(cfg.jsonl);
        assert_eq!(cfg.transport, TransportKind::Mock);
    }

    #[test]
    fn jsonl_end_to_end_send_approve_and_decline() {
        let peer_hex = AgentId::from_bytes([0x42; 32]).to_hex();

        // 1. Approve flow.
        let (mut session, transport) = new_mock_session();
        let say = Input::Say {
            via: Via::Typed,
            text: BoundedText::new(format!("/send {peer_hex} hello from pr1")).expect("fits"),
        };
        let outs = session.handle_input(say);
        let (ask_id, digest) = outs
            .iter()
            .find_map(|o| match o {
                Output::Ask {
                    ask_id,
                    shown_sha256,
                    ..
                } => Some((ask_id.clone(), *shown_sha256)),
                _ => None,
            })
            .expect("expected Ask output");

        // No network call before approval!
        assert!(transport.recorded_calls().is_empty());

        let decide_outs = session.handle_input(Input::Decide {
            ask_id,
            via: Via::Typed,
            choice: Choice::Approve,
            shown_sha256: digest,
        });
        assert!(decide_outs
            .iter()
            .any(|o| matches!(o, Output::Reply { text } if text.as_str().contains("Sent DM"))));
        assert_eq!(transport.recorded_calls().len(), 1);
        assert_eq!(transport.recorded_calls()[0].path, "/direct/send");

        // 2. Decline flow sends zero DMs.
        let (mut session2, transport2) = new_mock_session();
        let outs2 = session2.handle_input(Input::Say {
            via: Via::Typed,
            text: BoundedText::new(format!("/send {peer_hex} never send this")).expect("fits"),
        });
        let (ask_id2, digest2) = outs2
            .iter()
            .find_map(|o| match o {
                Output::Ask {
                    ask_id,
                    shown_sha256,
                    ..
                } => Some((ask_id.clone(), *shown_sha256)),
                _ => None,
            })
            .expect("expected Ask");

        let decline_outs = session2.handle_input(Input::Decide {
            ask_id: ask_id2,
            via: Via::Typed,
            choice: Choice::Decline,
            shown_sha256: digest2,
        });
        assert!(decline_outs
            .iter()
            .any(|o| matches!(o, Output::Retract { .. })));
        assert!(decline_outs
            .iter()
            .any(|o| matches!(o, Output::Reply { text } if text.as_str() == "Declined.")));
        assert!(transport2.recorded_calls().is_empty());
    }

    #[test]
    fn jsonl_eof_retracts_open_asks_and_emits_only_valid_protocol_lines() {
        let peer_hex = AgentId::from_bytes([0x12; 32]).to_hex();
        let (mut session, transport) = new_mock_session();

        let input_lines = format!(
            "{{\"type\":\"hello\",\"version\":1}}\n\
             {{\"type\":\"say\",\"via\":\"typed\",\"text\":\"/status\"}}\n\
             {{\"type\":\"say\",\"via\":\"typed\",\"text\":\"/send {peer_hex} pending msg\"}}\n"
        );
        let mut reader = Cursor::new(input_lines.into_bytes());
        let mut out_buf = Vec::new();
        session
            .run_jsonl(&mut reader, &mut out_buf)
            .expect("run_jsonl");

        let out_str = String::from_utf8(out_buf).expect("utf8");
        let parsed: Vec<Output> = out_str
            .lines()
            .map(|l| serde_json::from_str::<Output>(l).expect("every stdout line must be Output"))
            .collect();

        assert!(parsed.iter().any(|o| matches!(o, Output::Ask { .. })));
        assert!(parsed.iter().any(|o| matches!(o, Output::Retract { .. })));
        assert_eq!(
            parsed.last(),
            Some(&Output::Status {
                state: State::Stopped
            })
        );
        // Only /status called health+status; /send was retracted on EOF without sending.
        assert!(transport
            .recorded_calls()
            .iter()
            .all(|c| c.path != "/direct/send"));
    }

    #[test]
    fn secret_in_send_body_is_denied_before_ask() {
        let peer_hex = AgentId::from_bytes([0x55; 32]).to_hex();
        let (mut session, transport) = new_mock_session();
        let secret_body = format!("my key is {}{}", "sk-", "abcdefghijklmnop");
        let outs = session.handle_input(Input::Say {
            via: Via::Typed,
            text: BoundedText::new(format!("/send {peer_hex} {secret_body}")).expect("fits"),
        });
        assert!(!outs.iter().any(|o| matches!(o, Output::Ask { .. })));
        assert!(outs
            .iter()
            .any(|o| matches!(o, Output::Reply { text } if text.as_str().contains("Denied"))));
        assert!(transport.recorded_calls().is_empty());
    }
}
