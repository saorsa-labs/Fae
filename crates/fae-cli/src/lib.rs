//! Minimal text-only CLI and JSONL session driver wiring
//! `fae-io-v1 -> fae-gate -> fae-membrane -> fae-x0x`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod runtime;

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

use fae_gate::{
    Action, Effect, Gate, GateError, IntentState, LocalWriteOp, Origin, Outcome, PendingId,
    Reconciliation, TailRepair, Taint,
};
use fae_io_v1::{
    encode_output_line, parse_input_line, read_bounded_line, AskId, BoundedText, Choice, Input,
    Output, Sha256Hex, State, Via, MAX_LINE_BYTES, PROTOCOL_VERSION,
};
use fae_membrane::{
    escape_for_display, should_block_remote_egress, AgentId, Compartment, DataTier, Label,
    MembraneError, OwnerInputCap, Recipient, RecipientSet,
};
use fae_vault::{LoadedText, NewRecord, Record, RecordId, RecordKind, Vault};
use fae_x0x::{LoopbackAddr, SendOutcome, X0xClient, X0xTransport};

/// Maximum stored direct messages replayed by one `/inbox` command.
const INBOX_LIMIT: usize = 100;

/// Wall-clock budget for one `/inbox` drain.
const INBOX_DEADLINE: Duration = Duration::from_secs(5);

/// Compartment used by `/remember` and `/recall`.
pub const NOTES_COMPARTMENT: &str = "notes";

/// Most records shown by one `/recall`.
const RECALL_LIMIT: usize = 10;

/// Most characters shown per recalled record, so one long note cannot crowd out the
/// rest of a 4096-byte reply.
const RECALL_PREVIEW_CHARS: usize = 300;

/// Most unresolved sends listed individually at startup.
const STARTUP_UNKNOWN_LIMIT: usize = 10;

/// Command summary shown to the owner.
pub const COMMANDS: &str = "/status, /inbox, /send <64-hex-agent-id> <text>, /receipt <logical_id> [<64-hex-agent-id>], /remember <text>, /recall <query>";

const NO_VAULT: &str =
    "No vault configured. Start fae with --vault PATH and --vault-key-file PATH.";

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
    pub vault: Option<VaultConfig>,
}

/// Location of the encrypted vault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultConfig {
    pub path: PathBuf,
    pub key_file: PathBuf,
    /// Create the vault, and its key file, if they do not exist yet.
    pub init: bool,
}

/// Parse command-line arguments (excluding `argv[0]`).
///
/// `--transport mock|x0x` MUST be explicit in `--jsonl` mode and whenever
/// `stdin_is_terminal` is false, so headless or piped stdin cannot silently
/// mutate a live `x0xd` daemon by accident.
///
/// The live `x0x` transport also requires `--audit <PATH>`: irreversible sends
/// must leave a durable Intent/Settlement trail. Only `mock` may audit in memory.
///
/// `--vault` and `--vault-key-file` are optional but must be given together. A missing
/// vault is an error unless `--init-vault` is given, because silently starting a new one
/// would also discard replay history.
pub fn parse_args<I, S>(args: I, stdin_is_terminal: bool) -> Result<CliConfig, String>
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
    let mut vault_path = None;
    let mut vault_key_file = None;
    let mut init_vault = false;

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
            "--vault" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --vault".to_owned())?;
                vault_path = Some(PathBuf::from(val.as_ref()));
            }
            "--vault-key-file" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --vault-key-file".to_owned())?;
                vault_key_file = Some(PathBuf::from(val.as_ref()));
            }
            "--init-vault" => init_vault = true,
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
        (false, None) if !stdin_is_terminal => {
            return Err(
                "piped stdin requires explicit --transport mock|x0x (refusing implicit live transport)"
                    .to_owned(),
            );
        }
        (false, None) => TransportKind::X0x,
    };
    if transport == TransportKind::X0x && audit_path.is_none() {
        return Err(
            "live x0x transport requires --audit <PATH> for a durable audit log (use --transport mock for in-memory audit)"
                .to_owned(),
        );
    }

    let vault = match (vault_path, vault_key_file) {
        (Some(path), Some(key_file)) => Some(VaultConfig {
            path,
            key_file,
            init: init_vault,
        }),
        (None, None) if init_vault => {
            return Err("--init-vault requires --vault and --vault-key-file".to_owned());
        }
        (None, None) => None,
        _ => return Err("--vault and --vault-key-file must be given together".to_owned()),
    };

    Ok(CliConfig {
        jsonl,
        transport,
        api,
        token_file,
        audit_path,
        vault,
    })
}

pub fn usage_text() -> &'static str {
    "Usage: fae [--jsonl] [--transport mock|x0x] [--api 127.0.0.1:12700] [--token-file PATH] [--audit PATH] [--vault PATH --vault-key-file PATH [--init-vault]]\n\
     --audit is required for the live x0x transport (the default on a terminal).\n\
     --transport is required with --jsonl or when stdin is not a terminal.\n\
     --init-vault creates the vault and its key file if they do not exist yet."
}

/// Text-only session coordinating `fae-io-v1`, `fae-gate`, `fae-membrane`, `fae-vault`,
/// and `fae-x0x`.
pub struct Session<T: X0xTransport> {
    gate: Gate,
    client: X0xClient<T>,
    input_cap: OwnerInputCap,
    open_asks: BTreeMap<String, PendingId>,
    vault: Option<Vault>,
    /// Authorised sends by `logical_id`, from the audit log and from this session.
    sends: BTreeMap<String, IntentState>,
    tail: TailRepair,
    stopped: bool,
}

impl<T: X0xTransport> Session<T> {
    /// `input_cap` proves the caller holds the local owner's stdin, the only
    /// boundary at which session input may be admitted as `OwnerText`.
    pub fn new(gate: Gate, client: X0xClient<T>, input_cap: OwnerInputCap) -> Self {
        Self {
            gate,
            client,
            input_cap,
            open_asks: BTreeMap::new(),
            vault: None,
            sends: BTreeMap::new(),
            tail: TailRepair::None,
            stopped: false,
        }
    }

    /// Enable `/remember` and `/recall`.
    pub fn with_vault(mut self, vault: Option<Vault>) -> Self {
        self.vault = vault;
        self
    }

    /// Carry over the sends of earlier runs, as reconciled from the audit log.
    pub fn with_reconciliation(mut self, reconciliation: Reconciliation) -> Self {
        self.sends = reconciliation.intents;
        self.tail = reconciliation.tail;
        self
    }

    /// Notices about earlier runs, to show before the first input.
    pub fn startup_notices(&self) -> Vec<Output> {
        let mut out = Vec::new();
        if let TailRepair::Truncated { discarded_bytes } = self.tail {
            out.push(reply_truncated(&format!(
                "Startup: the audit log ended in an interrupted write; removed {discarded_bytes} trailing bytes."
            )));
        }
        let unknown: Vec<_> = self
            .sends
            .iter()
            .filter(|(_, state)| state.outcome() == Outcome::Unknown)
            .collect();
        if unknown.is_empty() {
            return out;
        }
        let mut lines = vec![format!(
            "Startup: {} earlier DM(s) have an unknown outcome and may have been delivered. Check with /receipt <logical_id> before sending again:",
            unknown.len()
        )];
        for (logical_id, state) in unknown.iter().take(STARTUP_UNKNOWN_LIMIT) {
            let to = state
                .recipient()
                .map_or_else(|| "unrecorded recipient".to_owned(), |id| id.to_hex());
            lines.push(format!("{} to {to}", escape_for_display(logical_id)));
        }
        if unknown.len() > STARTUP_UNKNOWN_LIMIT {
            lines.push(format!(
                "and {} more",
                unknown.len() - STARTUP_UNKNOWN_LIMIT
            ));
        }
        out.push(reply_truncated(&lines.join("\n")));
        out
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
        let owner_text = self.input_cap.admit(text.into_inner());
        let trimmed = owner_text.as_str().trim();

        if trimmed == "/status" {
            let msg = match (self.client.health(), self.client.status()) {
                (Ok(h), Ok(s)) => format!(
                    "x0xd health={} status={} version={} peers={} send_ready_peers={} warnings={}",
                    escape_for_display(&h.status),
                    escape_for_display(&s.status),
                    escape_for_display(&s.version),
                    s.peers,
                    s.send_ready_peers,
                    s.warnings.len()
                ),
                (Err(e), _) | (_, Err(e)) => format!("Status error: {}", escaped(&e)),
            };
            out.push(reply_truncated(&msg));
        } else if trimmed == "/inbox" {
            // Replay stored history up to the `live` marker; the plain stream never ends.
            let inbox = self
                .client
                .dm_events_backfill(INBOX_LIMIT)
                .and_then(|mut s| s.collect_bounded(INBOX_LIMIT, INBOX_DEADLINE));
            let msg = match inbox {
                Ok(dms) if dms.is_empty() => "Inbox is empty.".to_owned(),
                Ok(dms) => {
                    let mut lines = Vec::with_capacity(dms.len());
                    for dm in dms {
                        let preview = dm.body.redacted_preview(256);
                        lines.push(format!("[untrusted peer {}]: {preview}", dm.sender));
                    }
                    lines.join("\n")
                }
                Err(e) => format!("Inbox error: {}", escaped(&e)),
            };
            out.push(reply_truncated(&msg));
        } else if let Some(rest) = trimmed.strip_prefix("/send ") {
            out.extend(self.handle_send_command(via, rest));
        } else if let Some(rest) = command_args(trimmed, "/receipt") {
            out.push(reply_truncated(&self.handle_receipt_command(via, rest)));
        } else if let Some(rest) = command_args(trimmed, "/remember") {
            out.push(reply_truncated(&self.handle_remember_command(via, rest)));
        } else if let Some(rest) = command_args(trimmed, "/recall") {
            out.push(reply_truncated(&self.handle_recall_command(via, rest)));
        } else {
            out.push(reply_truncated(&format!(
                "Fae (text-only): supported commands are {COMMANDS}."
            )));
        }

        out.push(Output::Status {
            state: State::Ready,
        });
        out
    }

    /// Store owner text locally. This is a reversible draft, so it needs the matrix but
    /// no approval capsule.
    fn handle_remember_command(&self, via: Via, text: &str) -> String {
        if text.is_empty() {
            return "Usage: /remember <text>".to_owned();
        }
        let Some(vault) = &self.vault else {
            return NO_VAULT.to_owned();
        };
        let secret = should_block_remote_egress(text);
        let tier = if secret {
            DataTier::T0Secret
        } else {
            DataTier::T2Private
        };
        let (id, compartment) = match (RecordId::random(), notes_compartment()) {
            (Ok(id), Ok(compartment)) => (id, compartment),
            (Err(e), _) => return format!("Not remembered: {}", escaped(&e)),
            (_, Err(e)) => return format!("Not remembered: {}", escaped(&e)),
        };
        let text = self.input_cap.admit(text.to_owned());
        let written = self.gate.local_write(
            &origin_of(via),
            Taint::Clean,
            LocalWriteOp::Remember,
            &id.to_string(),
            |now_ms| {
                vault.insert_record(NewRecord {
                    id,
                    kind: RecordKind::Memory,
                    label: Label { tier, compartment },
                    text: text.into(),
                    now_ms,
                })
            },
        );
        match written {
            Ok(Ok(())) if secret => format!(
                "Remembered as a secret (id {id}). It looks like a credential, so it is stored encrypted and will not appear in /recall."
            ),
            Ok(Ok(())) => format!("Remembered (id {id})."),
            Ok(Err(e)) => format!("Not remembered: {}", escaped(&e)),
            Err(e @ GateError::MatrixDenied(_)) => format!("Denied: {}", escaped(&e)),
            Err(e) => format!(
                "Audit error, so the note may not have been stored: {}",
                escaped(&e)
            ),
        }
    }

    fn handle_recall_command(&self, via: Via, query: &str) -> String {
        if query.is_empty() {
            return "Usage: /recall <query>".to_owned();
        }
        let Some(vault) = &self.vault else {
            return NO_VAULT.to_owned();
        };
        if let Err(e) = self
            .gate
            .authorise_local(&origin_of(via), Effect::Read, Taint::Clean)
        {
            return format!("Denied: {}", escaped(&e));
        }
        let compartment = match notes_compartment() {
            Ok(c) => c,
            Err(e) => return format!("Recall error: {}", escaped(&e)),
        };
        match vault.search(&compartment, query, RECALL_LIMIT) {
            Ok(hits) if hits.is_empty() => "Nothing found.".to_owned(),
            Ok(hits) => hits.iter().map(recall_line).collect::<Vec<_>>().join("\n"),
            Err(e) => format!("Recall error: {}", escaped(&e)),
        }
    }

    /// Look up a delivery receipt, and settle an unknown send if it proves delivery.
    fn handle_receipt_command(&mut self, via: Via, args: &str) -> String {
        const USAGE: &str = "Usage: /receipt <logical_id> [<64-hex-agent-id>]";
        let mut parts = args.split_whitespace();
        let (Some(logical_id), agent, None) = (parts.next(), parts.next(), parts.next()) else {
            return USAGE.to_owned();
        };
        if let Err(e) = self
            .gate
            .authorise_local(&origin_of(via), Effect::Read, Taint::Clean)
        {
            return format!("Denied: {}", escaped(&e));
        }
        let to = match agent {
            Some(hex) => match AgentId::parse(hex) {
                Ok(id) => id,
                Err(e) => return format!("Invalid recipient: {}", escaped(&e)),
            },
            None => match self.sends.get(logical_id).and_then(IntentState::recipient) {
                Some(id) => id,
                None => {
                    return format!("No recorded recipient for that logical_id. {USAGE}");
                }
            },
        };

        let shown_id = escape_for_display(logical_id);
        let receipt = match self.client.dm_receipt(logical_id, &to) {
            Ok(receipt) => receipt,
            Err(e) => {
                return format!(
                    "No receipt for {shown_id}: {}. x0xd keeps receipts only for a limited time, so this does not mean the DM failed.",
                    escaped(&e)
                );
            }
        };
        if receipt.logical_id != logical_id || receipt.agent_id != to {
            return format!("Receipt error: x0xd answered for a different DM than {shown_id}.");
        }
        let mut msg = format!(
            "Receipt for {shown_id} to {to}: status={}",
            escape_for_display(&receipt.status)
        );
        if let Some(error) = &receipt.error {
            msg.push_str(&format!(" error={}", escape_for_display(error)));
        }
        if !receipt.is_delivered() {
            msg.push_str(". Delivery is not confirmed; this does not prove the DM failed.");
            return msg;
        }
        if let Some(state) = self.sends.get_mut(logical_id) {
            match self.gate.confirm_delivered(logical_id, state, &to) {
                Ok(true) => msg.push_str(". Outcome updated from unknown to committed."),
                Ok(false) => {}
                Err(e) => msg.push_str(&format!(" (warning: audit settle error: {})", escaped(&e))),
            }
        }
        msg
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
            Err(e) => {
                return vec![reply_truncated(&format!(
                    "Invalid recipient: {}",
                    escaped(&e)
                ))]
            }
        };
        let comp = match Compartment::parse("dm") {
            Ok(c) => c,
            Err(e) => {
                return vec![reply_truncated(&format!(
                    "Internal compartment error: {}",
                    escaped(&e)
                ))]
            }
        };

        let origin = origin_of(via);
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
                let digest = Sha256Hex::from_bytes(pending.shown_sha256());
                self.open_asks.insert(ask_id_str, pending.id().clone());
                vec![Output::Ask {
                    ask_id,
                    shown,
                    shown_sha256: digest,
                }]
            }
            Err(e) => vec![reply_truncated(&format!("Denied: {}", escaped(&e)))],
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
                let capsule =
                    match self
                        .gate
                        .approve(&pending_id, origin_of(via), *digest.as_bytes())
                    {
                        Ok(c) => c,
                        Err(e) => {
                            return vec![
                                Output::Retract { ask_id },
                                reply_truncated(&format!("Approval rejected: {}", escaped(&e))),
                            ];
                        }
                    };
                let auth = match self.gate.authorise(capsule) {
                    Ok(a) => a,
                    Err(e) => {
                        return vec![
                            Output::Retract { ask_id },
                            reply_truncated(&format!("Authorization denied: {}", escaped(&e))),
                        ];
                    }
                };

                let logical_id = auth.logical_id().to_owned();
                let mut state = auth.intent_state();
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
                            "DM outcome unknown (logical_id={logical_id}, http={http_status}); check with /receipt {logical_id} before retrying."
                        ),
                    ),
                    Ok(SendOutcome::Failed {
                        logical_id,
                        http_status,
                        reason,
                    }) => (
                        Outcome::Failed,
                        format!(
                            "Send failed (logical_id={logical_id}, http={http_status}): {}",
                            escape_for_display(&reason)
                        ),
                    ),
                    Err(e) if e.is_definitively_not_sent() => {
                        (Outcome::Failed, format!("Send failed: {}", escaped(&e)))
                    }
                    // The request may have reached x0xd, so the DM may exist.
                    Err(e) => (
                        Outcome::Unknown,
                        format!(
                            "DM outcome unknown (logical_id={id}): {}; check with /receipt {id} before retrying.",
                            escaped(&e),
                            id = auth.logical_id()
                        ),
                    ),
                };

                let settled = self.gate.settle(auth, outcome);
                if settled.is_ok() {
                    state.settle(outcome);
                }
                self.sends.insert(logical_id, state);
                if let Err(e) = settled {
                    return vec![reply_truncated(&format!(
                        "{reply_msg} (warning: audit settle error: {})",
                        escaped(&e)
                    ))];
                }
                vec![reply_truncated(&reply_msg)]
            }
        }
    }

    /// Run headless `--jsonl` protocol loop over `reader` and `writer`.
    ///
    /// Emits strictly valid `fae-io-v1` JSONL lines to `writer`: first `Ready`, then any
    /// startup notices as replies, then responses to input. EOF acts as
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
        write_outputs(writer, &self.startup_notices())?;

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
                    write_outputs(
                        writer,
                        &[reply_truncated(&format!("Frame error: {}", escaped(&e)))],
                    )?;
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
                    write_outputs(
                        writer,
                        &[reply_truncated(&format!("Invalid input: {}", escaped(&e)))],
                    )?;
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

fn notes_compartment() -> Result<Compartment, MembraneError> {
    Compartment::parse(NOTES_COMPARTMENT)
}

/// Arguments of `command` if `line` invokes it, trimmed and possibly empty.
fn command_args<'a>(line: &'a str, command: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(command)?;
    (rest.is_empty() || rest.starts_with(char::is_whitespace)).then(|| rest.trim())
}

/// Render one search hit. Tainted text is redacted as well as escaped, and marked.
fn recall_line(record: &Record) -> String {
    match &record.text {
        LoadedText::Stored(text) => {
            let shown = text.to_escaped_display();
            match shown.char_indices().nth(RECALL_PREVIEW_CHARS) {
                Some((cut, _)) => format!("[{}] {}...", record.id, &shown[..cut]),
                None => format!("[{}] {shown}", record.id),
            }
        }
        LoadedText::Untrusted(text) => format!(
            "[{}] [untrusted] {}",
            record.id,
            text.redacted_preview(RECALL_PREVIEW_CHARS)
        ),
    }
}

/// Render an error for the owner's terminal with control and invisible
/// characters escaped, since it may carry daemon- or OS-supplied text.
fn escaped(err: &impl std::fmt::Display) -> String {
    escape_for_display(&err.to_string())
}

fn origin_of(via: Via) -> Origin {
    match via {
        Via::Typed => Origin::OwnerTyped,
        Via::Speech => Origin::OwnerSpeech,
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

    use fae_gate::{AuditLog, Gate, InMemoryAuditHandle, ManualClock};
    use fae_membrane::{AgentId, UntrustedText};
    use fae_vault::VaultKey;
    use fae_x0x::{MockTransport, X0xClient, X0xError};

    use super::*;

    fn new_mock_session() -> (Session<MockTransport>, MockTransport) {
        let (session, transport, _) = new_audited_session();
        (session, transport)
    }

    fn new_audited_session() -> (Session<MockTransport>, MockTransport, InMemoryAuditHandle) {
        let (audit, handle) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(100_000, 0))).expect("gate");
        let transport = MockTransport::new();
        let client = X0xClient::new(transport.clone());
        let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
        (Session::new(gate, client, cap), transport, handle)
    }

    fn say(session: &mut Session<MockTransport>, text: &str) -> Vec<Output> {
        session.handle_input(Input::Say {
            via: Via::Typed,
            text: BoundedText::new(text).expect("fits"),
        })
    }

    fn reply_text(outs: &[Output]) -> String {
        outs.iter()
            .filter_map(|o| match o {
                Output::Reply { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Propose and approve one DM; return the reply and its reconciled audit outcome.
    fn send_and_settle(configure: impl FnOnce(&MockTransport)) -> (String, Outcome) {
        let (mut session, transport, audit) = new_audited_session();
        configure(&transport);
        let peer_hex = AgentId::from_bytes([0x42; 32]).to_hex();
        let outs = say(&mut session, &format!("/send {peer_hex} hello"));
        let (ask_id, digest) = outs
            .iter()
            .find_map(|o| match o {
                Output::Ask {
                    ask_id,
                    shown,
                    shown_sha256,
                } => {
                    // Clients recompute this digest with the fae-io-v1 helper.
                    assert_eq!(*shown_sha256, fae_io_v1::shown_sha256(shown.as_str()));
                    Some((ask_id.clone(), *shown_sha256))
                }
                _ => None,
            })
            .expect("expected Ask");
        let outs = session.handle_input(Input::Decide {
            ask_id,
            via: Via::Typed,
            choice: Choice::Approve,
            shown_sha256: digest,
        });
        let outcomes = AuditLog::reconcile_outcomes(&audit.lines().join("\n")).expect("reconcile");
        assert_eq!(outcomes.len(), 1);
        let outcome = *outcomes.values().next().expect("one outcome");
        (reply_text(&outs), outcome)
    }

    #[test]
    fn send_results_settle_as_committed_failed_or_unknown() {
        let (reply, outcome) = send_and_settle(|_| {});
        assert_eq!(outcome, Outcome::Committed);
        assert!(reply.contains("Sent DM"), "{reply}");

        // Provably not sent: pre-send I/O and definitive 4xx.
        let (reply, outcome) =
            send_and_settle(|t| t.set_send_error(|| X0xError::PreSendIo("refused".to_owned())));
        assert_eq!(outcome, Outcome::Failed);
        assert!(reply.contains("Send failed"), "{reply}");
        for status in [400, 403, 409] {
            let (_, outcome) = send_and_settle(|t| t.set_send_status(status));
            assert_eq!(outcome, Outcome::Failed, "http {status}");
        }

        // Ambiguous: the request may have been acted on.
        for status in [202, 408, 500, 504] {
            let (reply, outcome) = send_and_settle(|t| t.set_send_status(status));
            assert_eq!(outcome, Outcome::Unknown, "http {status}");
            assert!(reply.contains("before retrying"), "{reply}");
        }
        let ambiguous: [fn() -> X0xError; 3] = [
            || X0xError::Io("timed out".to_owned()),
            || X0xError::MalformedHttp("bad status line"),
            || X0xError::ResponseTooLarge { max: 1 },
        ];
        for err in ambiguous {
            let (reply, outcome) = send_and_settle(|t| t.set_send_error(err));
            assert_eq!(outcome, Outcome::Unknown);
            assert!(reply.contains("outcome unknown"), "{reply}");
        }
        let (_, outcome) = send_and_settle(|t| t.set_send_response(200, b"not json".to_vec()));
        assert_eq!(outcome, Outcome::Unknown);
    }

    #[test]
    fn error_text_is_escaped_for_the_terminal() {
        let (reply, _) = send_and_settle(|t| {
            t.set_send_error(|| X0xError::Io("\u{1b}[2J\u{202e}evil".to_owned()));
        });
        assert!(!reply.contains(['\u{1b}', '\u{202e}']), "{reply:?}");
        assert!(reply.contains("\\u{1b}[2J"), "{reply}");
    }

    #[test]
    fn status_and_inbox_read_the_x0xd_contract() {
        let (mut session, transport) = new_mock_session();
        let status = reply_text(&say(&mut session, "/status"));
        assert!(
            status.contains("health=healthy status=connected"),
            "{status}"
        );
        assert!(status.contains("peers=1 send_ready_peers=1"), "{status}");

        assert_eq!(reply_text(&say(&mut session, "/inbox")), "Inbox is empty.");
        let peer_hex = AgentId::from_bytes([0x21; 32]).to_hex();
        // "aGkgdGhlcmU=" is "hi there"; frames after `live` are not drained.
        let frame = |event: &str| {
            format!(
                "event: {event}\ndata: {{\"sender\":\"{peer_hex}\",\"verified\":true,\"payload\":\"aGkgdGhlcmU=\"}}\n\n"
            )
        };
        transport.set_sse_payload(format!(
            "{}event: live\ndata: {{}}\n\n{}",
            frame("history_direct_message"),
            frame("direct_message")
        ));
        assert_eq!(
            reply_text(&say(&mut session, "/inbox")),
            format!("[untrusted peer {peer_hex}]: hi there")
        );
        let last = transport.recorded_calls().pop().expect("call");
        assert_eq!(last.path, format!("/direct/events?backfill={INBOX_LIMIT}"));
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("fae-cli-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn remember_and_recall_quarantine_secrets_and_tainted_text() {
        let dir = TempDir::new("recall");
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let (session, _, audit) = new_audited_session();
        let mut session = session.with_vault(Some(vault.clone()));

        let reply = reply_text(&say(&mut session, "/remember Ann likes \u{202e}oolong tea"));
        assert!(reply.starts_with("Remembered (id "), "{reply}");
        let secret = format!("tea shop key {}{}", "sk-", "abcdefghijklmnop");
        let reply = reply_text(&say(&mut session, &format!("/remember {secret}")));
        assert!(reply.contains("will not appear in /recall"), "{reply}");
        assert!(!reply.contains("sk-"));

        // Content that arrived from a peer, stored by some other path.
        let id = RecordId::random().expect("id");
        vault
            .insert_record(NewRecord {
                id,
                kind: RecordKind::Memory,
                label: Label {
                    tier: DataTier::T2Private,
                    compartment: notes_compartment().expect("valid"),
                },
                text: UntrustedText::from_external("tea \u{1b}[2J password=hunter2").into(),
                now_ms: 1,
            })
            .expect("insert");

        let reply = reply_text(&say(&mut session, "/recall TEA"));
        assert_eq!(reply.lines().count(), 2, "{reply}");
        assert!(reply.contains("Ann likes \\u{202e}oolong tea"), "{reply}");
        assert!(reply.contains(&format!("[{id}] [untrusted] ")), "{reply}");
        for hidden in ["hunter2", "sk-", "\u{1b}", "\u{202e}"] {
            assert!(!reply.contains(hidden), "{reply:?}");
        }
        assert_eq!(
            reply_text(&say(&mut session, "/recall coffee")),
            "Nothing found."
        );

        // Both writes are audited, without any content.
        let lines = audit.lines();
        assert_eq!(lines.len(), 4);
        assert!(lines.iter().all(|l| l.contains("local_write_")));
        assert!(!lines.iter().any(|l| l.contains("tea")));
    }

    #[test]
    fn new_commands_explain_missing_vault_and_arguments() {
        let (mut session, transport) = new_mock_session();
        for command in ["/remember x", "/recall x"] {
            assert_eq!(reply_text(&say(&mut session, command)), NO_VAULT);
        }
        for command in ["/remember", "/recall ", "/receipt", "/receipt a b c"] {
            let reply = reply_text(&say(&mut session, command));
            assert!(reply.starts_with("Usage: "), "{command}: {reply}");
        }
        for command in ["/receipt fae-unknown", "/receipt fae-1 nothex"] {
            let reply = reply_text(&say(&mut session, command));
            assert!(reply.contains("recipient"), "{command}: {reply}");
        }
        assert!(reply_text(&say(&mut session, "/recalling")).contains("supported commands"));
        assert!(transport.recorded_calls().is_empty());
    }

    #[test]
    fn receipt_refines_only_unknown_sends_and_only_on_matching_delivery() {
        let peer = AgentId::from_bytes([0x42; 32]).to_hex();
        let digest = "aa".repeat(32);
        let log = format!(
            "{}\n{}",
            format_args!(
                r#"{{"event":"intent","logical_id":"fae-1","capsule_digest_hex":"{digest}","pre_image":{{"kind":"external_no_prior_state"}},"wall_ms":1,"recipient":"{peer}"}}"#
            ),
            format_args!(
                r#"{{"event":"intent","logical_id":"fae-2","capsule_digest_hex":"{digest}","pre_image":{{"kind":"external_no_prior_state"}},"wall_ms":1}}"#
            ),
        );
        let dir = TempDir::new("receipt");
        let path = dir.0.join("log.audit.jsonl");
        std::fs::write(&path, format!("{log}\n")).expect("seed");
        let (audit, reconciliation) = AuditLog::open_file_and_reconcile(&path).expect("open");
        let gate = Gate::open(audit, Box::new(ManualClock::new(100_000, 0))).expect("gate");
        let transport = MockTransport::new();
        let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
        let mut session = Session::new(gate, X0xClient::new(transport.clone()), cap)
            .with_reconciliation(reconciliation);
        let outcomes = || {
            AuditLog::reconcile_outcomes(&std::fs::read_to_string(&path).expect("read"))
                .expect("reconcile")
        };

        let notice = reply_text(&session.startup_notices());
        assert!(notice.contains("2 earlier DM(s)"), "{notice}");
        assert!(notice.contains(&format!("fae-1 to {peer}")), "{notice}");
        assert!(notice.contains("fae-2 to unrecorded recipient"), "{notice}");

        // A receipt for someone else's copy of the id must not settle ours.
        let other = AgentId::from_bytes([0x43; 32]).to_hex();
        let reply = reply_text(&say(&mut session, &format!("/receipt fae-1 {other}")));
        assert!(!reply.contains("updated"), "{reply}");
        assert_eq!(outcomes()["fae-1"], Outcome::Unknown);

        let reply = reply_text(&say(&mut session, "/receipt fae-1"));
        assert!(reply.contains("status=delivered"), "{reply}");
        assert!(reply.contains("from unknown to committed"), "{reply}");
        assert_eq!(outcomes()["fae-1"], Outcome::Committed);
        let reply = reply_text(&say(&mut session, "/receipt fae-1"));
        assert!(!reply.contains("updated"), "{reply}");

        assert_eq!(outcomes()["fae-2"], Outcome::Unknown);
        assert_eq!(transport.recorded_calls().len(), 3);
    }

    #[test]
    fn vault_flags_go_together() {
        let base = ["--transport", "mock"];
        let parse = |extra: &[&str]| parse_args(base.iter().chain(extra), true);
        assert_eq!(parse(&[]).expect("optional").vault, None);
        let vault = ["--vault", "v", "--vault-key-file", "k"];
        let cfg = parse(&vault).expect("pair").vault.expect("configured");
        assert_eq!((cfg.path, cfg.key_file), ("v".into(), "k".into()));
        assert!(!cfg.init);
        let init = [&vault[..], &["--init-vault"]].concat();
        assert!(parse(&init).expect("init").vault.expect("configured").init);
        for bad in [&vault[..2], &vault[2..], &["--init-vault"], &["--vault"]] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn jsonl_mode_requires_explicit_transport() {
        assert!(parse_args(["--jsonl"], true).is_err());
        let cfg = parse_args(["--jsonl", "--transport", "mock"], false).expect("valid");
        assert!(cfg.jsonl);
        assert_eq!(cfg.transport, TransportKind::Mock);
    }

    #[test]
    fn piped_stdin_requires_explicit_transport() {
        let err = parse_args(["--audit", "a.jsonl"], false).unwrap_err();
        assert!(err.contains("--transport"), "{err}");
        assert!(parse_args(["--transport", "x0x", "--audit", "a.jsonl"], false).is_ok());
        let cfg = parse_args(["--audit", "a.jsonl"], true).expect("terminal default");
        assert_eq!(cfg.transport, TransportKind::X0x);
    }

    #[test]
    fn live_transport_requires_durable_audit_path() {
        for args in [
            &[][..],
            &["--transport", "x0x"],
            &["--jsonl", "--transport", "x0x"],
        ] {
            let err = parse_args(args, true).unwrap_err();
            assert!(err.contains("--audit"), "{err}");
        }
        assert!(parse_args(["--transport", "mock"], true).is_ok());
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
