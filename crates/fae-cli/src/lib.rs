//! Minimal text-only CLI and JSONL session driver wiring
//! `fae-io-v1 -> fae-gate -> fae-membrane -> fae-x0x`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod home;
mod peers_file;
pub mod runtime;

pub use peers_file::Peers;

use home::Discovery;

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

use fae_butler::{
    ActionProposal, BriefBundle, BriefItem, BriefKind, Butler, ButlerPlan, ButlerUrl,
    ClarifyReason, EscalationReason, TurnVerdict,
};
use fae_gate::{
    quoted_name, AcceptedEnvelope, Action, Delivery, Effect, EnvelopeKind, Gate, GateError,
    IntentState, LocalWriteOp, Origin, Outcome, PendingDelete, PendingId, Reconciliation,
    TailRepair, Taint,
};
use fae_io_v1::{
    encode_output_line, parse_input_line, read_bounded_line, shown_sha256, AskId, BoundedText,
    Choice, Input, Output, Sha256Hex, State, Via, MAX_LINE_BYTES, PROTOCOL_VERSION,
};
use fae_membrane::{
    escape_for_display, should_block_remote_egress, AgentId, Compartment, DataTier, Label,
    MembraneError, OwnerInputCap, OwnerText, Recipient, RecipientSet, UntrustedText,
};
use fae_vault::{
    LoadedText, LoopStatus, NewRecord, NewText, Record, RecordId, RecordKind, Vault, VaultError,
    MAX_READ_DMS,
};
use fae_x0x::{
    Drain, DrainEnd, InboundBody, InboundDm, LoopbackAddr, SendOutcome, X0xClient, X0xError,
    X0xTransport, MAX_SSE_BACKFILL,
};

/// Most received DMs that `/inbox` and `/brief` look at, newest first.
const INBOX_LIMIT: usize = 100;

/// Most stored DMs to ask `x0xd` for. More than [`INBOX_LIMIT`], because those that were sent
/// are among them.
const INBOX_BACKFILL: usize = MAX_SSE_BACKFILL;

/// Wall-clock budget for one `/inbox` drain.
const INBOX_DEADLINE: Duration = Duration::from_secs(5);

/// About how many bytes of messages one `/inbox` shows in full. The first one is always shown,
/// however long it is.
const INBOX_BUDGET: usize = 64 * 1024;

/// Most messages read before that `/inbox` shows again, cut to [`READ_PREVIEW_CHARS`].
const READ_PREVIEWS: usize = 5;
const READ_PREVIEW_CHARS: usize = 256;

/// Compartment used by `/remember` and `/recall`.
pub const NOTES_COMPARTMENT: &str = "notes";

/// Most records shown by one `/recall`.
const RECALL_LIMIT: usize = 10;

/// Most characters shown per recalled record, so one long note cannot crowd out the
/// rest of a 4096-byte reply.
const RECALL_PREVIEW_CHARS: usize = 300;

/// Most bytes shown by [`preview`].
const PREVIEW_BYTES: usize = 2000;

/// Begins the ids of confirmations for saving a note or an open loop. Those of the gate begin
/// with `ask-`.
const NOTE_ASK_PREFIX: &str = "note-";

/// Begins the ids of confirmations for closing an open loop.
const CLOSE_ASK_PREFIX: &str = "close-";

/// Begins the ids of confirmations for deleting, which unlike the two above is final.
const FORGET_ASK_PREFIX: &str = "forget-";

/// Shown instead of the text of a stored secret.
const SECRET_TEXT: &str = "(secret; not shown)";

/// Most unresolved sends listed individually at startup.
const STARTUP_UNKNOWN_LIMIT: usize = 10;

/// Most lines shown in one brief, not counting alerts further down.
const BRIEF_LIMIT: usize = 5;

/// Most recent unread text DMs considered for one brief.
const BRIEF_DM_LIMIT: usize = 20;

/// Command summary shown to the owner.
pub const COMMANDS: &str = "/status, /peers, /inbox [<name|64-hex-agent-id>], /brief, /send <name|64-hex-agent-id> <text>, /receipt <logical_id> [<name|64-hex-agent-id>], /remember <text>, /recall <query>, /loop <text>, /loops, /done <id>, /cancel <id>, /forget <id>";

const RECEIPT_USAGE: &str = "Usage: /receipt <logical_id> [<name|64-hex-agent-id>]";

const SEND_USAGE: &str =
    "Usage: /send <name|64-hex-agent-id> <text>, with a space between them. Nothing was sent.";

const UNKNOWN_RECIPIENT: &str = "Unknown recipient: start with a name from your peers file or a 64-hex agent id. Nothing was sent.";

const AMBIGUOUS_RECIPIENT: &str = "Ambiguous recipient: with single spaces that would be another name from your peers file. Nothing was sent.";

const UNKNOWN_PEER: &str =
    "Unknown peer: use a whole name from your peers file or a 64-hex agent id.";

const NO_VAULT: &str =
    "No vault configured, so notes can be neither saved nor found. Started without options, Fae uses a vault of its own.";

const NO_PEERS: &str = r#"No peers are set up. To name the agents you know, write a file such as {"schema_version": 1, "peers": [{"agent_id": "<64 hex>", "name": "Ann", "envelope_key": "<64 hex>"}]}, where "name" and "envelope_key" are optional. Save it as peers.json in Fae's folder, which is ~/Library/Application Support/saorsa-fae on macOS and ${XDG_DATA_HOME:-~/.local/share}/saorsa-fae on Linux, or give it with --pinned-keys. Only you may have access to it (chmod 600). Then restart Fae."#;

const PASTED_WRITE: &str = "Pasted or piped text, including the line right after a paste, cannot send or save anything. Type the request again, or use a slash command. Nothing was done.";

const PASTED_COMMAND: &str =
    "Pasted commands are not run. Type the command; you can paste its arguments. Nothing was done.";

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
    /// Ask before storing a note in `--jsonl` mode, see [`Session::set_confirm_notes`].
    pub confirm_notes: bool,
    /// Use Fae's own folder and find `x0xd`. [`home::prepare`] then fills in the paths.
    pub live: bool,
    pub transport: TransportKind,
    pub api: LoopbackAddr,
    pub token_file: Option<PathBuf>,
    pub audit_path: Option<PathBuf>,
    pub vault: Option<VaultConfig>,
    /// Known peers: names, and the keys that sign their envelopes.
    pub pinned_keys: Option<PathBuf>,
    /// Local model server for natural-language input. Off unless given.
    pub butler_url: Option<ButlerUrl>,
}

impl CliConfig {
    /// The model server must never be given what is meant for `x0xd`, or the reverse.
    fn check_servers_differ(&self) -> Result<(), String> {
        if self
            .butler_url
            .is_some_and(|url| url.socket_addr() == self.api.socket_addr())
        {
            return Err("the butler URL and the x0xd API must be different servers".to_owned());
        }
        Ok(())
    }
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
/// `--live` or `--transport mock|x0x` MUST be explicit in `--jsonl` mode and whenever
/// `stdin_is_terminal` is false, so headless or piped stdin cannot silently
/// mutate a live `x0xd` daemon by accident.
///
/// `--live` stands for the `x0x` transport with every path at its default, so it cannot be
/// combined with an option that names one. At a terminal it is the default if there is none.
///
/// The live `x0x` transport also requires `--audit <PATH>`: irreversible sends
/// must leave a durable Intent/Settlement trail. Only `mock` may audit in memory.
///
/// `--confirm-notes` needs `--jsonl`: a terminal always asks, and piped plain text has no
/// way to answer.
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
    let mut confirm_notes = false;
    let mut live = false;
    // The first option given that `--live` decides by itself.
    let mut manual: Option<String> = None;
    let mut transport: Option<TransportKind> = None;
    let mut api = LoopbackAddr::parse("127.0.0.1:12700")
        .map_err(|e| format!("internal default loopback error: {e}"))?;
    let mut token_file = None;
    let mut audit_path = None;
    let mut vault_path = None;
    let mut vault_key_file = None;
    let mut init_vault = false;
    let mut pinned_keys = None;
    let mut butler_url = None;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if matches!(
            arg.as_ref(),
            "--transport"
                | "--api"
                | "--token-file"
                | "--audit"
                | "--vault"
                | "--vault-key-file"
                | "--init-vault"
                | "--pinned-keys"
        ) {
            manual.get_or_insert_with(|| arg.as_ref().to_owned());
        }
        match arg.as_ref() {
            "--jsonl" => jsonl = true,
            "--live" => live = true,
            "--confirm-notes" => confirm_notes = true,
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
            "--pinned-keys" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --pinned-keys".to_owned())?;
                pinned_keys = Some(PathBuf::from(val.as_ref()));
            }
            "--butler-url" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --butler-url".to_owned())?;
                butler_url = Some(
                    ButlerUrl::parse(val.as_ref())
                        .map_err(|e| format!("invalid --butler-url: {e}"))?,
                );
            }
            "--help" | "-h" => {
                return Err(usage_text().to_owned());
            }
            other => {
                return Err(format!("unknown argument {other:?}\n{}", usage_text()));
            }
        }
    }

    if confirm_notes && !jsonl {
        return Err(
            "--confirm-notes requires --jsonl (at a terminal, Fae always asks before saving)"
                .to_owned(),
        );
    }
    match &manual {
        Some(option) if live => {
            return Err(format!(
                "--live cannot be combined with {option}: it uses Fae's own folder and finds x0xd by itself"
            ));
        }
        None if !jsonl && stdin_is_terminal => live = true,
        _ => {}
    }
    let transport = match (jsonl, transport) {
        _ if live => TransportKind::X0x,
        (true, None) => {
            return Err(
                "--jsonl requires --live or explicit --transport mock|x0x (refusing implicit live transport)"
                    .to_owned(),
            );
        }
        (_, Some(t)) => t,
        (false, None) if !stdin_is_terminal => {
            return Err(
                "piped stdin requires --live or explicit --transport mock|x0x (refusing implicit live transport)"
                    .to_owned(),
            );
        }
        (false, None) => TransportKind::X0x,
    };
    if transport == TransportKind::X0x && !live && audit_path.is_none() {
        return Err(
            "live x0x transport requires --audit <PATH> for a durable audit log (use --live for Fae's own, or --transport mock for in-memory audit)"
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

    let config = CliConfig {
        jsonl,
        confirm_notes,
        live,
        transport,
        api,
        token_file,
        audit_path,
        vault,
        pinned_keys,
        butler_url,
    };
    // With `--live` the address is not known yet, and `home::prepare` checks.
    if !live {
        config.check_servers_differ()?;
    }
    Ok(config)
}

pub fn usage_text() -> &'static str {
    "Usage: fae [--live] [--jsonl [--confirm-notes]] [--butler-url http://127.0.0.1:PORT]\n\
     \x20      fae --transport mock|x0x [--jsonl [--confirm-notes]] [--api 127.0.0.1:12700] [--token-file PATH] [--audit PATH] [--vault PATH --vault-key-file PATH [--init-vault]] [--pinned-keys PATH] [--butler-url http://127.0.0.1:PORT]\n\
     --live connects to the x0xd on this machine and keeps everything in Fae's own folder. It is the default at a terminal.\n\
     --jsonl, or a stdin that is not a terminal, needs --live or --transport.\n\
     --audit is required with --transport x0x.\n\
     --confirm-notes asks before saving a note, as a terminal does; for programs with a person at them.\n\
     --init-vault creates the vault and its key file if they do not exist yet.\n\
     --pinned-keys lists known peers; envelope keys in it need --vault on the live transport.\n\
     --butler-url sends plain-language input to a llama-server you started on this machine."
}

/// Something the owner has been asked to confirm.
enum OpenAsk {
    /// A DM, which the gate holds.
    Send(PendingId),
    Note {
        note: HeldNote,
        shown_sha256: Sha256Hex,
    },
    CloseLoop {
        close: HeldClose,
        shown_sha256: Sha256Hex,
    },
    Forget {
        id: RecordId,
        /// That of the record when it was shown.
        revision: u64,
        pending: PendingDelete,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoteKind {
    Note,
    OpenLoop,
}

/// A note or an open loop that is not stored yet.
struct HeldNote {
    kind: NoteKind,
    id: RecordId,
    origin: Origin,
    taint: Taint,
    /// It looks like a credential.
    secret: bool,
    text: OwnerText,
}

/// How an open loop ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Closing {
    Done,
    Cancelled,
}

impl Closing {
    const fn op(self) -> LocalWriteOp {
        match self {
            Self::Done => LocalWriteOp::ResolveLoop,
            Self::Cancelled => LocalWriteOp::CancelLoop,
        }
    }

    const fn status(self) -> LoopStatus {
        match self {
            Self::Done => LoopStatus::Resolved,
            Self::Cancelled => LoopStatus::Cancelled,
        }
    }
}

/// An open loop that is not closed yet.
struct HeldClose {
    id: RecordId,
    /// That of the loop when it was looked up, or shown.
    revision: u64,
    closing: Closing,
    origin: Origin,
}

/// What is known about which DMs the owner has been shown before.
struct ReadState {
    /// Certainly shown.
    known: HashSet<[u8; 32]>,
    /// Why the vault could not tell. Then any other DM may have been shown too.
    error: Option<VaultError>,
}

impl ReadState {
    fn notice(&self) -> Option<String> {
        self.error.as_ref().map(|e| {
            format!(
                "Could not load which messages were read, so earlier ones count as unread: {}",
                escaped(e)
            )
        })
    }

    /// A DM without an id never counts as shown.
    fn delivery(&self, msg_id: Option<[u8; 32]>) -> Delivery {
        match msg_id {
            Some(id) if self.known.contains(&id) => Delivery::Reread,
            Some(_) if self.error.is_some() => Delivery::Unknown,
            _ => Delivery::New,
        }
    }

    /// How many of the DMs that `drain` left out are not certain to have been read.
    ///
    /// If the vault could not tell, that is all of them, even those that this session knows.
    /// Deliberately stricter than [`Self::delivery`]: these DMs are not shown, so this number
    /// is all that the owner learns about them.
    fn unread_evicted(&self, drain: &Drain) -> usize {
        let ids = &drain.evicted_ids;
        let unread = if self.error.is_some() {
            ids.len()
        } else {
            ids.iter().filter(|id| !self.known.contains(*id)).count()
        };
        drain.evicted_unidentified + unread
    }
}

/// Text-only session coordinating `fae-io-v1`, `fae-gate`, `fae-membrane`, `fae-vault`,
/// and `fae-x0x`.
pub struct Session<T: X0xTransport> {
    gate: Gate,
    client: X0xClient<T>,
    input_cap: OwnerInputCap,
    open_asks: BTreeMap<String, OpenAsk>,
    /// See [`Session::set_confirm_notes`].
    confirm_notes: bool,
    vault: Option<Vault>,
    peers: Peers,
    butler: Option<Butler>,
    /// Authorised sends by `logical_id`, from the audit log and from this session.
    sends: BTreeMap<String, IntentState>,
    tail: TailRepair,
    /// How `x0xd` was found, if that was left to Fae.
    discovery: Option<Discovery>,
    /// Ids of the DMs shown by `/inbox` in this session, see [`remember_dms`]. The vault, if
    /// there is one, also knows those of earlier sessions.
    read: Vec<[u8; 32]>,
    /// DMs in outputs that the caller has not confirmed as written out yet, or that could
    /// not be recorded as read.
    shown: Option<Vec<[u8; 32]>>,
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
            confirm_notes: false,
            vault: None,
            peers: Peers::default(),
            butler: None,
            sends: BTreeMap::new(),
            tail: TailRepair::None,
            discovery: None,
            read: Vec::new(),
            shown: None,
            stopped: false,
        }
    }

    /// Enable notes and open loops.
    pub fn with_vault(mut self, vault: Option<Vault>) -> Self {
        self.vault = vault;
        self
    }

    /// Whether the owner has to confirm each note or open loop before it is stored, and before
    /// a loop is closed. Off by default. Deleting one always has to be confirmed.
    ///
    /// These are reversible drafts that need no capsule from the gate, so this proves only
    /// that the owner is there. It is for a terminal or a desktop client, where a pasted
    /// `/remember` can look typed. If on, a note is dropped if anything else is said before
    /// it is approved.
    pub fn set_confirm_notes(&mut self, confirm: bool) {
        self.confirm_notes = confirm;
    }

    /// Accept signed envelopes from these peers, and let sends name them.
    pub fn with_peers(mut self, peers: Peers) -> Self {
        self.peers = peers;
        self
    }

    /// Enable natural-language input. The butler never interprets slash commands; the only
    /// one that uses it is `/brief`, to have the model order the lines.
    pub fn with_butler(mut self, butler: Option<Butler>) -> Self {
        self.butler = butler;
        self
    }

    /// Carry over the sends of earlier runs, as reconciled from the audit log.
    pub fn with_reconciliation(mut self, reconciliation: Reconciliation) -> Self {
        self.sends = reconciliation.intents;
        self.tail = reconciliation.tail;
        self
    }

    /// Say how `x0xd` was found when it cannot be reached.
    pub fn with_discovery(mut self, discovery: Option<Discovery>) -> Self {
        self.discovery = discovery;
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
    ///
    /// Call [`Self::confirm_shown`] once they are written out.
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
            Input::Pasted { text } => {
                // Framed like `Say`, so that a client can tell when the turn has ended.
                let mut out = vec![Output::Status {
                    state: State::Thinking,
                }];
                out.extend(self.handle_pasted(text));
                out.push(Output::Status {
                    state: State::Ready,
                });
                out
            }
            Input::Decide {
                ask_id,
                via,
                choice,
                shown_sha256,
            } => self.handle_decide(ask_id, via, choice, shown_sha256),
            Input::Stop {} => self.retract_all_and_stop(),
        }
    }

    /// Handle text that the owner may not have written, such as a paste. It is
    /// never run as a command, and natural language in it can neither send nor save.
    pub fn handle_pasted(&mut self, text: BoundedText<4096>) -> Vec<Output> {
        if self.stopped {
            return vec![Output::Status {
                state: State::Stopped,
            }];
        }
        let mut out = self.drop_held_changes();
        if text.as_str().trim_start().starts_with('/') {
            out.push(reply_truncated(PASTED_COMMAND));
            return out;
        }
        let text = self.input_cap.admit(text.into_inner());
        let Some(butler) = &self.butler else {
            out.push(self.supported_commands());
            return out;
        };
        match butler.turn_pasted(&text, &self.peers.book) {
            TurnVerdict::Plan(ButlerPlan::Write(_)) => out.push(reply_truncated(PASTED_WRITE)),
            verdict => out.extend(self.handle_butler_verdict(Via::Typed, verdict)),
        }
        out
    }

    /// Forget the changes to notes and open loops that wait for a confirmation, and retract it.
    fn drop_held_changes(&mut self) -> Vec<Output> {
        let mut out = Vec::new();
        self.open_asks.retain(|ask_id, ask| {
            let keep = matches!(ask, OpenAsk::Send(_));
            if !keep {
                out.extend(retract(ask_id));
            }
            keep
        });
        out
    }

    /// Retract all open asks and transition cleanly to `State::Stopped`.
    pub fn retract_all_and_stop(&mut self) -> Vec<Output> {
        let mut out = Vec::new();
        for (ask_id, ask) in std::mem::take(&mut self.open_asks) {
            if let OpenAsk::Send(pending_id) = ask {
                let _ = self.gate.decline(&pending_id);
            }
            out.extend(retract(&ask_id));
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
        out.extend(self.drop_held_changes());
        let owner_text = self.input_cap.admit(text.into_inner());
        let trimmed = owner_text.as_str().trim();

        if trimmed == "/status" {
            let msg = match (self.client.health(), self.client.status()) {
                (Ok(h), Ok(s)) => format!(
                    "x0xd health={} status={} version={} agent_id={} peers={} send_ready_peers={} warnings={}",
                    escape_for_display(&h.status),
                    escape_for_display(&s.status),
                    escape_for_display(&s.version),
                    s.agent_id,
                    s.peers,
                    s.send_ready_peers,
                    s.warnings.len()
                ),
                (Err(e), _) | (_, Err(e)) => format!("Status error: {}", self.x0xd_error(&e)),
            };
            out.push(reply_truncated(&msg));
        } else if trimmed == "/peers" {
            out.extend(self.list_peers(&origin_of(via)));
        } else if let Some(rest) = command_args(trimmed, "/inbox") {
            out.extend(self.handle_inbox_command(rest));
        } else if trimmed == "/brief" {
            out.extend(self.brief(&origin_of(via)));
        } else if let Some(rest) = command_args(trimmed, "/send") {
            out.extend(self.handle_send_command(via, rest));
        } else if let Some(rest) = command_args(trimmed, "/receipt") {
            out.push(reply_truncated(&self.handle_receipt_command(via, rest)));
        } else if let Some(rest) = command_args(trimmed, "/remember") {
            out.push(self.handle_note_command(NoteKind::Note, via, rest));
        } else if let Some(rest) = command_args(trimmed, "/recall") {
            out.push(reply_truncated(&self.handle_recall_command(via, rest)));
        } else if let Some(rest) = command_args(trimmed, "/loop") {
            out.push(self.handle_note_command(NoteKind::OpenLoop, via, rest));
        } else if trimmed == "/loops" {
            out.extend(self.open_loops(&origin_of(via)));
        } else if let Some(rest) = command_args(trimmed, "/done") {
            out.push(self.handle_close_command(Closing::Done, via, rest));
        } else if let Some(rest) = command_args(trimmed, "/cancel") {
            out.push(self.handle_close_command(Closing::Cancelled, via, rest));
        } else if let Some(rest) = command_args(trimmed, "/forget") {
            out.push(self.handle_forget_command(via, rest));
        } else if let (Some(butler), false) = (&self.butler, trimmed.starts_with('/')) {
            let verdict = butler.turn(&owner_text, &self.peers.book);
            out.extend(self.handle_butler_verdict(via, verdict));
        } else {
            out.push(self.supported_commands());
        }

        out.push(Output::Status {
            state: State::Ready,
        });
        out
    }

    fn supported_commands(&self) -> Output {
        let hint = if self.butler.is_some() {
            ""
        } else {
            " Plain language needs a llama-server that you run, set as butler_url in Fae's config.json (see README.md)."
        };
        reply_truncated(&format!(
            "Fae (text-only): supported commands are {COMMANDS}.{hint}"
        ))
    }

    /// What went wrong with `x0xd`, and what to do about it if Fae had to find it.
    fn x0xd_error(&self, e: &X0xError) -> String {
        let why = escaped(e);
        let Some(Discovery { api, missing_token }) = &self.discovery else {
            return why;
        };
        if !e.is_unreachable_or_unauthorised() {
            return why;
        }
        let advice = match missing_token {
            Some(path) => format!(
                "Its API token was not at {} when Fae started. Start x0xd, then restart Fae.",
                escaped(&path.display())
            ),
            None if matches!(e, X0xError::HttpStatus { .. }) => {
                "It does not accept the API token that Fae read when it started. Restart Fae."
                    .to_owned()
            }
            None => "Start x0xd if it is not running. If it is, restart Fae, which looks for it only when it starts.".to_owned(),
        };
        format!("cannot use x0xd at {}: {why}. {advice}", api.socket_addr())
    }

    /// Everyone in the peers file, those with a name first.
    fn list_peers(&self, origin: &Origin) -> Vec<Output> {
        if let Err(denied) = self.authorise_read(origin) {
            return vec![reply_truncated(&denied)];
        }
        let line = |name: String, id: &AgentId| {
            let key = match self.peers.keys.get(id) {
                Some(_) => "envelope key pinned",
                None => "no envelope key",
            };
            format!("{name}, agent {id} ({key})")
        };
        let named = self.peers.book.entries();
        let unnamed = self.peers.unnamed.iter();
        let lines: Vec<String> = named
            .map(|(name, id)| line(quoted_name(name), id))
            .chain(unnamed.map(|id| line("(no name)".to_owned(), id)))
            .collect();
        if lines.is_empty() {
            return vec![reply_truncated(NO_PEERS)];
        }
        reply_lines(&lines)
    }

    /// Check that `origin` may read local data, or return the reply that refuses.
    fn authorise_read(&self, origin: &Origin) -> Result<(), String> {
        self.gate
            .authorise_local(origin, Effect::Read, Taint::Clean)
            .map_err(|e| format!("Denied: {}", escaped(&e)))
    }

    /// Replay stored DMs up to the `live` marker; the plain stream never ends. Oldest first,
    /// and each only once, whether it is among those that were kept or left out.
    fn fetch_inbox(&self) -> Result<Drain, X0xError> {
        let mut drain = self
            .client
            .dm_events_backfill(INBOX_BACKFILL)?
            .collect_bounded(INBOX_LIMIT, INBOX_DEADLINE);
        let mut seen = HashSet::new();
        drain
            .dms
            .retain(|dm| dm.msg_id.is_none_or(|id| seen.insert(id)));
        drain.evicted_ids.retain(|id| seen.insert(*id));
        Ok(drain)
    }

    /// The agent that the owner means by `who`: an agent id, or else a whole name. `None` if
    /// it is empty.
    fn find_peer(&self, who: &str) -> Result<Option<AgentId>, &'static str> {
        if who.is_empty() {
            return Ok(None);
        }
        let id = AgentId::parse(who).ok();
        id.or_else(|| self.peers.book.find(who))
            .map(Some)
            .ok_or(UNKNOWN_PEER)
    }

    /// How `/inbox` names a verified sender. The whole id is there if it is needed to reply.
    fn sender_label(&self, id: &AgentId) -> String {
        let hex = id.to_hex();
        match self.peers.book.name_of(id) {
            Some(name) => format!("{}, agent {}...", quoted_name(name), &hex[..8]),
            None => hex,
        }
    }

    /// Which DMs of `drain`, kept or left out, the owner has been shown before.
    fn read_among(&self, drain: &Drain) -> ReadState {
        let kept = drain.dms.iter().filter_map(|dm| dm.msg_id);
        let ids: Vec<[u8; 32]> = kept.chain(drain.evicted_ids.iter().copied()).collect();
        let mut state = ReadState {
            known: self.read.iter().copied().collect(),
            error: None,
        };
        if let Some(vault) = &self.vault {
            match vault.read_dms(&ids) {
                Ok(stored) => state.known.extend(stored),
                Err(e) => state.error = Some(e),
            }
        }
        state
    }

    /// Record that everything in earlier outputs has reached the owner. Call this only
    /// after writing them out and flushing. Returns warnings to show.
    ///
    /// Until then nothing counts as received or read, so a crash can make `/inbox` repeat
    /// a message but never lose one. What could not be recorded is tried again by the next
    /// call.
    pub fn confirm_shown(&mut self) -> Vec<Output> {
        let Some(dms) = self.shown.take() else {
            return Vec::new();
        };
        remember_dms(&mut self.read, &dms);
        let Err(e) = self.record_shown(&dms) else {
            return Vec::new();
        };
        self.shown = Some(dms);
        vec![reply_truncated(&format!(
            "Warning: could not record what you have read, so messages may count as unread and envelopes may be shown again after a restart: {e}"
        ))]
    }

    /// DMs first. If only that is recorded, an envelope is shown and accepted again after a
    /// restart. The other way round, rereading its DM would look like a replay.
    fn record_shown(&self, dms: &[[u8; 32]]) -> Result<(), String> {
        if let Some(vault) = &self.vault {
            vault.mark_dms_read(dms).map_err(|e| escaped(&e))?;
        }
        let audit = self.gate.audit();
        audit.confirm_envelopes_shown().map_err(|e| escaped(&e))
    }

    fn handle_inbox_command(&mut self, who: &str) -> Vec<Output> {
        let from = match self.find_peer(who) {
            Ok(from) => from,
            Err(unknown) => return vec![reply_truncated(unknown)],
        };
        let drain = match self.fetch_inbox() {
            Ok(drain) => drain,
            Err(e) => {
                return vec![reply_truncated(&format!(
                    "Inbox error: {}",
                    self.x0xd_error(&e)
                ))]
            }
        };
        let state = self.read_among(&drain);
        self.show_inbox(drain, &state, from)
    }

    /// Show the unread DMs in full, and a few that were read before in short. With `from`, show
    /// all DMs of that peer in full instead.
    ///
    /// Newest first, up to [`INBOX_BUDGET`]. What does not fit is only counted. It stays
    /// unread, and its envelopes unopened, for the next time.
    fn show_inbox(
        &mut self,
        drain: Drain,
        state: &ReadState,
        from: Option<AgentId>,
    ) -> Vec<Output> {
        let problems = drain_problems(&drain, state);
        let complete = problems.is_empty();
        let mut lines: Vec<String> = state.notice().into_iter().chain(problems).collect();

        let mut dms = drain.dms;
        dms.retain(|dm| from.is_none_or(|from| dm.sender == from));
        let turns = inbox_turns(&dms, state);
        // Newest first. Places in `dms`, which is oldest first.
        let (mut in_short, mut in_full): (Vec<usize>, Vec<usize>) = (0..dms.len())
            .rev()
            .partition(|&i| from.is_none() && state.delivery(dms[i].msg_id) == Delivery::Reread);
        in_full.sort_by_key(|&i| {
            // Those that cannot be marked as read come last, or they would leave no room for
            // the others time after time.
            let last = from.is_none() && dms[i].msg_id.is_none();
            (last, Reverse(turns[i]), i)
        });
        let (mut fitting, mut used) = (0, 0);
        for &i in &in_full {
            used += self.shown_len(&dms[i]);
            if fitting > 0 && used > INBOX_BUDGET {
                break;
            }
            fitting += 1;
        }
        let left = in_full.len() - fitting;
        in_full.truncate(fitting);
        in_short.truncate(READ_PREVIEWS);
        let without_id = in_full.iter().any(|&i| dms[i].msg_id.is_none());

        // Opened and recorded oldest first: of two DMs with the same envelope, the older one
        // is genuine, and the list of read DMs drops its first entries when it is full.
        let mut full_lines = Vec::new();
        let mut short_lines = Vec::new();
        let mut shown = Vec::new();
        for (i, dm) in dms.into_iter().enumerate() {
            let msg_id = dm.msg_id;
            if in_full.contains(&i) {
                let (text, read) = self.show_dm(dm, state, usize::MAX);
                full_lines.push(text);
                shown.extend(msg_id.filter(|_| read));
            } else if in_short.contains(&i) {
                short_lines.push(self.show_dm(dm, state, READ_PREVIEW_CHARS).0);
            }
        }
        remember_dms(self.shown.get_or_insert_default(), &shown);

        let who = from.map(|from| self.sender_label(&from));
        if full_lines.is_empty() {
            lines.push(match (&who, complete) {
                (Some(who), true) => format!(
                    "No messages from {who} among the last {INBOX_LIMIT} that were received."
                ),
                (Some(who), false) => {
                    format!("No messages from {who} among those that Fae could look at.")
                }
                (None, true) if short_lines.is_empty() => "Inbox is empty.".to_owned(),
                (None, true) => "No unread messages.".to_owned(),
                (None, false) => {
                    "No unread messages among those that Fae could look at.".to_owned()
                }
            });
        }
        lines.extend(full_lines.into_iter().rev().flatten());
        if left > 0 {
            lines.push(match &who {
                Some(who) => format!(
                    "{left} more message(s) from {who} did not fit. /inbox shows those that are unread. The others cannot be shown again."
                ),
                // They will be the same ones next time.
                None if without_id => format!(
                    "{left} more unread message(s) did not fit, and will not be shown: x0xd gives them no ids, so Fae cannot tell which ones you have read."
                ),
                None => format!(
                    "{left} more unread message(s) did not fit. Run /inbox again to see them."
                ),
            });
        }
        if !short_lines.is_empty() {
            lines.push("Already read, cut short:".to_owned());
            lines.extend(short_lines.into_iter().rev().flatten());
        }
        reply_lines(&lines)
    }

    /// Begins the label of everything shown of `dm`. Who sent it is what `x0xd` verified,
    /// never what an envelope claims.
    fn dm_label(&self, dm: &InboundDm) -> String {
        let when = dm
            .received_at_ms
            .and_then(utc_minute)
            .map(|when| format!(", {when}"))
            .unwrap_or_default();
        format!("[untrusted peer {}{when}", self.sender_label(&dm.sender))
    }

    /// How many bytes it takes to show `dm` in full. For an envelope this is an estimate,
    /// because it is not opened before it is certain to be shown.
    fn shown_len(&self, dm: &InboundDm) -> usize {
        match &dm.body {
            InboundBody::Text(text) => text_lines(&self.dm_label(dm), text, usize::MAX)
                .iter()
                .map(|line| line.len() + 1)
                .sum(),
            InboundBody::Envelope(sealed) => sealed.len(),
        }
    }

    /// Lines that show the first `max_chars` characters of `dm`, and whether it may count as
    /// read once all of it was shown.
    ///
    /// An envelope is opened and shown in full, because the gate opens it only once.
    fn show_dm(&self, dm: InboundDm, state: &ReadState, max_chars: usize) -> (Vec<String>, bool) {
        let label = self.dm_label(&dm);
        let sealed = match dm.body {
            InboundBody::Text(text) => return (text_lines(&label, &text, max_chars), true),
            InboundBody::Envelope(sealed) => sealed,
        };
        let delivery = state.delivery(dm.msg_id);
        let opened = sealed.open(&dm.sender, &self.peers.keys, self.gate.audit(), delivery);
        let stays_unread = match &opened {
            // Fae's own trouble, not a verdict on the envelope. A full replay store is final:
            // no entry is ever evicted.
            Err(
                GateError::AuditIo(_) | GateError::ReplayStoreFailed(_) | GateError::LockPoisoned,
            ) => true,
            // Not judged as a replay until the list loads. A damaged one never will: marking
            // the DM as read replaces it.
            Err(GateError::ReplayedEnvelope) => {
                delivery == Delivery::Unknown
                    && state.error.as_ref().is_some_and(|e| !e.is_corrupt())
            }
            _ => false,
        };
        (envelope_lines(&label, &opened), !stays_unread)
    }

    /// Summarise what may need the owner. Unread DMs are clipped, and envelopes only
    /// counted, so none of them counts as read afterwards.
    fn brief(&self, origin: &Origin) -> Vec<Output> {
        if let Err(denied) = self.authorise_read(origin) {
            return vec![reply_truncated(&denied)];
        }
        let mut items = Vec::new();
        let mut problems = Vec::new();

        let unknown: Vec<String> = self
            .sends
            .iter()
            .filter(|(_, state)| state.outcome() == Outcome::Unknown)
            .map(|(logical_id, state)| {
                let to = state
                    .recipient()
                    .map_or("someone".to_owned(), |id| self.sender_label(&id));
                format!("{} to {to}", escape_for_display(logical_id))
            })
            .collect();
        if !unknown.is_empty() {
            items.push(BriefItem::escaped(
                BriefKind::Alert,
                &format!(
                    "{} DM(s) with an unknown outcome: {}",
                    unknown.len(),
                    unknown.join(", ")
                ),
            ));
        }
        if !self.open_asks.is_empty() {
            items.push(BriefItem::local(
                BriefKind::Alert,
                &format!("{} confirmation(s) waiting for you", self.open_asks.len()),
            ));
        }
        if let Some(vault) = &self.vault {
            match open_loops_in(vault) {
                Ok((loops, secret)) => {
                    items.extend(loops.iter().map(|r| match &r.text {
                        LoadedText::Stored(text) => {
                            BriefItem::local(BriefKind::OpenLoop, unless_credential(text.as_str()))
                        }
                        LoadedText::Untrusted(text) => {
                            BriefItem::untrusted(BriefKind::OpenLoop, "[untrusted]", text)
                        }
                    }));
                    if !secret.is_empty() {
                        items.push(BriefItem::local(
                            BriefKind::OpenLoop,
                            &format!("{} secret open loop(s); see /loops", secret.len()),
                        ));
                    }
                }
                Err(e) => problems.push(format!("Open loops not checked: {e}")),
            }
        }
        match self.fetch_inbox() {
            Ok(drain) => {
                let read = self.read_among(&drain);
                problems.extend(read.notice());
                problems.extend(drain_problems(&drain, &read));
                let mut dms = drain.dms;
                dms.retain(|dm| read.delivery(dm.msg_id) != Delivery::Reread);
                let mut sealed = 0;
                let mut texts = Vec::new();
                for dm in dms.iter().rev() {
                    match &dm.body {
                        InboundBody::Envelope(_) => sealed += 1,
                        InboundBody::Text(text) => texts.push(BriefItem::untrusted(
                            BriefKind::Message,
                            &format!(
                                "Recent DM from [untrusted peer {}]",
                                self.sender_label(&dm.sender)
                            ),
                            text,
                        )),
                    }
                }
                texts.truncate(BRIEF_DM_LIMIT);
                if sealed > 0 {
                    items.push(BriefItem::local(
                        BriefKind::Message,
                        &format!("{sealed} unread signed envelope(s); read with /inbox"),
                    ));
                }
                items.extend(texts);
            }
            Err(e) => problems.push(format!("Inbox not checked: {}", self.x0xd_error(&e))),
        }

        let bundle = BriefBundle::new(items);
        let ordered = match &self.butler {
            Some(butler) => butler.rank_brief(&bundle),
            None => bundle.items().iter().collect(),
        };
        // Peers can influence the order through their messages, so an alert is always
        // shown, even where the order would leave it out.
        let shown: Vec<_> = ordered
            .iter()
            .enumerate()
            .filter(|(i, item)| *i < BRIEF_LIMIT || item.kind() == BriefKind::Alert)
            .map(|(_, item)| format!("- {}", item.line()))
            .collect();
        let mut out = Vec::new();
        if !shown.is_empty() {
            let hidden = ordered.len() - shown.len();
            out.push("Brief:".to_owned());
            out.extend(shown);
            if hidden > 0 {
                out.push(format!("and {hidden} more"));
            }
        } else if problems.is_empty() {
            out.push("Nothing needs your attention.".to_owned());
        }
        out.extend(problems);
        reply_lines(&out)
    }

    /// List every open loop with its id, which it takes to close or delete it.
    fn open_loops(&self, origin: &Origin) -> Vec<Output> {
        let Some(vault) = &self.vault else {
            return vec![reply_truncated(NO_VAULT)];
        };
        if let Err(denied) = self.authorise_read(origin) {
            return vec![reply_truncated(&denied)];
        }
        let (loops, secret) = match open_loops_in(vault) {
            Ok(found) => found,
            Err(e) => return vec![reply_truncated(&format!("Open loops error: {e}"))],
        };
        let secret = secret.iter().map(|id| format!("[{id}] {SECRET_TEXT}"));
        let lines: Vec<String> = loops.iter().map(recall_line).chain(secret).collect();
        if lines.is_empty() {
            return vec![reply_truncated("No open loops.")];
        }
        reply_lines(&lines)
    }

    /// Carry out what natural-language input asked for. The butler only decided what that
    /// is; every action takes the same path through the gate as its slash command.
    fn handle_butler_verdict(&mut self, via: Via, verdict: TurnVerdict) -> Vec<Output> {
        // A model took part, so typed input is not `OwnerTyped`. Speech keeps its own
        // origin, which the matrix never lets commit.
        let origin = match via {
            Via::Typed => Origin::Model,
            Via::Speech => Origin::OwnerSpeech,
        };
        let msg = match verdict {
            TurnVerdict::Plan(ButlerPlan::Write(ActionProposal::SendDm(dm))) => {
                return self.propose_dm(origin, dm.taint(), dm.to(), dm.body().as_str());
            }
            TurnVerdict::Plan(ButlerPlan::Write(ActionProposal::Remember(note))) => {
                let (taint, secret) = (note.taint(), note.is_secret());
                let text = note.into_fact().into_text();
                return vec![self.save(NoteKind::Note, origin, taint, secret, text)];
            }
            TurnVerdict::Plan(ButlerPlan::Recall { query }) => {
                self.recall(&origin, query.as_str())
            }
            TurnVerdict::Plan(ButlerPlan::Receipt { logical_id }) => {
                self.receipt(&origin, logical_id.as_str(), None)
            }
            TurnVerdict::Plan(ButlerPlan::OpenLoops) => return self.open_loops(&origin),
            TurnVerdict::Plan(ButlerPlan::Brief) => return self.brief(&origin),
            TurnVerdict::Escalate(dossier) => match dossier.reason() {
                EscalationReason::MultipleRequests => {
                    "That looks like more than one request, so nothing was done. Please ask for one thing at a time.".to_owned()
                }
                EscalationReason::Specialist(intent) => format!(
                    "That needs a specialist model ({}), which is not connected yet. Nothing was done.",
                    intent.as_str()
                ),
            },
            TurnVerdict::Clarify(reason) => clarify_message(reason).to_owned(),
            TurnVerdict::Unsupported(intent) => format!(
                "I took that as \"{}\", which I cannot do yet. Nothing was done.",
                intent.as_str()
            ),
            TurnVerdict::NoRequest => {
                format!("I did not find a request in that. Commands: {COMMANDS}.")
            }
            TurnVerdict::Unavailable(e) => {
                format!("Butler unavailable; slash commands still work. ({e})")
            }
        };
        vec![reply_truncated(&msg)]
    }

    fn handle_note_command(&mut self, kind: NoteKind, via: Via, text: &str) -> Output {
        if text.is_empty() {
            return reply_truncated(match kind {
                NoteKind::Note => "Usage: /remember <text>",
                NoteKind::OpenLoop => "Usage: /loop <text>",
            });
        }
        let text = self.input_cap.admit(text.to_owned());
        self.save(kind, origin_of(via), Taint::Clean, false, text)
    }

    /// Store owner text locally, or ask the owner first, see [`Self::set_confirm_notes`].
    /// This is a reversible draft, so it needs the matrix but no approval capsule. Tainted
    /// text is stored, and later shown, as untrusted. `secret` if it is known to be a
    /// credential, whatever `text` looks like by itself.
    fn save(
        &mut self,
        kind: NoteKind,
        origin: Origin,
        taint: Taint,
        secret: bool,
        text: OwnerText,
    ) -> Output {
        if self.vault.is_none() {
            return reply_truncated(NO_VAULT);
        }
        let id = match RecordId::random() {
            Ok(id) => id,
            Err(e) => return reply_truncated(&format!("Not saved: {}", escaped(&e))),
        };
        let secret = secret || should_block_remote_egress(text.as_str());
        let note = HeldNote {
            kind,
            id,
            origin,
            taint,
            secret,
            text,
        };
        if !self.confirm_notes {
            return reply_truncated(&self.store_note(note));
        }
        // Do not ask about what will be denied anyway.
        if let Err(e) = self
            .gate
            .authorise_local(&note.origin, Effect::Draft, taint)
        {
            return reply_truncated(&format!("Denied: {}", escaped(&e)));
        }
        let mark = match taint {
            Taint::Clean => "",
            Taint::Untrusted => "[untrusted] ",
        };
        let what = match kind {
            NoteKind::Note => "note",
            NoteKind::OpenLoop => "open loop",
        };
        let shown = format!(
            "Save this {what}? {mark}{}",
            preview(note.text.as_str(), secret)
        );
        let shown_sha256 = shown_sha256(&shown);
        let ask = OpenAsk::Note { note, shown_sha256 };
        self.ask(shown, shown_sha256, ask)
    }

    /// Ask the owner to confirm `ask`. The id follows from it, because the REPL goes by the id
    /// to tell what is final.
    fn ask(&mut self, shown: String, shown_sha256: Sha256Hex, ask: OpenAsk) -> Output {
        let name = match &ask {
            OpenAsk::Send(pending_id) => pending_id.as_str().to_owned(),
            OpenAsk::Note { note, .. } => format!("{NOTE_ASK_PREFIX}{}", note.id),
            OpenAsk::CloseLoop { close, .. } => format!("{CLOSE_ASK_PREFIX}{}", close.id),
            OpenAsk::Forget { id, .. } => format!("{FORGET_ASK_PREFIX}{id}"),
        };
        let (Ok(ask_id), Ok(shown)) = (AskId::new(name.clone()), BoundedText::new(shown)) else {
            return reply_truncated("The confirmation is too long. Nothing was done.");
        };
        self.open_asks.insert(name, ask);
        Output::Ask {
            ask_id,
            shown,
            shown_sha256,
        }
    }

    fn store_note(&self, note: HeldNote) -> String {
        let Some(vault) = &self.vault else {
            return NO_VAULT.to_owned();
        };
        let HeldNote {
            kind,
            id,
            origin,
            taint,
            secret,
            text,
        } = note;
        let tier = if secret {
            DataTier::T0Secret
        } else {
            DataTier::T2Private
        };
        let compartment = match notes_compartment() {
            Ok(compartment) => compartment,
            Err(e) => return format!("Not saved: {}", escaped(&e)),
        };
        let (op, record_kind) = match kind {
            NoteKind::Note => (LocalWriteOp::Remember, RecordKind::Memory),
            NoteKind::OpenLoop => (
                LocalWriteOp::OpenLoop,
                RecordKind::OpenLoop(LoopStatus::Open),
            ),
        };
        let text = match taint {
            Taint::Clean => NewText::Owner(text),
            Taint::Untrusted => NewText::Untrusted(UntrustedText::from_external(text.as_str())),
        };
        let written = self
            .gate
            .local_write(&origin, taint, op, &id.to_string(), |now_ms| {
                vault.insert_record(NewRecord {
                    id,
                    kind: record_kind,
                    label: Label { tier, compartment },
                    text,
                    now_ms,
                })
            });
        match (written, kind) {
            (Ok(Ok(())), NoteKind::Note) if secret => format!(
                "Remembered as a secret (id {id}). It looks like a credential, so it is stored encrypted and will not appear in /recall."
            ),
            (Ok(Ok(())), NoteKind::Note) => format!("Remembered (id {id})."),
            (Ok(Ok(())), NoteKind::OpenLoop) if secret => format!(
                "Open loop saved as a secret (id {id}). It looks like a credential, so it is stored encrypted and /loops will show only its id."
            ),
            (Ok(Ok(())), NoteKind::OpenLoop) => format!("Open loop saved (id {id})."),
            (Ok(Err(e)), _) => format!("Not saved: {}", escaped(&e)),
            (Err(e @ GateError::MatrixDenied(_)), _) => format!("Denied: {}", escaped(&e)),
            (Err(e), _) => format!(
                "Audit error, so it may not have been stored: {}",
                escaped(&e)
            ),
        }
    }

    /// The note or open loop with the id `id`, or why there is none.
    fn find_record(&self, id: &str) -> Result<Record, String> {
        let Some(vault) = &self.vault else {
            return Err(NO_VAULT.to_owned());
        };
        let id = RecordId::parse(id).map_err(|_| {
            "That is not an id. It has 32 characters, 0-9 and a-f, and /loops and /recall show it in brackets.".to_owned()
        })?;
        let notes = notes_compartment().map_err(|e| sentence(escaped(&e)))?;
        match vault.get_record(&id) {
            Ok(Some(record)) if record.label.compartment == notes => Ok(record),
            Ok(_) => Err(format!("There is no note or open loop with the id {id}.")),
            Err(e) => Err(sentence(escaped(&e))),
        }
    }

    /// Close an open loop, or ask the owner first, see [`Self::set_confirm_notes`].
    fn handle_close_command(&mut self, closing: Closing, via: Via, id: &str) -> Output {
        if id.is_empty() {
            return reply_truncated(match closing {
                Closing::Done => "Usage: /done <id>, with an id from /loops",
                Closing::Cancelled => "Usage: /cancel <id>, with an id from /loops",
            });
        }
        let origin = origin_of(via);
        if let Err(e) = self
            .gate
            .authorise_local(&origin, closing.op().effect(), Taint::Clean)
        {
            return reply_truncated(&format!("Denied: {}", escaped(&e)));
        }
        let found = self.find_record(id).and_then(|record| match record.kind {
            RecordKind::OpenLoop(LoopStatus::Open) => Ok(record),
            RecordKind::OpenLoop(LoopStatus::Resolved) => Err("That loop is already done.".into()),
            RecordKind::OpenLoop(LoopStatus::Cancelled) => {
                Err("That loop was already cancelled.".into())
            }
            RecordKind::Memory => Err("That is a note and not an open loop.".into()),
        });
        let record = match found {
            Ok(record) => record,
            Err(why) => return reply_truncated(&format!("{why} Nothing was changed.")),
        };
        let close = HeldClose {
            id: record.id,
            revision: record.revision,
            closing,
            origin,
        };
        if !self.confirm_notes {
            return reply_truncated(&self.close_loop(&close));
        }
        let question = match closing {
            Closing::Done => "Mark this open loop as done?",
            Closing::Cancelled => "Cancel this open loop?",
        };
        let shown = format!("{question} {}", describe(&record));
        let shown_sha256 = shown_sha256(&shown);
        let ask = OpenAsk::CloseLoop {
            close,
            shown_sha256,
        };
        self.ask(shown, shown_sha256, ask)
    }

    fn close_loop(&self, close: &HeldClose) -> String {
        let Some(vault) = &self.vault else {
            return NO_VAULT.to_owned();
        };
        let HeldClose {
            id,
            revision,
            closing,
            origin,
        } = close;
        let status = closing.status();
        let written = self.gate.local_write(
            origin,
            Taint::Clean,
            closing.op(),
            &id.to_string(),
            |now_ms| {
                vault
                    .set_loop_status(id, *revision, status, now_ms)
                    .map(|_| ())
            },
        );
        match (written, closing) {
            (Ok(Ok(())), Closing::Done) => format!("Done (id {id})."),
            (Ok(Ok(())), Closing::Cancelled) => format!("Cancelled (id {id})."),
            (Ok(Err(e)), _) => format!("Not changed: {}", escaped(&e)),
            (Err(e @ GateError::MatrixDenied(_)), _) => format!("Denied: {}", escaped(&e)),
            (Err(e), _) => format!(
                "Audit error, so the loop may not have been closed: {}",
                escaped(&e)
            ),
        }
    }

    /// Ask the owner to confirm that a note or open loop is deleted. Unlike saving one, this
    /// is final, so it always asks, and the gate checks the answer.
    fn handle_forget_command(&mut self, via: Via, id: &str) -> Output {
        if id.is_empty() {
            return reply_truncated("Usage: /forget <id>, with an id from /loops or /recall");
        }
        let record = match self.find_record(id) {
            Ok(record) => record,
            Err(why) => return reply_truncated(&format!("{why} Nothing was deleted.")),
        };
        let what = match record.kind {
            RecordKind::Memory => "note",
            RecordKind::OpenLoop(LoopStatus::Open) => "open loop",
            RecordKind::OpenLoop(_) => "closed loop",
        };
        let id = record.id;
        let shown = format!("Delete this {what} for good? {}", describe(&record));
        let pending =
            match self
                .gate
                .propose_delete(&origin_of(via), Taint::Clean, &id.to_string(), &shown)
            {
                Ok(pending) => pending,
                Err(e) => {
                    return reply_truncated(&format!(
                        "Denied: {}. Nothing was deleted.",
                        escaped(&e)
                    ))
                }
            };
        let shown_sha256 = Sha256Hex::from_bytes(pending.shown_sha256());
        let ask = OpenAsk::Forget {
            id,
            revision: record.revision,
            pending,
        };
        self.ask(shown, shown_sha256, ask)
    }

    /// Delete a record for good. `Err` says why nothing was even attempted.
    fn forget(
        &self,
        id: RecordId,
        revision: u64,
        pending: PendingDelete,
        via: Via,
        digest: &Sha256Hex,
    ) -> Result<String, String> {
        let vault = self.vault.as_ref().ok_or(NO_VAULT)?;
        let approver = origin_of(via);
        let deletion = self
            .gate
            .delete_approved(pending, &approver, *digest.as_bytes(), || {
                vault.delete_record(&id, revision)
            })
            .map_err(|e| escaped(&e))?;
        let mut msg = match deletion.result {
            Ok(()) => format!("Deleted (id {id})."),
            Err(e) => format!("Not deleted: {}", escaped(&e)),
        };
        if let Err(e) = deletion.recorded {
            msg.push_str(&format!(" (warning: audit settle error: {})", escaped(&e)));
        }
        Ok(msg)
    }

    fn handle_recall_command(&self, via: Via, query: &str) -> String {
        if query.is_empty() {
            return "Usage: /recall <query>".to_owned();
        }
        self.recall(&origin_of(via), query)
    }

    fn recall(&self, origin: &Origin, query: &str) -> String {
        let Some(vault) = &self.vault else {
            return NO_VAULT.to_owned();
        };
        if let Err(denied) = self.authorise_read(origin) {
            return denied;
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

    fn handle_receipt_command(&mut self, via: Via, args: &str) -> String {
        if args.is_empty() {
            return RECEIPT_USAGE.to_owned();
        }
        let (logical_id, who) = split_word(args);
        let agent = match self.find_peer(who) {
            Ok(agent) => agent,
            Err(unknown) => return unknown.to_owned(),
        };
        self.receipt(&origin_of(via), logical_id, agent)
    }

    /// Look up a delivery receipt, and settle an unknown send if it proves delivery.
    fn receipt(&mut self, origin: &Origin, logical_id: &str, agent: Option<AgentId>) -> String {
        if let Err(denied) = self.authorise_read(origin) {
            return denied;
        }
        let recorded = || self.sends.get(logical_id).and_then(IntentState::recipient);
        let Some(to) = agent.or_else(recorded) else {
            return format!("No recorded recipient for that logical_id. {RECEIPT_USAGE}");
        };

        let shown_id = escape_for_display(logical_id);
        let receipt = match self.client.dm_receipt(logical_id, &to) {
            Ok(receipt) => receipt,
            Err(e) if e.is_unreachable_or_unauthorised() || e.is_refused() => {
                return format!(
                    "Receipt for {shown_id} not checked: {} This does not mean the DM failed.",
                    sentence(self.x0xd_error(&e))
                );
            }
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
        match self.recipient_and_text(rest) {
            Ok((to, text)) => self.propose_dm(origin_of(via), Taint::Clean, to, text),
            Err(refusal) => vec![reply_truncated(refusal)],
        }
    }

    /// Split the arguments of `/send`, or say why not. A recipient is an agent id, or else the
    /// longest name that `args` begins with. If that leaves no message, a shorter name is not
    /// tried, because the owner may have meant either.
    fn recipient_and_text<'a>(&self, args: &'a str) -> Result<(AgentId, &'a str), &'static str> {
        if args.is_empty() {
            return Err(SEND_USAGE);
        }
        let (word, rest) = split_word(args);
        let (to, text) = if let Ok(id) = AgentId::parse(word) {
            (id, rest)
        } else {
            let book = &self.peers.book;
            let (name, id, len) = book.match_prefix(args).ok_or(UNKNOWN_RECIPIENT)?;
            // "Ann  Smith" is not the name "Ann Smith", but nor is it meant for "Ann".
            let spaced = args.split_whitespace().collect::<Vec<_>>().join(" ");
            if book
                .match_prefix(&spaced)
                .is_some_and(|(other, ..)| other.len() > name.len())
            {
                return Err(AMBIGUOUS_RECIPIENT);
            }
            let rest = &args[len..];
            if !rest.starts_with(char::is_whitespace) {
                return Err(SEND_USAGE);
            }
            (id, rest.trim_start())
        };
        if text.is_empty() {
            return Err(SEND_USAGE);
        }
        Ok((to, text))
    }

    /// Ask the owner to confirm a DM. Nothing is sent until they approve exactly what
    /// they were shown, which includes their name for `to` if they have one.
    fn propose_dm(&mut self, origin: Origin, taint: Taint, to: AgentId, body: &str) -> Vec<Output> {
        let comp = match Compartment::parse("dm") {
            Ok(c) => c,
            Err(e) => {
                return vec![reply_truncated(&format!(
                    "Internal compartment error: {}",
                    escaped(&e)
                ))]
            }
        };

        let action = Action::SendDm {
            to,
            body: body.to_owned(),
            label: Label {
                tier: DataTier::T3Shareable(RecipientSet::singleton(Recipient::Agent(to))),
                compartment: comp.clone(),
            },
            from_compartment: comp,
        };

        let name = self.peers.book.name_of(&to);
        match self.gate.propose_named(origin, taint, action, name) {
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
                self.open_asks
                    .insert(ask_id_str, OpenAsk::Send(pending.id().clone()));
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
        let pending_id = match self.open_asks.remove(ask_id.as_str()) {
            Some(OpenAsk::Send(pending_id)) => pending_id,
            Some(OpenAsk::Note { note, shown_sha256 }) => {
                return match why_not(via, choice, digest == shown_sha256) {
                    None => vec![reply_truncated(&self.store_note(note))],
                    Some(why) => retracted(ask_id, &format!("Not saved{why}")),
                };
            }
            Some(OpenAsk::CloseLoop {
                close,
                shown_sha256,
            }) => {
                return match why_not(via, choice, digest == shown_sha256) {
                    None => vec![reply_truncated(&self.close_loop(&close))],
                    Some(why) => retracted(ask_id, &format!("Not changed{why}")),
                };
            }
            Some(OpenAsk::Forget {
                id,
                revision,
                pending,
            }) => {
                // The gate has the last word on who approved what, so it does not ask here.
                return match choice {
                    Choice::Approve => match self.forget(id, revision, pending, via, &digest) {
                        Ok(msg) => vec![reply_truncated(&msg)],
                        Err(why) => retracted(ask_id, &format!("Nothing was deleted: {why}")),
                    },
                    Choice::Decline => retracted(ask_id, "Nothing was deleted."),
                    Choice::Pick(_) => retracted(
                        ask_id,
                        "Nothing was deleted: pick choice is not valid here.",
                    ),
                };
            }
            None => return vec![reply_truncated("No pending confirmation with that ask_id.")],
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
                    Err(e) if e.is_definitively_not_sent() => (
                        Outcome::Failed,
                        format!("Send failed: {}", self.x0xd_error(&e)),
                    ),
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

            let mut outputs = self.handle_input(input);
            // Hold back `Ready` until what was shown is recorded, so that a client that
            // sees it knows nothing will be repeated.
            let ready = outputs.pop_if(|last| {
                matches!(
                    last,
                    Output::Status {
                        state: State::Ready
                    }
                )
            });
            write_outputs(writer, &outputs)?;
            let mut rest = self.confirm_shown();
            rest.extend(ready);
            write_outputs(writer, &rest)?;
            if self.stopped {
                return Ok(());
            }
        }
    }
}

/// Why the answer to a confirmation that is not final does not approve it, to follow "Not
/// saved". `None` if it does.
fn why_not(via: Via, choice: Choice, as_shown: bool) -> Option<&'static str> {
    match (via, choice) {
        (Via::Typed, Choice::Approve) if as_shown => None,
        (Via::Typed, Choice::Approve) => {
            Some(": that approves something other than what was shown.")
        }
        (Via::Typed, Choice::Decline) => Some("."),
        (Via::Typed, Choice::Pick(_)) => Some(": pick choice is not valid here."),
        (Via::Speech, _) => Some(": speech input cannot confirm this."),
    }
}

fn retracted(ask_id: AskId, reply: &str) -> Vec<Output> {
    vec![Output::Retract { ask_id }, reply_truncated(reply)]
}

/// Add `new` to `known`, oldest first and without repeats. Like the vault, keeps only the
/// newest [`MAX_READ_DMS`].
fn remember_dms(known: &mut Vec<[u8; 32]>, new: &[[u8; 32]]) {
    for id in new {
        if !known.contains(id) {
            known.push(*id);
        }
    }
    known.drain(..known.len().saturating_sub(MAX_READ_DMS));
}

fn clarify_message(reason: ClarifyReason) -> &'static str {
    match reason {
        ClarifyReason::Unclear => "I am not sure what you want. Nothing was done.",
        ClarifyReason::UnknownRecipient => {
            "That looks like something to send, but I could not tell to whom. Start with a name from your peers file or a 64-hex agent id, for example: Text Ann that I am on my way. Nothing was sent."
        }
        ClarifyReason::MissingMessage => {
            "What exactly should the message say? For example: Text Ann that I am on my way. Nothing was sent."
        }
        ClarifyReason::MixedMessage => {
            "Part of that message looks quoted or pasted, so I cannot tell which words are yours. Put the whole message in quotes, or use /send. Nothing was sent."
        }
        ClarifyReason::SendConflict => {
            "That starts like a message to send, but I also read it as something else, so nothing was sent. Rephrase it, or use /send <name|64-hex-agent-id> <text>."
        }
        ClarifyReason::Hostile => {
            "That contains text that tries to give me instructions, so I will not draft a message from it. Nothing was sent. Use /send if you mean it."
        }
        ClarifyReason::Remember => "To save a note, use /remember <text>. Nothing was saved.",
        ClarifyReason::MissingQuery => "What should I look for? You can also use /recall <query>.",
        ClarifyReason::Secret => {
            "That looks like it contains a credential, so I did not process it. Nothing was done."
        }
        ClarifyReason::TooLong => "That is too long for me. Please use a slash command.",
    }
}

/// For each of `dms`, which are oldest first, the place among them at which its turn comes to
/// be shown.
///
/// Of unread DMs with the same envelope the oldest is genuine, so the others wait for it and
/// come right after it, even if that is not before the next `/inbox`. But they do not wait for
/// one that cannot be marked as read, which may never fit.
fn inbox_turns(dms: &[InboundDm], state: &ReadState) -> Vec<usize> {
    let mut genuine = HashMap::new();
    let turn = |(i, dm): (usize, &InboundDm)| {
        let InboundBody::Envelope(sealed) = &dm.body else {
            return i;
        };
        if state.delivery(dm.msg_id) == Delivery::Reread {
            return i;
        }
        let Some(id) = sealed.claimed_id() else {
            return i;
        };
        let same = (dm.sender, id, dm.msg_id.is_none());
        *genuine.entry(same).or_insert(i)
    };
    dms.iter().enumerate().map(turn).collect()
}

/// What keeps `drain` from being all of the received messages, apart from older ones that were
/// read.
fn drain_problems(drain: &Drain, read: &ReadState) -> Vec<String> {
    let mut problems = Vec::new();
    let unread = read.unread_evicted(drain);
    if unread > 0 {
        problems.push(format!(
            "The list of messages may be incomplete: {unread} older received message(s) that may be unread are not among the newest {INBOX_LIMIT}, which are all that Fae looks at."
        ));
    }
    if drain.stored >= INBOX_BACKFILL {
        problems.push(format!(
            "The list of messages may be incomplete: x0xd sent {INBOX_BACKFILL} stored messages, received and sent, which is the most that it sends. If it has older ones, some of them may be unread."
        ));
    }
    if drain.oversized > 0 {
        problems.push(format!(
            "{} event(s) from x0xd were too large to read, and were skipped. Any of them may be a message.",
            drain.oversized
        ));
    }
    let why = match &drain.end {
        DrainEnd::Live => return problems,
        DrainEnd::Deadline => "x0xd took too long to send them all".to_owned(),
        DrainEnd::Stalled => "x0xd stopped sending before the end".to_owned(),
        DrainEnd::Closed => "x0xd closed the connection before the end".to_owned(),
        DrainEnd::Failed(e) => format!("reading from x0xd failed: {}", escaped(e)),
    };
    problems.push(format!(
        "The list of messages is incomplete, because {why}. Try again."
    ));
    problems
}

/// `ms` since 1970 as a date and time, unless it is too far off to be one.
fn utc_minute(ms: u64) -> Option<String> {
    let minutes = ms / 60_000;
    // Days since 0000-03-01, so that a leap day is the last one of its year. All leap years
    // repeat every 400 years, which are 146,097 days.
    let days = minutes / 1440 + 719_468;
    let (era, day_of_era) = (days / 146_097, days % 146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    // Counted from March. Five months in a row from there always have 153 days.
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let march_year = era * 400 + year_of_era;
    let (year, month) = if march_month < 10 {
        (march_year, march_month + 3)
    } else {
        (march_year + 1, march_month - 9)
    };
    (2020..2100).contains(&year).then(|| {
        format!(
            "{year}-{month:02}-{day:02} {:02}:{:02} UTC",
            minutes / 60 % 24,
            minutes % 60
        )
    })
}

/// Lines that show the first `max_chars` characters of `text`, see [`Session::dm_label`].
fn text_lines(label: &str, text: &UntrustedText, max_chars: usize) -> Vec<String> {
    labelled_lines(
        &format!("{label}]: "),
        &format!("{label}, continued]: "),
        &text.redacted_preview(max_chars),
    )
}

/// Lines for an envelope that went through the gate, see [`Session::dm_label`].
fn envelope_lines(label: &str, opened: &Result<AcceptedEnvelope, GateError>) -> Vec<String> {
    match opened {
        Ok(env) => {
            let label = format!(
                "{label}, signed envelope {}",
                escape_for_display(env.envelope_id())
            );
            // The gate will not open it again, so show all of it now.
            labelled_lines(
                &format!("{label}, {}]: ", kind_label(env.kind())),
                &format!("{label}, continued]: "),
                &env.text().redacted_preview(usize::MAX),
            )
        }
        // The normal second sight of one that was shown before. Inside the brackets, because
        // what follows them is the peer's.
        Err(GateError::ReplayedEnvelope) => vec![format!(
            "{label}, signed envelope that was already received; not shown again]"
        )],
        Err(e) => vec![format!("{label}, envelope rejected: {}]", escaped(e))],
    }
}

const fn kind_label(kind: EnvelopeKind) -> &'static str {
    match kind {
        EnvelopeKind::DirectMessage => "direct message",
        EnvelopeKind::ConsentReceipt => "consent receipt",
        EnvelopeKind::ConsentRevocation => "consent revocation",
        EnvelopeKind::MemoryShareOffer => "memory share offer",
        EnvelopeKind::PresenceUpdate => "presence update",
    }
}

fn notes_compartment() -> Result<Compartment, MembraneError> {
    Compartment::parse(NOTES_COMPARTMENT)
}

/// The open loops, and the ids of those that are secrets.
fn open_loops_in(vault: &Vault) -> Result<(Vec<Record>, Vec<RecordId>), String> {
    let notes = notes_compartment().map_err(|e| escaped(&e))?;
    let loops = vault.list_open_loops(&notes).map_err(|e| escaped(&e))?;
    let secret = vault
        .list_secret_open_loops(&notes)
        .map_err(|e| escaped(&e))?;
    Ok((loops, secret))
}

/// What a confirmation shows of a stored record: its id, when it was saved, and its text,
/// unless that is a secret or looks like one.
fn describe(record: &Record) -> String {
    let saved = utc_minute(record.created_ms)
        .map(|when| format!(", saved {when}"))
        .unwrap_or_default();
    let text = match &record.text {
        _ if record.label.tier == DataTier::T0Secret => SECRET_TEXT.to_owned(),
        LoadedText::Stored(text) if should_block_remote_egress(text.as_str()) => {
            SECRET_TEXT.to_owned()
        }
        LoadedText::Untrusted(text) if text.scan().should_block_remote_egress() => {
            SECRET_TEXT.to_owned()
        }
        LoadedText::Stored(text) => preview(text.as_str(), false),
        // A character takes up to 4 bytes.
        LoadedText::Untrusted(text) => {
            format!("[untrusted] {}", text.redacted_preview(PREVIEW_BYTES / 4))
        }
    };
    format!("[{}{saved}] {text}", record.id)
}

/// Arguments of `command` if `line` invokes it, trimmed and possibly empty.
fn command_args<'a>(line: &'a str, command: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(command)?;
    (rest.is_empty() || rest.starts_with(char::is_whitespace)).then(|| rest.trim())
}

/// The first word of `text`, and what follows it without the space between them.
fn split_word(text: &str) -> (&str, &str) {
    let (word, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    (word, rest.trim_start())
}

fn retract(ask_id: &str) -> Option<Output> {
    AskId::new(ask_id)
        .ok()
        .map(|ask_id| Output::Retract { ask_id })
}

/// True if `ask_id` is about saving a note or an open loop, see [`Session::set_confirm_notes`].
pub fn is_note_ask(ask_id: &AskId) -> bool {
    ask_id.as_str().starts_with(NOTE_ASK_PREFIX)
}

/// True if `ask_id` is about closing an open loop, see [`Session::set_confirm_notes`].
pub fn is_close_ask(ask_id: &AskId) -> bool {
    ask_id.as_str().starts_with(CLOSE_ASK_PREFIX)
}

/// What to show the owner of `text` when asking about it: escaped, and with its length if not
/// all of it fits. Nothing of it if it is a `secret`.
pub fn preview(text: &str, secret: bool) -> String {
    let length = text.chars().count();
    if secret {
        return format!("(looks like a credential; {length} characters, not shown)");
    }
    let mut out = String::new();
    for c in text.chars() {
        let shown = escape_for_display(c.encode_utf8(&mut [0; 4]));
        if out.len() + shown.len() > PREVIEW_BYTES {
            return format!("{out}... (cut off; {length} characters in all)");
        }
        out.push_str(&shown);
    }
    out
}

/// `text`, or a placeholder if it looks like a credential. New ones are stored as secrets
/// and never listed, but a note may have been stored before the scanner could tell.
fn unless_credential(text: &str) -> &str {
    if should_block_remote_egress(text) {
        "(hidden: this looks like a credential)"
    } else {
        text
    }
}

/// Render one search hit. Tainted text is redacted as well as escaped, and marked.
fn recall_line(record: &Record) -> String {
    match &record.text {
        LoadedText::Stored(text) => {
            let shown = escape_for_display(unless_credential(text.as_str()));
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

/// `text` with a full stop, so that another sentence can follow.
fn sentence(mut text: String) -> String {
    if !text.ends_with('.') {
        text.push('.');
    }
    text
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

/// Most bytes in one reply.
const MAX_REPLY_BYTES: usize = 4096;

fn reply_truncated(msg: &str) -> Output {
    if let Ok(text) = BoundedText::<MAX_REPLY_BYTES>::new(msg) {
        return Output::Reply { text };
    }
    let mut end = 0;
    for (idx, ch) in msg.char_indices() {
        if idx + ch.len_utf8() > MAX_REPLY_BYTES - 6 {
            break;
        }
        end = idx + ch.len_utf8();
    }
    let truncated = format!("{}...", &msg[..end]);
    let text = BoundedText::new(truncated).unwrap_or_else(|_| BoundedText::empty());
    Output::Reply { text }
}

/// Show `lines` over as many replies as it takes, without breaking a line.
fn reply_lines(lines: &[String]) -> Vec<Output> {
    let mut out = Vec::new();
    let mut text = String::new();
    for line in lines {
        if !text.is_empty() {
            if text.len() + 1 + line.len() > MAX_REPLY_BYTES {
                out.push(reply_truncated(&std::mem::take(&mut text)));
            } else {
                text.push('\n');
            }
        }
        text.push_str(line);
    }
    if !text.is_empty() {
        out.push(reply_truncated(&text));
    }
    out
}

/// Split `body` over as many lines as it takes for [`reply_lines`]. Each is labelled, so no
/// part of untrusted text appears without its origin.
fn labelled_lines(first: &str, next: &str, body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut label = first;
    let mut rest = body;
    loop {
        let mut cut = rest.len().min(MAX_REPLY_BYTES.saturating_sub(label.len()));
        while !rest.is_char_boundary(cut) {
            cut -= 1;
        }
        out.push(format!("{label}{}", &rest[..cut]));
        rest = &rest[cut..];
        if rest.is_empty() || cut == 0 {
            return out;
        }
        label = next;
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use fae_gate::{
        AuditLog, Gate, InMemoryAuditHandle, ManualClock, ReplayStore as _, ReplayVerdict, Reserved,
    };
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
        let agent_id = format!(" agent_id={} ", "11".repeat(32));
        assert!(status.contains(&agent_id), "{status}");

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
        assert_eq!(last.path, "/direct/events?backfill=500");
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

    /// A session with a vault that asks before it saves, and what it puts in the audit log.
    fn asking_session(dir: &TempDir) -> (Session<MockTransport>, InMemoryAuditHandle, Vault) {
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let (session, _, audit) = new_audited_session();
        let mut session = session.with_vault(Some(vault.clone()));
        session.set_confirm_notes(true);
        (session, audit, vault)
    }

    fn saved(vault: &Vault) -> usize {
        let scope = notes_compartment().expect("valid");
        vault.search(&scope, "tea", 10).expect("search").len()
    }

    /// The only confirmation in `outs`.
    fn asked(outs: &[Output]) -> (AskId, String, Sha256Hex) {
        let asks: Vec<_> = outs
            .iter()
            .filter_map(|o| match o {
                Output::Ask {
                    ask_id,
                    shown,
                    shown_sha256,
                } => Some((ask_id.clone(), shown.as_str().to_owned(), *shown_sha256)),
                _ => None,
            })
            .collect();
        let [ask] = <[_; 1]>::try_from(asks).expect("one confirmation");
        ask
    }

    #[test]
    fn a_held_note_is_stored_only_by_a_typed_approval_of_what_was_shown() {
        let dir = TempDir::new("held");
        let (mut session, audit, vault) = asking_session(&dir);
        let other = fae_io_v1::shown_sha256("Save this note? something else");
        for (via, choice, digest, reply) in [
            (Via::Typed, Choice::Decline, None, "Not saved."),
            (
                Via::Typed,
                Choice::Approve,
                Some(other),
                "Not saved: that approves",
            ),
            (Via::Typed, Choice::Pick(1), None, "Not saved: pick"),
            (Via::Speech, Choice::Approve, None, "Not saved: speech"),
        ] {
            let (ask_id, shown, shown_sha256) = asked(&say(&mut session, "/remember tea"));
            assert!(is_note_ask(&ask_id));
            assert_eq!(shown, "Save this note? tea");
            assert_eq!(shown_sha256, fae_io_v1::shown_sha256(&shown));
            let decide = Input::Decide {
                ask_id: ask_id.clone(),
                via,
                choice,
                shown_sha256: digest.unwrap_or(shown_sha256),
            };
            let outs = session.handle_input(decide);
            assert_eq!(
                outs[0],
                Output::Retract {
                    ask_id: ask_id.clone()
                }
            );
            assert!(reply_text(&outs).starts_with(reply), "{outs:?}");
            // One answer is all it takes.
            let again = session.handle_input(Input::Decide {
                ask_id,
                via: Via::Typed,
                choice: Choice::Approve,
                shown_sha256,
            });
            assert!(reply_text(&again).starts_with("No pending"), "{again:?}");
        }
        // Nothing was even attempted.
        assert_eq!((saved(&vault), audit.lines().len()), (0, 0));

        let (ask_id, _, shown_sha256) = asked(&say(&mut session, "/remember tea"));
        let outs = session.handle_input(Input::Decide {
            ask_id,
            via: Via::Typed,
            choice: Choice::Approve,
            shown_sha256,
        });
        assert!(reply_text(&outs).starts_with("Remembered (id "), "{outs:?}");
        assert_eq!((saved(&vault), audit.lines().len()), (1, 2));
    }

    #[test]
    fn stopping_or_another_request_drops_a_held_note() {
        let dir = TempDir::new("dropped");
        let (mut session, audit, vault) = asking_session(&dir);
        let peer = AgentId::from_bytes([0x42; 32]);
        let (dm, ..) = asked(&say(&mut session, &format!("/send {peer} hello")));
        type Request = fn(&mut Session<MockTransport>) -> Vec<Output>;
        let next: [Request; 3] = [
            |session| say(session, "/brief"),
            |session| session.handle_pasted(BoundedText::new("hello").expect("fits")),
            |session| session.handle_input(Input::Stop {}),
        ];
        for (i, next) in next.into_iter().enumerate() {
            let (ask_id, _, shown_sha256) = asked(&say(&mut session, "/remember tea"));
            let outs = next(&mut session);
            let retracted = |id: &AskId| outs.contains(&Output::Retract { ask_id: id.clone() });
            assert!(retracted(&ask_id), "{outs:?}");
            // The DM is the gate's, and waits until the session stops.
            assert_eq!(retracted(&dm), i == 2, "{outs:?}");
            if i == 0 {
                assert!(
                    reply_text(&outs).contains("- 1 confirmation(s)"),
                    "{outs:?}"
                );
            }
            session.handle_input(Input::Decide {
                ask_id,
                via: Via::Typed,
                choice: Choice::Approve,
                shown_sha256,
            });
        }
        assert_eq!(saved(&vault), 0);
        assert_eq!(audited(&audit, "local_write"), 0);
    }

    #[test]
    fn only_a_note_that_can_be_stored_is_asked_about() {
        let dir = TempDir::new("no-question");
        let (mut session, _, vault) = asking_session(&dir);
        let outs = say(&mut session, "/remember");
        assert!(reply_text(&outs).starts_with("Usage: "), "{outs:?}");
        let denied = session.save(
            NoteKind::Note,
            Origin::Peer(EVE),
            Taint::Clean,
            false,
            session.input_cap.admit("tea".to_owned()),
        );
        assert!(reply_text(&[denied]).starts_with("Denied: "));
        assert!(session.open_asks.is_empty());
        let mut no_vault = session.with_vault(None);
        assert_eq!(reply_text(&say(&mut no_vault, "/remember tea")), NO_VAULT);

        // `--jsonl` does not ask unless told to: a program there may have nobody to ask.
        let (session, _) = new_mock_session();
        let mut session = session.with_vault(Some(vault.clone()));
        let input = r#"{"type":"say","via":"typed","text":"/remember tea"}"#;
        let mut out = Vec::new();
        session
            .run_jsonl(&mut Cursor::new(input), &mut out)
            .expect("run");
        let out = String::from_utf8(out).expect("utf8");
        assert!(out.contains("Remembered (id "), "{out}");
        assert!(!out.contains("Save this note?"), "{out}");
        assert_eq!(saved(&vault), 1);
    }

    /// Store `text` in the notes as something other than what a command would, and return its id.
    fn insert(vault: &Vault, kind: RecordKind, tier: DataTier, text: NewText) -> RecordId {
        let id = RecordId::random().expect("id");
        let compartment = notes_compartment().expect("valid");
        vault
            .insert_record(NewRecord {
                id,
                kind,
                label: Label { tier, compartment },
                text,
                now_ms: 1_798_207_380_000,
            })
            .expect("insert");
        id
    }

    fn owner(text: &str) -> NewText {
        let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
        NewText::Owner(cap.admit(text.to_owned()))
    }

    const OPEN: RecordKind = RecordKind::OpenLoop(LoopStatus::Open);

    fn decide(session: &mut Session<MockTransport>, ask: (AskId, String, Sha256Hex)) -> String {
        let (ask_id, _, shown_sha256) = ask;
        reply_text(&session.handle_input(Input::Decide {
            ask_id,
            via: Via::Typed,
            choice: Choice::Approve,
            shown_sha256,
        }))
    }

    #[test]
    fn deleting_always_asks_and_takes_a_typed_approval_of_what_was_shown() {
        let dir = TempDir::new("forget");
        let (mut session, audit, vault) = asking_session(&dir);
        session.set_confirm_notes(false);
        let text = owner("tea");
        let id = insert(&vault, RecordKind::Memory, DataTier::T2Private, text);
        let other = fae_io_v1::shown_sha256("Delete this note for good? something else");
        for (via, choice, digest, reply) in [
            (Via::Typed, Choice::Decline, None, "Nothing was deleted."),
            (
                Via::Typed,
                Choice::Approve,
                Some(other),
                "Nothing was deleted: shown_sha256 does not match",
            ),
            (
                Via::Typed,
                Choice::Pick(1),
                None,
                "Nothing was deleted: pick",
            ),
            (
                Via::Speech,
                Choice::Approve,
                None,
                "Nothing was deleted: authorization matrix denied",
            ),
        ] {
            let (ask_id, shown, shown_sha256) = asked(&say(&mut session, &format!("/forget {id}")));
            assert!(!is_note_ask(&ask_id) && !is_close_ask(&ask_id));
            assert_eq!(
                shown,
                format!("Delete this note for good? [{id}, saved 2026-12-25 14:03 UTC] tea")
            );
            assert_eq!(shown_sha256, fae_io_v1::shown_sha256(&shown));
            let outs = session.handle_input(Input::Decide {
                ask_id: ask_id.clone(),
                via,
                choice,
                shown_sha256: digest.unwrap_or(shown_sha256),
            });
            assert_eq!(
                outs[0],
                Output::Retract {
                    ask_id: ask_id.clone()
                }
            );
            assert!(reply_text(&outs).starts_with(reply), "{outs:?}");
            // One answer is all it takes.
            let again = decide(&mut session, (ask_id, shown, shown_sha256));
            assert!(again.starts_with("No pending"), "{again}");
        }

        // Speech and pastes cannot even ask, and anything else that is said drops the question.
        let command = format!("/forget {id}");
        let spoken = session.handle_input(Input::Say {
            via: Via::Speech,
            text: BoundedText::new(&command[..]).expect("fits"),
        });
        assert!(reply_text(&spoken).contains("SpeechCannotCommit. Nothing was deleted."));
        assert_eq!(reply_text(&pasted(&mut session, &command)), PASTED_COMMAND);
        assert!(session.open_asks.is_empty());
        let ask = asked(&say(&mut session, &command));
        let outs = say(&mut session, "/loops");
        assert!(outs.contains(&Output::Retract {
            ask_id: ask.0.clone()
        }));
        assert!(decide(&mut session, ask).starts_with("No pending"));
        assert_eq!((saved(&vault), audit.lines().len()), (1, 0));

        let ask = asked(&say(&mut session, &command));
        assert_eq!(decide(&mut session, ask), format!("Deleted (id {id})."));
        assert_eq!((saved(&vault), audited(&audit, "\"forget\"")), (0, 2));
        assert_eq!(
            reply_text(&say(&mut session, &command)),
            format!("There is no note or open loop with the id {id}. Nothing was deleted.")
        );
    }

    #[test]
    fn a_record_that_changed_since_it_was_shown_is_neither_deleted_nor_closed() {
        let dir = TempDir::new("stale");
        let (mut session, _, vault) = asking_session(&dir);
        let text = owner("tea");
        let id = insert(&vault, OPEN, DataTier::T2Private, text);
        for (revision, (command, reply)) in [
            ("/forget", "Not deleted: record changed"),
            ("/done", "Not changed: record changed"),
            ("/cancel", "Not changed: record changed"),
        ]
        .into_iter()
        .enumerate()
        {
            let ask = asked(&say(&mut session, &format!("{command} {id}")));
            // Something else rewrites it meanwhile, here with the same text.
            let text = owner("tea");
            vault
                .update_record(&id, revision as u64 + 1, text, 2)
                .expect("update");
            let done = decide(&mut session, ask);
            assert!(done.starts_with(reply), "{done}");
            let loops = reply_text(&say(&mut session, "/loops"));
            assert_eq!(loops, format!("[{id}] tea"));
        }
    }

    #[test]
    fn a_confirmation_never_shows_a_secret_but_can_still_delete_it() {
        let dir = TempDir::new("forget-secret");
        let (mut session, audit, vault) = asking_session(&dir);
        let peer = |text: &str| NewText::Untrusted(UntrustedText::from_external(text));
        let (secret, private) = (DataTier::T0Secret, DataTier::T2Private);
        let hidden = "my password is hunter2";
        let records = [
            (OPEN, secret, owner("a plain looking hunter2"), SECRET_TEXT),
            // Stored before the scanner could tell.
            (OPEN, private.clone(), owner(hidden), SECRET_TEXT),
            (
                RecordKind::Memory,
                private.clone(),
                peer(hidden),
                SECRET_TEXT,
            ),
            (
                RecordKind::Memory,
                private,
                peer("tea\u{1b}[2J \\"),
                "[untrusted] tea\\u{1b}[2J \\\\",
            ),
        ];
        for (kind, tier, text, expected) in records {
            let id = insert(&vault, kind, tier, text);
            let loops = reply_text(&say(&mut session, "/loops"));
            assert_eq!(loops.contains(&id.to_string()), kind == OPEN, "{loops}");
            let brief = reply_text(&say(&mut session, "/brief"));
            assert_eq!(brief.starts_with("Brief:\n- "), kind == OPEN, "{brief}");
            assert!(!format!("{loops}{brief}").contains("hunter2"));
            if kind == OPEN {
                let (_, shown, _) = asked(&say(&mut session, &format!("/done {id}")));
                assert!(shown.ends_with(expected), "{shown}");
            }
            let ask = asked(&say(&mut session, &format!("/forget {id}")));
            assert!(ask.1.ends_with(&format!(" UTC] {expected}")), "{}", ask.1);
            assert_eq!(decide(&mut session, ask), format!("Deleted (id {id})."));
            assert_eq!(vault.get_record(&id), Ok(None));
        }
        assert!(!audit.lines().join("\n").contains("hunter2"));

        // A long note is cut, and fits however it is escaped.
        for text in ["\u{1f600} ", "\u{202e} ", "word "].map(|c| c.repeat(3000)) {
            for text in [owner(&text), peer(&text)] {
                let id = insert(&vault, RecordKind::Memory, DataTier::T2Private, text);
                let (_, shown, _) = asked(&say(&mut session, &format!("/forget {id}")));
                assert!(shown.len() > 500 && shown.contains("..."), "{shown}");
            }
        }
    }

    /// Fails once it is told to.
    struct Breakable(std::sync::Arc<std::sync::atomic::AtomicBool>);

    impl fae_gate::AuditSink for Breakable {
        fn append_line(&mut self, _: &[u8]) -> Result<(), GateError> {
            if self.0.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(GateError::AuditIo("disk full".to_owned()));
            }
            Ok(())
        }
    }

    #[test]
    fn nothing_is_deleted_or_closed_if_it_cannot_be_audited_first() {
        let dir = TempDir::new("no-audit");
        let (session, _, vault) = asking_session(&dir);
        let broken = std::sync::Arc::default();
        let audit = AuditLog::new(Box::new(Breakable(std::sync::Arc::clone(&broken))));
        let mut session = Session {
            gate: Gate::open(audit, Box::new(ManualClock::new(1, 0))).expect("gate"),
            ..session
        };
        let text = owner("tea");
        let id = insert(&vault, OPEN, DataTier::T2Private, text);
        for command in ["/forget", "/done", "/cancel"] {
            let ask = asked(&say(&mut session, &format!("{command} {id}")));
            broken.store(true, std::sync::atomic::Ordering::Relaxed);
            let reply = decide(&mut session, ask);
            broken.store(false, std::sync::atomic::Ordering::Relaxed);
            assert!(reply.contains("disk full"), "{reply}");
            assert_eq!(
                reply.starts_with("Nothing was deleted: "),
                command == "/forget"
            );
            let record = vault.get_record(&id).expect("vault").expect("still there");
            assert_eq!((record.kind, record.revision), (OPEN, 1));
        }
    }

    #[test]
    fn only_what_belongs_to_the_notes_can_be_deleted() {
        let dir = TempDir::new("other-compartment");
        let (mut session, _, vault) = asking_session(&dir);
        let id = RecordId::random().expect("id");
        vault
            .insert_record(NewRecord {
                id,
                kind: OPEN,
                label: Label {
                    tier: DataTier::T2Private,
                    compartment: Compartment::parse("dm").expect("valid"),
                },
                text: owner("tea"),
                now_ms: 1,
            })
            .expect("insert");
        for command in ["/forget", "/done", "/cancel"] {
            let reply = reply_text(&say(&mut session, &format!("{command} {id}")));
            assert!(
                reply.starts_with("There is no note or open loop"),
                "{reply}"
            );
        }
    }

    fn pasted(session: &mut Session<MockTransport>, text: &str) -> Vec<Output> {
        session.handle_input(Input::Pasted {
            text: BoundedText::new(text).expect("fits"),
        })
    }

    #[test]
    fn pasted_input_is_a_framed_turn_that_runs_no_command() {
        let dir = TempDir::new("pasted");
        let (mut session, audit, vault) = asking_session(&dir);
        let framed = |outs: &[Output]| {
            let status = |state| Output::Status { state };
            outs.first() == Some(&status(State::Thinking))
                && outs.last() == Some(&status(State::Ready))
        };
        let peer = AgentId::from_bytes([0x42; 32]);
        for command in [
            "/remember tea",
            "  /remember tea",
            "\n/remember tea",
            "/recall tea",
            &format!("/send {peer} hello"),
        ] {
            let outs = pasted(&mut session, command);
            assert!(framed(&outs), "{outs:?}");
            assert_eq!(reply_text(&outs), PASTED_COMMAND);
            assert!(session.open_asks.is_empty());
        }
        // Without a butler, plain language has nobody to read it.
        let outs = pasted(&mut session, "tea");
        assert!(framed(&outs), "{outs:?}");
        assert_eq!(
            reply_text(&outs),
            reply_text(&[session.supported_commands()])
        );
        assert_eq!((saved(&vault), audit.lines().len()), (0, 0));

        // Like anything else that is said, a paste drops a note that waits.
        let (ask_id, ..) = asked(&say(&mut session, "/remember tea"));
        let outs = pasted(&mut session, "/remember tea");
        assert!(framed(&outs), "{outs:?}");
        assert!(outs.contains(&Output::Retract { ask_id }), "{outs:?}");

        session.handle_input(Input::Stop {});
        assert_eq!(
            pasted(&mut session, "tea"),
            [Output::Status {
                state: State::Stopped
            }]
        );
    }

    /// Stored before the scanner could tell, so filed as an ordinary note.
    #[test]
    fn a_misfiled_credential_stays_hidden() {
        let dir = TempDir::new("misfiled");
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let (session, _) = new_mock_session();
        let mut session = session.with_vault(Some(vault.clone()));
        for (text, kind) in [
            ("tea: my password\u{1}is hunter2", RecordKind::Memory),
            (
                "tea: my password\u{1}is hunter2",
                RecordKind::OpenLoop(LoopStatus::Open),
            ),
            ("buy tea", RecordKind::OpenLoop(LoopStatus::Open)),
        ] {
            vault
                .insert_record(NewRecord {
                    id: RecordId::random().expect("id"),
                    kind,
                    label: Label {
                        tier: DataTier::T2Private,
                        compartment: notes_compartment().expect("valid"),
                    },
                    text: NewText::Owner(session.input_cap.admit(text.to_owned())),
                    now_ms: 1,
                })
                .expect("insert");
        }
        let origin = Origin::OwnerTyped;
        for (reply, hidden) in [
            (reply_text(&say(&mut session, "/recall tea")), 2),
            (reply_text(&say(&mut session, "/brief")), 1),
            (reply_text(&session.open_loops(&origin)), 1),
        ] {
            assert!(!reply.contains("hunter2"), "{reply}");
            assert_eq!(reply.matches("(hidden: ").count(), hidden, "{reply}");
            assert!(reply.contains("buy tea"), "{reply}");
        }
    }

    /// Who sends the envelopes in these tests.
    const EVE: AgentId = AgentId::from_bytes([8; 32]);

    fn eves_key() -> ed25519_dalek::SigningKey {
        ed25519_dalek::SigningKey::from_bytes(&[9; 32])
    }

    fn eve_is_known() -> Peers {
        let mut peers = Peers::default();
        peers.keys.insert(EVE, eves_key().verifying_key());
        peers
    }

    /// The JSON of an envelope signed by [`EVE`].
    fn sealed(envelope_id: &str, body: &str) -> Vec<u8> {
        let envelope = fae_gate::PeerEnvelope::sign(
            &eves_key(),
            envelope_id.to_owned(),
            EVE,
            EnvelopeKind::DirectMessage,
            body.to_owned(),
        );
        serde_json::to_vec(&envelope).expect("json")
    }

    fn sealed_dm(envelope_id: &str, body: &str) -> Vec<u8> {
        [fae_x0x::ENVELOPE_DM_PREFIX, &sealed(envelope_id, body)].concat()
    }

    /// What `x0xd` sends for stored DMs from [`EVE`], each with the first byte of its id.
    fn stored(dms: &[(u8, &[u8])]) -> String {
        use base64::engine::general_purpose::STANDARD as BASE64;
        use base64::Engine as _;
        let events: String = dms
            .iter()
            .map(|(id, payload)| {
                format!(
                    "event: history_direct_message\ndata: {{\"sender\":\"{EVE}\",\"verified\":true,\"payload\":\"{}\",\"msg_id\":\"{id:02x}{:062}\"}}\n\n",
                    BASE64.encode(payload),
                    0
                )
            })
            .collect();
        events + "event: live\ndata: {}\n\n"
    }

    /// One text DM and one signed envelope, both with ids, and the peers to open it.
    fn inbox_with_an_envelope(transport: &MockTransport) -> Peers {
        transport.set_sse_payload(stored(&[
            (1, b"plain hi"),
            (2, &sealed_dm("env-1", "sealed hi")),
        ]));
        eve_is_known()
    }

    const ALREADY: &str = "was already received";

    /// How often `event` is in the audit log.
    fn audited(audit: &InMemoryAuditHandle, event: &str) -> usize {
        audit.lines().iter().filter(|l| l.contains(event)).count()
    }

    #[test]
    fn a_dm_is_known_by_its_id_and_not_by_its_content() {
        let (session, transport, audit) = new_audited_session();
        let mut session = session.with_peers(eve_is_known());
        let envelope = sealed_dm("env-1", "sealed hi");
        let mut inbox = |dms: &[(u8, &[u8])]| {
            transport.set_sse_payload(stored(dms));
            let brief = reply_text(&say(&mut session, "/brief"));
            let inbox = reply_text(&say(&mut session, "/inbox"));
            assert_eq!(session.confirm_shown(), []);
            (brief, inbox)
        };

        // The same signed DM again, in one batch and in the next: read once, no replay.
        for fresh in [true, false] {
            let (brief, shown) = inbox(&[(1, b"hi"), (2, &envelope), (2, &envelope)]);
            assert_eq!(brief.contains(": hi"), fresh, "{brief}");
            assert_eq!(shown.contains("sealed hi"), fresh, "{shown}");
            assert_eq!(audited(&audit, "envelope_accepted"), 1);
            assert_eq!(audited(&audit, "replayed_envelope"), 0);
        }

        // The same content, signed again: a new message, and a replay of the envelope.
        for unread in [true, false] {
            let (brief, shown) = inbox(&[(1, b"hi"), (3, b"hi"), (4, &envelope)]);
            assert_eq!(
                brief.matches(": hi").count(),
                usize::from(unread),
                "{brief}"
            );
            assert!(shown.contains(ALREADY), "{shown}");
            assert!(!shown.contains("sealed hi"), "{shown}");
            assert_eq!(audited(&audit, "replayed_envelope"), 1);
        }
        assert_eq!(audited(&audit, "envelope_accepted"), 1);
    }

    /// DMs 1 and 2 were read by an earlier process, which accepted `env-old` in DM 2. DM 3
    /// repeats `env-old`, and DM 4 is new. Returns a session that has seen none of it.
    fn after_a_restart(dir: &TempDir) -> (Session<MockTransport>, InMemoryAuditHandle, Vault) {
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let (old, new) = (sealed_dm("env-old", "old"), sealed_dm("env-new", "new"));
        let start = |dms: &[(u8, &[u8])]| {
            let (audit, handle) = AuditLog::in_memory();
            let audit = audit.with_replay_store(Box::new(vault.replay_store()));
            let gate = Gate::open(audit, Box::new(ManualClock::new(1, 0))).expect("gate");
            let transport = MockTransport::new();
            transport.set_sse_payload(stored(dms));
            let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
            let session = Session::new(gate, X0xClient::new(transport), cap)
                .with_vault(Some(vault.clone()))
                .with_peers(eve_is_known());
            (session, handle)
        };
        let before: [(u8, &[u8]); 2] = [(1, b"hi"), (2, &old)];
        let (mut session, _) = start(&before);
        say(&mut session, "/inbox");
        assert_eq!(session.confirm_shown(), []);
        let (session, audit) = start(&[before[0], before[1], (3, &old), (4, &new)]);
        (session, audit, vault)
    }

    /// `/inbox`, if the vault answers `error` when asked what was read.
    fn inbox_without_read_list(session: &mut Session<MockTransport>, error: VaultError) -> String {
        let drain = session.fetch_inbox().expect("inbox");
        let state = ReadState {
            known: session.read.iter().copied().collect(),
            error: Some(error),
        };
        reply_text(&session.show_inbox(drain, &state, None))
    }

    fn dm_id(first: u8) -> [u8; 32] {
        let mut id = [0; 32];
        id[0] = first;
        id
    }

    #[test]
    fn an_unreadable_read_list_records_no_false_replays_and_loses_nothing() {
        let dir = TempDir::new("read-list-busy");
        let (mut session, audit, vault) = after_a_restart(&dir);
        let busy = || VaultError::Storage("busy".to_owned());

        for accepted_before in [false, true] {
            let inbox = inbox_without_read_list(&mut session, busy());
            assert!(
                inbox.starts_with("Could not load which messages"),
                "{inbox}"
            );
            assert_eq!(inbox.contains("]: new"), !accepted_before, "{inbox}");
            assert!(!inbox.contains("]: old"), "{inbox}");
            // One more once the new one has been accepted.
            let refused = 2 + usize::from(accepted_before);
            assert_eq!(inbox.matches(ALREADY).count(), refused, "{inbox}");
            // DMs 2 and 3 were not judged, so they are not recorded as read.
            // Neither are DMs 1 and 4 again, which the session knows by then.
            let recorded = if accepted_before {
                vec![]
            } else {
                vec![dm_id(1), dm_id(4)]
            };
            assert_eq!(session.shown, Some(recorded));
            assert_eq!(session.confirm_shown(), []);
            assert_eq!(audited(&audit, "envelope_accepted"), 1);
            assert_eq!(audited(&audit, "envelope_rejected"), 0);
        }
        let ids = [1, 2, 3, 4].map(dm_id);
        let read = vault.read_dms(&ids).expect("read list");
        assert_eq!(read, HashSet::from([ids[0], ids[1], ids[3]]));

        // Once the list loads, only the real replay is recorded, and only once.
        for _ in 0..2 {
            let inbox = reply_text(&say(&mut session, "/inbox"));
            assert_eq!(inbox.matches(ALREADY).count(), 3, "{inbox}");
            assert_eq!(session.confirm_shown(), []);
            assert_eq!(audited(&audit, "replayed_envelope"), 1);
            assert_eq!(audited(&audit, "envelope_accepted"), 1);
        }
        assert_eq!(vault.read_dms(&ids).expect("read list").len(), 4);
    }

    #[test]
    fn a_damaged_read_list_is_replaced_without_false_replays() {
        for error in [VaultError::WrongKeyOrCorrupt, VaultError::Corrupt("list")] {
            let dir = TempDir::new("read-list-damaged");
            let (mut session, audit, vault) = after_a_restart(&dir);
            let inbox = inbox_without_read_list(&mut session, error);
            assert!(
                inbox.starts_with("Could not load which messages"),
                "{inbox}"
            );
            assert!(inbox.contains("]: new"), "{inbox}");
            // All of them are marked as read, or the list would never be replaced.
            assert_eq!(session.confirm_shown(), []);
            let ids = [1, 2, 3, 4].map(dm_id);
            assert_eq!(vault.read_dms(&ids).expect("read list").len(), 4);
            say(&mut session, "/inbox");
            assert_eq!(audited(&audit, "envelope_accepted"), 1);
            assert_eq!(audited(&audit, "envelope_rejected"), 0);
        }
    }

    #[test]
    fn a_forgery_is_audited_even_if_the_read_list_cannot_be_loaded() {
        let (session, transport, audit) = new_audited_session();
        let mut session = session.with_peers(eve_is_known());
        let forged = String::from_utf8(sealed_dm("env-1", "BODY")).expect("utf8");
        transport.set_sse_payload(stored(&[(1, forged.replace("BODY", "BODy").as_bytes())]));
        let inbox = inbox_without_read_list(&mut session, VaultError::Poisoned);
        assert!(inbox.contains("rejected: invalid Ed25519"), "{inbox}");
        assert_eq!(audited(&audit, "invalid_signature"), 1);
    }

    #[test]
    fn older_messages_count_as_unread_if_the_read_list_cannot_be_loaded() {
        let dir = TempDir::new("read-list-evicted");
        let (session, transport) = new_mock_session();
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let mut session = session.with_vault(Some(vault));
        // Read in two rounds, because one shows at most 100. Then the first 20 are left out.
        let dms: Vec<(u8, &[u8])> = (0..120).map(|i| (i, &b"hi"[..])).collect();
        for seen in [&dms[..60], &dms[..]] {
            transport.set_sse_payload(stored(seen));
            say(&mut session, "/inbox");
            assert_eq!(session.confirm_shown(), []);
        }
        let brief = reply_text(&say(&mut session, "/brief"));
        assert_eq!(brief, "Nothing needs your attention.");

        let drain = session.fetch_inbox().expect("inbox");
        let mut state = session.read_among(&drain);
        assert_eq!(state.unread_evicted(&drain), 0);
        // Even though this session has seen them all.
        state.error = Some(VaultError::Poisoned);
        assert_eq!(state.unread_evicted(&drain), 20);
        let inbox = inbox_without_read_list(&mut session, VaultError::Poisoned);
        assert!(
            inbox.contains("incomplete: 20 older received message(s)"),
            "{inbox}"
        );
    }

    #[test]
    fn without_a_vault_read_messages_are_known_for_the_session() {
        let (session, transport) = new_mock_session();
        let mut session = session.with_peers(inbox_with_an_envelope(&transport));
        let unread = reply_text(&say(&mut session, "/brief"));
        assert!(unread.contains("plain hi"), "{unread}");
        assert!(unread.contains("1 unread signed envelope(s)"), "{unread}");
        let inbox = reply_text(&say(&mut session, "/inbox"));
        assert!(inbox.contains("sealed hi"), "{inbox}");
        // Not read until the caller says that it was written out.
        assert_eq!(reply_text(&say(&mut session, "/brief")), unread);
        assert_eq!(session.confirm_shown(), []);
        assert_eq!(
            reply_text(&say(&mut session, "/brief")),
            "Nothing needs your attention."
        );
    }

    #[test]
    fn read_state_is_recorded_before_envelopes_and_failures_are_retried() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        /// Fails while `broken`, and checks what is known by the time it is called.
        struct Store {
            vault: Vault,
            dms: Vec<[u8; 32]>,
            broken: Arc<AtomicBool>,
        }
        impl fae_gate::ReplayStore for Store {
            fn check(
                &self,
                sender: &AgentId,
                id: &str,
                reserved: Reserved,
            ) -> Result<ReplayVerdict, GateError> {
                self.vault.replay_store().check(sender, id, reserved)
            }
            fn record(&self, sender: &AgentId, id: &str) -> Result<(), GateError> {
                let read = self.vault.read_dms(&self.dms).expect("read state");
                assert_eq!(read.len(), 2, "DMs first");
                if self.broken.load(Ordering::SeqCst) {
                    return Err(GateError::ReplayStoreFailed("busy".to_owned()));
                }
                self.vault.replay_store().record(sender, id)
            }
        }
        let dir = TempDir::new("confirm-order");
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let broken = Arc::new(AtomicBool::new(true));
        let start = || {
            let transport = MockTransport::new();
            let peers = inbox_with_an_envelope(&transport);
            let client = X0xClient::new(transport);
            let mut stream = client.dm_events_backfill(INBOX_BACKFILL).expect("inbox");
            let dms = stream.collect_bounded(INBOX_LIMIT, INBOX_DEADLINE).dms;
            let (audit, handle) = AuditLog::in_memory();
            let audit = audit.with_replay_store(Box::new(Store {
                vault: vault.clone(),
                dms: dms.iter().filter_map(|dm| dm.msg_id).collect(),
                broken: Arc::clone(&broken),
            }));
            let gate = Gate::open(audit, Box::new(ManualClock::new(1, 0))).expect("gate");
            let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
            let session = Session::new(gate, client, cap)
                .with_vault(Some(vault.clone()))
                .with_peers(peers);
            (session, handle)
        };

        // Stopped after recording only that the DMs were read.
        let (mut session, _) = start();
        say(&mut session, "/inbox");
        let warning = reply_text(&session.confirm_shown());
        assert!(warning.contains("could not record"), "{warning}");
        drop(session);

        // The envelope is shown again, and is not taken for a replay.
        let (mut session, audit) = start();
        let inbox = reply_text(&say(&mut session, "/inbox"));
        assert!(inbox.contains("sealed hi"), "{inbox}");
        let lines = audit.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("envelope_accepted"), "{lines:?}");

        // A failure is retried without another `/inbox`.
        assert_eq!(session.confirm_shown().len(), 1);
        broken.store(false, Ordering::SeqCst);
        assert_eq!(session.confirm_shown(), []);
        assert!(session.shown.is_none());
        let inbox = reply_text(&say(&mut start().0, "/inbox"));
        assert!(!inbox.contains("sealed hi"), "{inbox}");
    }

    #[test]
    fn only_the_newest_read_messages_are_remembered() {
        let id = |n: usize| {
            let mut id = [0; 32];
            id[..8].copy_from_slice(&n.to_le_bytes());
            id
        };
        let mut known = Vec::new();
        remember_dms(&mut known, &[id(0), id(1), id(0)]);
        assert_eq!(known, [id(0), id(1)]);
        let more: Vec<_> = (1..=MAX_READ_DMS).map(id).collect();
        remember_dms(&mut known, &more);
        assert_eq!(known, more);
    }

    #[test]
    fn nothing_counts_as_received_unless_all_of_it_was_written_out() {
        /// Takes `room` bytes, then fails like a closed pipe.
        struct Closing {
            room: usize,
        }
        impl Write for Closing {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.room == 0 {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                let n = buf.len().min(self.room);
                self.room -= n;
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let dir = TempDir::new("closed-pipe");
        let key = VaultKey::generate_to_file(&dir.0.join("key")).expect("key");
        let vault = Vault::create(&dir.0.join("vault"), &key).expect("vault");
        let run = |room: usize| {
            let audit = AuditLog::in_memory()
                .0
                .with_replay_store(Box::new(vault.replay_store()));
            let gate = Gate::open(audit, Box::new(ManualClock::new(1, 0))).expect("gate");
            let transport = MockTransport::new();
            let peers = inbox_with_an_envelope(&transport);
            let cap = OwnerInputCap::from_local_stdin(&std::io::stdin().lock());
            let mut session = Session::new(gate, X0xClient::new(transport.clone()), cap)
                .with_vault(Some(vault.clone()))
                .with_peers(peers);
            let input = r#"{"type":"say","via":"typed","text":"/inbox"}"#;
            let result = session.run_jsonl(&mut Cursor::new(input), &mut Closing { room });
            let dms = session.fetch_inbox().expect("inbox").dms;
            let ids: Vec<_> = dms.iter().filter_map(|dm| dm.msg_id).collect();
            assert_eq!(ids.len(), 2);
            let verdict = vault
                .replay_store()
                .check(&AgentId::from_bytes([8; 32]), "env-1", Reserved::default())
                .expect("check");
            let read = vault.read_dms(&ids).expect("read state").len();
            (result.is_ok(), verdict, read)
        };
        // Up to the last byte of the reply.
        for room in [60, 200, 321] {
            assert_eq!(run(room), (false, ReplayVerdict::Fresh, 0), "{room}");
        }
        assert_eq!(run(usize::MAX), (true, ReplayVerdict::Replayed, 2));
    }

    #[test]
    fn new_commands_explain_missing_vault_and_arguments() {
        let (mut session, transport) = new_mock_session();
        for command in ["/remember x", "/recall x", "/loop x", "/loops"] {
            assert_eq!(reply_text(&say(&mut session, command)), NO_VAULT);
        }
        for command in ["/done x", "/cancel x", "/forget x"] {
            assert!(reply_text(&say(&mut session, command)).starts_with(NO_VAULT));
        }
        for command in [
            "/remember",
            "/recall ",
            "/receipt",
            "/send",
            "/send ",
            "/loop",
            "/done",
            "/cancel ",
            "/forget",
        ] {
            let reply = reply_text(&say(&mut session, command));
            assert!(reply.starts_with("Usage: "), "{command}: {reply}");
        }
        for (command, unknown) in [
            ("/receipt fae-unknown", "No recorded recipient"),
            ("/receipt fae-1 nothex", UNKNOWN_PEER),
            ("/receipt a b c", UNKNOWN_PEER),
            ("/inbox nobody", UNKNOWN_PEER),
            ("/send nobody hi", UNKNOWN_RECIPIENT),
        ] {
            let reply = reply_text(&say(&mut session, command));
            assert!(reply.starts_with(unknown), "{command}: {reply}");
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
    fn butler_and_peer_flags_are_optional_and_validated() {
        let parse = |extra: &[&str]| parse_args(["--transport", "mock"].iter().chain(extra), true);
        let cfg = parse(&[]).expect("optional");
        assert_eq!((cfg.butler_url, cfg.pinned_keys), (None, None));
        let cfg = parse(&[
            "--butler-url",
            "http://127.0.0.1:1234",
            "--pinned-keys",
            "p",
        ])
        .expect("valid");
        assert!(cfg.butler_url.is_some());
        assert_eq!(cfg.pinned_keys, Some("p".into()));
        for bad in [
            &["--butler-url"][..],
            &["--pinned-keys"],
            &["--butler-url", "http://localhost:1234"],
            &["--butler-url", "http://127.0.0.1:12700"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn long_bodies_are_split_into_labelled_replies_without_loss() {
        for body in ["", "short", &"é".repeat(9000)] {
            let texts = labelled_lines("[first]: ", "[more]: ", body);
            // None of them is too long for a reply of its own.
            assert!(texts.iter().all(|t| t.len() <= MAX_REPLY_BYTES));
            let joined: String = texts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let label = if i == 0 { "[first]: " } else { "[more]: " };
                    t.strip_prefix(label).expect("label")
                })
                .collect();
            assert_eq!(joined, body);
        }
    }

    #[test]
    fn brief_reports_what_it_could_not_check() {
        let peer = AgentId::from_bytes([0x42; 32]).to_hex();
        let (mut session, transport) = new_mock_session();
        assert_eq!(
            reply_text(&say(&mut session, "/brief")),
            "Nothing needs your attention."
        );
        let live = "event: live\ndata: {}\n\n";
        let large = format!("data: {}\n\n", "x".repeat(fae_x0x::MAX_SSE_EVENT_BYTES));
        for (events, problem) in [
            (
                String::new(),
                "The list of messages is incomplete, because x0xd closed",
            ),
            (large + live, "1 event(s) from x0xd were too large to read"),
        ] {
            transport.set_sse_payload(events);
            for command in ["/brief", "/inbox"] {
                let reply = reply_text(&say(&mut session, command));
                assert!(reply.starts_with(problem), "{reply}");
                let rest: Vec<_> = reply.lines().skip(1).collect();
                let expected: &[&str] = match command {
                    "/inbox" => &["No unread messages among those that Fae could look at."],
                    _ => &[],
                };
                assert_eq!(rest, expected, "{reply}");
            }
        }
        say(&mut session, &format!("/send {peer} hello"));
        let reply = reply_text(&say(&mut session, "/brief"));
        assert!(
            reply.starts_with("Brief:\n- 1 confirmation(s) waiting for you\n1 event(s) from"),
            "{reply}"
        );
    }

    #[test]
    fn times_are_utc_and_only_shown_if_they_can_be_right() {
        for (ms, shown) in [
            (1_582_934_399_999, Some("2020-02-28 23:59 UTC")),
            (1_582_934_400_000, Some("2020-02-29 00:00 UTC")),
            (1_735_689_599_000, Some("2024-12-31 23:59 UTC")),
            (1_735_689_600_000, Some("2025-01-01 00:00 UTC")),
            (1_798_207_380_000, Some("2026-12-25 14:03 UTC")),
            (4_102_444_799_999, Some("2099-12-31 23:59 UTC")),
            // Seconds, not milliseconds.
            (1_798_207_380, None),
            (0, None),
            (4_102_444_800_000, None),
            (u64::MAX, None),
        ] {
            assert_eq!(utc_minute(ms).as_deref(), shown, "{ms}");
        }
    }

    #[test]
    fn jsonl_mode_requires_explicit_transport() {
        assert!(parse_args(["--jsonl"], true).is_err());
        let cfg = parse_args(["--jsonl", "--transport", "mock"], false).expect("valid");
        assert!(cfg.jsonl);
        assert!(!cfg.confirm_notes);
        assert_eq!(cfg.transport, TransportKind::Mock);
        let asking = ["--jsonl", "--confirm-notes", "--transport", "mock"];
        assert!(parse_args(asking, false).expect("valid").confirm_notes);
        let err = parse_args(&asking[1..], true).unwrap_err();
        assert!(err.contains("requires --jsonl"), "{err}");
    }

    #[test]
    fn live_is_explicit_except_at_a_bare_terminal_and_excludes_paths() {
        let live = |args: &[&str], terminal| parse_args(args, terminal).map(|c| c.live);
        for args in [
            &["--live"][..],
            &["--jsonl", "--live"],
            &["--jsonl", "--confirm-notes", "--live"],
            &["--live", "--butler-url", "http://127.0.0.1:1234"],
        ] {
            assert_eq!(live(args, false), Ok(true), "{args:?}");
        }
        assert_eq!(live(&[], true), Ok(true));
        assert_eq!(
            live(&["--butler-url", "http://127.0.0.1:1"], true),
            Ok(true)
        );
        assert_eq!(live(&["--audit", "a.jsonl"], true), Ok(false));
        assert_eq!(live(&["--transport", "mock"], true), Ok(false));
        for args in [&[][..], &["--jsonl"], &["--jsonl", "--confirm-notes"]] {
            let err = live(args, false).unwrap_err();
            assert!(err.contains("requires --live"), "{args:?}: {err}");
        }
        assert!(live(&["--jsonl"], true).is_err());
        for other in [
            &["--transport", "x0x"][..],
            &["--transport", "mock"],
            &["--api", "127.0.0.1:12700"],
            &["--token-file", "t"],
            &["--audit", "a"],
            &["--vault", "v"],
            &["--vault-key-file", "k"],
            &["--init-vault"],
            &["--pinned-keys", "p"],
        ] {
            for args in [[&["--live"], other].concat(), [other, &["--live"]].concat()] {
                let err = live(&args, true).unwrap_err();
                assert!(err.contains(other[0]) && !err.contains('\n'), "{err}");
            }
        }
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
            &["--transport", "x0x"][..],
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
