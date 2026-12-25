//! `fae` binary: interactive text-only REPL and `--jsonl` headless protocol mode.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod repl;

use std::io::{self, IsTerminal};
use std::process::ExitCode;

use fae_butler::{Butler, LlamaClient};
use fae_cli::home::{self, Dirs, Discovery};
use fae_cli::runtime::{self, Runtime};
use fae_cli::{parse_args, Session, TransportKind};
use fae_membrane::OwnerInputCap;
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
    let mut config = parse_args(std::env::args().skip(1), io::stdin().is_terminal())?;
    let (discovery, token) = if config.live {
        let (discovery, token) = home::prepare(&mut config, &Dirs::from_env()?)?;
        (Some(discovery), token)
    } else {
        (None, None)
    };
    let runtime = runtime::open(&config)?;
    // Only a client: fae never starts a model server or downloads a model.
    let butler = config
        .butler_url
        .map(|url| Butler::new(LlamaClient::new(url)));

    let mode = if config.jsonl {
        Mode::Jsonl {
            confirm_notes: config.confirm_notes,
        }
    } else {
        Mode::Repl
    };

    match config.transport {
        TransportKind::Mock => {
            let client = X0xClient::new(MockTransport::new());
            drive_session(runtime, client, butler, discovery, mode)
        }
        TransportKind::X0x => {
            let token = match &config.token_file {
                Some(path) => {
                    Some(ApiToken::load_from_file(path).map_err(|e| format!("load token: {e}"))?)
                }
                None => token,
            };
            let client = X0xClient::new(LoopbackHttp::new(config.api, token));
            drive_session(runtime, client, butler, discovery, mode)
        }
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Repl,
    Jsonl { confirm_notes: bool },
}

fn drive_session<T: X0xTransport>(
    runtime: Runtime,
    client: X0xClient<T>,
    butler: Option<Butler>,
    discovery: Option<Discovery>,
    mode: Mode,
) -> Result<(), String> {
    let stdin = io::stdin();
    let mut writer = io::stdout().lock();
    let input_cap = OwnerInputCap::from_local_stdin(&stdin.lock());
    let mut session = Session::new(runtime.gate, client, input_cap)
        .with_vault(runtime.vault)
        .with_peers(runtime.peers)
        .with_butler(butler)
        .with_discovery(discovery)
        .with_reconciliation(runtime.reconciliation);

    if let Mode::Jsonl { confirm_notes } = mode {
        session.set_confirm_notes(confirm_notes);
        return session.run_jsonl(&mut stdin.lock(), &mut writer);
    }

    let terminal = stdin.is_terminal();
    let term = std::env::var("TERM").ok();
    let marks_pastes =
        repl::supports_bracketed_paste(terminal, io::stdout().is_terminal(), term.as_deref());
    // Switched off again when this function returns.
    let _bracketed_paste = marks_pastes
        .then(|| repl::BracketedPaste::enable(io::stdout()))
        .transpose()
        .map_err(|e| e.to_string())?;
    let source = if terminal {
        repl::Stdin::Terminal { marks_pastes }
    } else {
        repl::Stdin::Piped
    };
    repl::run(&mut session, &repl::stdin_lines(), &mut writer, source)
}
