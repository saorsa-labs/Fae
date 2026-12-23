# x0x-Fae

Pure-Rust, security-first local assistant workspace for [`saorsa-labs/x0x`](https://github.com/saorsa-labs/x0x).

PR 1 establishes the text-only security foundation with zero ASR/TTS, zero Python runtime, zero C/native build scripts, and `#![forbid(unsafe_code)]` across every crate.

## Workspace Crates

| Crate | Responsibility |
| --- | --- |
| `crates/fae-membrane` | Non-linear `DataTier` egress lattice, `RecipientSet`, `Compartment`, compile-time `UntrustedText` / `OwnerText` / `TrustedPrompt` taint barrier, 13 ReDoS-safe secret detection & redaction rules, and bounded RAM `ObserverLedger`. |
| `crates/fae-gate` | Exhaustive `Origin × Effect × Taint` matrix, single-use Ed25519-signed `ActionCapsule`, sealed `CapsuleVerifier` (`Ed25519Verifier` only), private single-use `AuthorisedAction`, fail-closed `0600` JSONL `AuditLog`, and 64 KiB `gate_envelope` ingress verifier. |
| `crates/fae-x0x` | Loopback-only (`127.0.0.0/8` or `::1`, IP literal only) pure-Rust HTTP/1.1 `x0xd` client with closed route allowlist (`/health`, `/status`, `/agent`, `/direct/events`, `/direct/receipt`, `/direct/send`), zeroized `ApiToken`, opaque `SealedEnvelope`, and `AuthorisedAction`-bound `send_dm`. |
| `crates/fae-io-v1` | UI-free NDJSON wire protocol (`Input` / `Output`) with `BoundedText<N>`, `deny_unknown_fields`, domain-separated `shown_sha256`, and reserved speech extension points (`Via::Speech`, `State::Listening`, `State::Speaking`). |
| `crates/fae-cli` | Text-only interactive REPL and `--jsonl` headless binary (`fae`) wiring `fae-io-v1 -> fae-gate -> fae-membrane -> fae-x0x`. |

## Quickstart

Interactive REPL against a mock transport:

```bash
cargo run -p fae-cli -- --transport mock
```

Headless JSONL protocol mode (explicit `--transport` required):

```bash
cargo run -p fae-cli -- --jsonl --transport mock
```

Supported PR 1 commands:

- `/status` — inspect `x0xd` health and status
- `/inbox` — read verified inbound direct messages (rendered as escaped `UntrustedText`)
- `/send <64-hex-agent-id> <text>` — propose a DM, review the escaped confirmation prompt and `shown_sha256`, then approve or decline

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
