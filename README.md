# x0x-Fae

Pure-Rust, security-first local assistant workspace for [`saorsa-labs/x0x`](https://github.com/saorsa-labs/x0x).

The workspace is a text-only security foundation with zero ASR/TTS, zero Python runtime, zero C/native build scripts, and `#![forbid(unsafe_code)]` across every crate.

## Workspace Crates

| Crate | Responsibility |
| --- | --- |
| `crates/fae-membrane` | Non-linear `DataTier` egress lattice, `RecipientSet`, `Compartment`, compile-time `UntrustedText` / `OwnerText` / `TrustedPrompt` taint barrier, 14 ReDoS-safe secret detection & redaction rules, and bounded RAM `ObserverLedger`. |
| `crates/fae-gate` | Exhaustive `Origin × Effect × Taint` matrix, single-use Ed25519-signed `ActionCapsule`, sealed `CapsuleVerifier` (`Ed25519Verifier` only), private single-use `AuthorisedAction`, fail-closed `0600` JSONL `AuditLog` with startup reconciliation, 64 KiB `gate_envelope` ingress verifier, and pluggable `ReplayStore`. |
| `crates/fae-vault` | Encrypted local vault (redb + XChaCha20-Poly1305) for memories, open loops, and an offline edit outbox. Taint-preserving loads, compartment-scoped in-RAM search that never returns `T0Secret`, and a durable `ReplayStore`. |
| `crates/fae-x0x` | Loopback-only (`127.0.0.0/8` or `::1`, IP literal only) pure-Rust HTTP/1.1 `x0xd` client with closed route allowlist (`/health`, `/status`, `/agent`, `/direct/events`, `/direct/receipts/{logical_id}`, `/direct/send`), zeroized `ApiToken`, opaque `SealedEnvelope`, and `AuthorisedAction`-bound `send_dm`. |
| `crates/fae-io-v1` | UI-free NDJSON wire protocol (`Input` / `Output`) with `BoundedText<N>`, `deny_unknown_fields`, domain-separated `shown_sha256`, and reserved speech extension points (`Via::Speech`, `State::Listening`, `State::Speaking`). |
| `crates/fae-cli` | Text-only interactive REPL and `--jsonl` headless binary (`fae`) wiring `fae-io-v1 -> fae-gate -> fae-membrane -> fae-vault / fae-x0x`. |

## Quickstart

Interactive REPL against a mock transport:

```bash
cargo run -p fae-cli -- --transport mock
```

Headless JSONL protocol mode (explicit `--transport` required):

```bash
cargo run -p fae-cli -- --jsonl --transport mock
```

Live `x0xd` daemon (`--audit` is required so every irreversible send leaves a durable trail; `--transport` is also required when stdin is not a terminal):

```bash
cargo run -p fae-cli -- --transport x0x --token-file PATH --audit fae.audit.jsonl
```

With an encrypted vault (`--init-vault` creates the vault and key file if missing, and can be dropped afterwards):

```bash
cargo run -p fae-cli -- --transport x0x --token-file PATH --audit fae.audit.jsonl \
  --vault fae.vault --vault-key-file fae.vault.key --init-vault
```

Supported commands:

- `/status` — inspect `x0xd` health and status
- `/inbox` — read verified inbound direct messages (rendered as escaped `UntrustedText`)
- `/send <64-hex-agent-id> <text>` — propose a DM, review the escaped confirmation prompt and `shown_sha256`, then approve or decline
- `/receipt <logical_id> [<64-hex-agent-id>]` — look up a delivery receipt. The recipient comes from the audit log unless given. A matching delivered receipt settles an unknown send as committed; a missing or expired one never marks it failed
- `/remember <text>` — store a note in the vault's `notes` compartment. Text that looks like a credential is stored as `T0Secret` and never appears in `/recall`
- `/recall <query>` — search the `notes` compartment. All words must match; text from peers is redacted and marked `[untrusted]`

## Vault

- `--vault` and `--vault-key-file` are optional but must be given together. Without them `/remember` and `/recall` are unavailable, and envelope replay protection lasts only as long as the process.
- The key file holds 64 hex characters (optional trailing newline) or exactly 32 raw bytes. Key and vault must be regular files, not symlinks, with no group or other permissions.
- **Back up the key file.** Without it the vault cannot be read, and there is no key rotation yet.
- A missing vault is an error without `--init-vault`: starting a new one would discard replay history.
- The vault file reveals row counts and sizes, but no content, compartment, tier, recipient, or envelope id. Restoring an older copy of the file is not detectable.
- Replay entries are never evicted. New envelopes are refused beyond 16,384 per sender or 262,144 in total.

## Startup reconciliation

With `--audit`, every start replays the log. Sends that were authorised but never settled are reported as unknown, after `Ready` in `--jsonl` mode and before the first prompt otherwise. An interrupted final line is removed and noted in the log; any other damage aborts startup. Use one audit log per running process, because the log itself is not locked.

## Verification

Minimum supported Rust version: 1.88 (required by the locked `sha2` 0.11.3).

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked
cargo deny check
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
