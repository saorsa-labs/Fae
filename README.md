# x0x-Fae

Pure-Rust, security-first local assistant workspace for [`saorsa-labs/x0x`](https://github.com/saorsa-labs/x0x).

The workspace is a text-only security foundation with zero ASR/TTS, zero Python runtime, zero C/native build scripts, and `#![forbid(unsafe_code)]` across every crate.

## Workspace Crates

| Crate | Responsibility |
| --- | --- |
| `crates/fae-membrane` | Non-linear `DataTier` egress lattice, `RecipientSet`, `Compartment`, compile-time `UntrustedText` / `OwnerText` / `TrustedPrompt` taint barrier, 14 ReDoS-safe secret detection & redaction rules, and bounded RAM `ObserverLedger`. |
| `crates/fae-gate` | Exhaustive `Origin × Effect × Taint` matrix, single-use Ed25519-signed `ActionCapsule`, sealed `CapsuleVerifier` (`Ed25519Verifier` only), private single-use `AuthorisedAction`, fail-closed `0600` JSONL `AuditLog` with startup reconciliation, 64 KiB `gate_envelope` ingress verifier, and pluggable `ReplayStore`. |
| `crates/fae-vault` | Encrypted local vault (redb + XChaCha20-Poly1305) for memories, open loops, and an offline edit outbox. Taint-preserving loads, compartment-scoped in-RAM search that never returns `T0Secret`, and a durable `ReplayStore`. |
| `crates/fae-x0x` | Loopback-only (`127.0.0.0/8` or `::1`, IP literal only) pure-Rust HTTP/1.1 `x0xd` client with closed route allowlist (`/health`, `/status`, `/agent`, `/direct/events`, `/direct/receipts/{logical_id}`, `/direct/send`), zeroized `ApiToken`, opaque `SealedEnvelope` for DMs that carry a signed envelope, and `AuthorisedAction`-bound `send_dm`. |
| `crates/fae-butler` | Natural-language routing with a small local model: deterministic pre-masker, strict `{"intent","more"}` parser, conservative verb safety net, verbatim span extraction, grounded brief, and `Dossier` type for later escalation. Depends on neither `fae-x0x` nor `fae-vault`, so it can only propose. |
| `crates/fae-io-v1` | UI-free NDJSON wire protocol (`Input` / `Output`) with `BoundedText<N>`, `deny_unknown_fields`, domain-separated `shown_sha256`, and reserved speech extension points (`Via::Speech`, `State::Listening`, `State::Speaking`). |
| `crates/fae-cli` | Text-only interactive REPL and `--jsonl` headless binary (`fae`) wiring `fae-io-v1 -> fae-butler -> fae-gate -> fae-membrane -> fae-vault / fae-x0x`. |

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
- `/inbox` — read verified inbound direct messages (rendered as escaped `UntrustedText`), and open signed envelopes among them
- `/brief` — list what may need you: sends with an unknown outcome, waiting confirmations, open loops, and recent DMs. Works without the butler
- `/send <64-hex-agent-id> <text>` — propose a DM, review the escaped confirmation prompt and `shown_sha256`, then approve or decline. In the REPL, approving means typing `approve` and the code shown in that prompt
- `/receipt <logical_id> [<64-hex-agent-id>]` — look up a delivery receipt. The recipient comes from the audit log unless given. A matching delivered receipt settles an unknown send as committed; a missing or expired one never marks it failed
- `/remember <text>` — store a note in the vault's `notes` compartment. Text that looks like a credential is stored as `T0Secret` and never appears in `/recall`
- `/recall <query>` — search the `notes` compartment. All words must match; text from peers is redacted and marked `[untrusted]`

## Natural language (butler)

Off unless you pass `--butler-url`. Fae never downloads a model or starts a server; run [`llama-server`](https://github.com/ggml-org/llama.cpp) yourself:

```bash
llama-server -m MiniCPM5-2B-Q4_K_M.gguf --host 127.0.0.1 --port PORT \
  -c 4096 -np 1 --jinja --reasoning off --reasoning-budget 0
cargo run -p fae-cli -- --transport x0x --token-file PATH --audit fae.audit.jsonl \
  --vault fae.vault --vault-key-file fae.vault.key \
  --pinned-keys peers.json --butler-url http://127.0.0.1:PORT
```

The URL must be `http://` with a loopback IP address and a port: no host names, TLS, or path. Prompts and rules were validated with `MiniCPM5-2B-Q4_K_M` (Apache-2.0) and a llama.cpp build with llguidance; Fae asks for that model by name but cannot verify what the server loaded.

Commands starting with `/` are never interpreted by the model. `/brief` is the only one that uses it, to order the lines. Anything else can become:

| You type | Result |
| --- | --- |
| `Remember that Ann prefers oolong` | same as `/remember` |
| `What did I tell you about oolong?` | same as `/recall` |
| `Text Ann that I'm running late` | a confirmation, then the same path as `/send` |
| `Was fae-1-0123456789abcdef delivered?` | same as `/receipt`, without asking the model |
| `What needs my attention?` | same as `/brief` |

How it stays safe:

- **The model only picks one of 21 intents.** It never supplies a recipient, message, note, or query. Those are cut verbatim from what you typed.
- **The model alone cannot cause a write.** Your own words must also start with a matching verb, such as "text" or "remember". The one exception runs without the model: a note that looks like a credential is saved locally on your verb alone, and is never shown to the model.
- **Quoted, pasted, forwarded, fenced, tagged and JSON text is masked** before the model classifies the rest. The turn is then tainted: a send is marked `[TAINTED]` in its confirmation, and a note is stored as `[untrusted]`.
- **Sends need a dictated message** ("that…", "saying…", a colon, quotes, or "let Ann know…") and a recipient that is a name from `--pinned-keys` or a 64-hex agent id. Otherwise Fae asks. A message that is only partly quoted, or runs into pasted or other masked text, is refused; put all of it in quotes to send it.
- **Input that looks like it contains a credential is not shown to the model**, also when written in fullwidth letters.
- **A failed or malformed model answer does nothing.** Slash commands keep working.
- **A brief shows Fae's own source lines.** To order them, the model is given your open loops and recent DMs, escaped and with secrets in DMs redacted, but not masked. It can only reorder the lines, and alerts are always shown.

### Pasting into the REPL

A terminal hands over a paste as if you had typed it, so the REPL does not trust input for being there:

- **Every confirmation, also for `/send`, needs a random code** that appears only in its prompt: `approve 3fa91c`. A plain `yes`, a wrong code or any other line declines. Pasted text cannot know the code.
- **Several lines that arrive together are read as one text.** Masking then sees all of it, and it cannot send or save anything. The same goes for the line right after such a paste, and for all plain language when stdin is not a terminal. Slash commands at the start of a paste still run, including `/remember`.

What this cannot recognise is a single line that you paste on its own, or the first line of a two-line paste without a final newline. If it reads `Text Bob that…`, the confirmation is the only check, so read it before you type the code. If it reads `Remember…`, the note is saved without a confirmation.

`--jsonl` is meant for programs and has no such rules: each `say` is one text, and approving takes the `ask_id` and `shown_sha256` of the confirmation.

After changing masks, prompts or the model, re-run the held-out evaluation by hand:

```bash
cargo run -p fae-butler --example eval_tier1 -- CASES.json --url http://127.0.0.1:PORT
```

## Peers and signed envelopes

`--pinned-keys` names the agents you know and the Ed25519 keys that sign their envelopes. `name` and `envelope_key` are optional:

```json
{"schema_version": 1, "peers": [
  {"agent_id": "<64 hex>", "envelope_key": "<64 hex>", "name": "Ann"}
]}
```

The file must be a regular file with no group or other permissions, at most 256 KiB. Unknown fields, duplicate ids or names, and unusable keys stop startup. Envelope keys require `--vault` on the live transport, because replay protection would otherwise end with the process.

A DM whose payload is `fae-envelope/1`, a newline, and `PeerEnvelope` JSON is a signed envelope. `/inbox` opens it only if the sender verified by `x0xd` matches the envelope, the signature matches that sender's pinned key, and its id was never accepted before, including in earlier runs.

- An accepted envelope is shown once, in full except for redacted secrets, and marked untrusted. `/inbox` re-reads the last 100 DMs, so later it appears as already received.
- A rejected envelope is reported without its content, and never shown as a plain DM. Without `--pinned-keys` every envelope is rejected.
- If Fae stops between accepting an envelope and showing it, the envelope is not shown again.
- `x0xd` event lines are capped at 64 KiB, which limits an envelope sent by DM to roughly 48 KiB.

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
cargo +1.88 check --workspace --all-targets --all-features --locked
cargo deny check
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
