# Fae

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
| `crates/fae-io-v1` | UI-free NDJSON wire protocol (`Input` / `Output`, with pasted text as an input kind of its own) with `BoundedText<N>`, `deny_unknown_fields`, domain-separated `shown_sha256`, and reserved speech extension points (`Via::Speech`, `State::Listening`, `State::Speaking`). |
| `crates/fae-cli` | Text-only interactive REPL and `--jsonl` headless binary (`fae`) wiring `fae-io-v1 -> fae-butler -> fae-gate -> fae-membrane -> fae-vault / fae-x0x`. |

## Quickstart

With [`x0xd`](https://github.com/saorsa-labs/x0x) running on this machine, start Fae at a terminal without any options:

```bash
cargo run -p fae-cli
```

It finds `x0xd` and creates [a folder of its own](#faes-folder). On macOS, the [desktop UI](#desktop-ui-macos) does the same when you open it. Programs have to ask for this with `--live`, so that a script never reaches a live `x0xd` by accident:

```bash
cargo run -p fae-cli -- --jsonl --live
```

Without `x0xd`, against a mock transport:

```bash
cargo run -p fae-cli -- --transport mock
```

Headless JSONL protocol mode (explicit `--live` or `--transport` required):

```bash
cargo run -p fae-cli -- --jsonl --transport mock
```

With files of your choice instead of Fae's folder, name each of them (`--audit` is required so every irreversible send leaves a durable trail; `--transport` is also required when stdin is not a terminal):

```bash
cargo run -p fae-cli -- --transport x0x --token-file PATH --audit fae.audit.jsonl
```

With an encrypted vault (`--init-vault` creates the vault and key file if missing, and can be dropped afterwards):

```bash
cargo run -p fae-cli -- --transport x0x --token-file PATH --audit fae.audit.jsonl \
  --vault fae.vault --vault-key-file fae.vault.key --init-vault
```

Supported commands:

- `/status` — inspect `x0xd` health and status, with your own agent id, which others need to reach you
- `/peers` — list everyone in [your peers file](#peers-and-signed-envelopes) with their whole agent id, and whether an envelope key is pinned for them. If there is nobody, it says how to write the file. Fae never changes it
- `/inbox` — read your unread direct messages in full, newest first, and open signed envelopes among them. A few that you read earlier follow, cut short. See [Reading messages](#reading-messages)
- `/inbox <name|64-hex-agent-id>` — read the recent messages of one peer in full, whether read before or not
- `/brief` — list what may need you: sends with an unknown outcome, waiting confirmations, open loops, and DMs that `/inbox` has not shown yet. Works without the butler
- `/send <name|64-hex-agent-id> <text>` — propose a DM to an agent id, or to a name from [your peers file](#peers-and-signed-envelopes). Review the escaped confirmation prompt and `shown_sha256`, then approve or decline. In the REPL, approving means typing `approve` and the code shown in that prompt
- `/receipt <logical_id> [<name|64-hex-agent-id>]` — look up a delivery receipt. The recipient comes from the audit log unless given. A matching delivered receipt settles an unknown send as committed; a missing or expired one never marks it failed
- `/remember <text>` — store a note in the vault's `notes` compartment. At a terminal, Fae shows the note first and saves it once you type the code in the prompt; `--jsonl` asks only with `--confirm-notes`. Text that [looks like a credential](#credentials) is stored as `T0Secret` and never appears in `/recall`
- `/recall <query>` — search the `notes` compartment. All words must match; text from peers is redacted and marked `[untrusted]`
- `/loop <text>` — save an open loop, something that you still have to follow up. Confirmed, and stored as a secret if need be, just as with `/remember`
- `/loops` — list the open loops with their ids. Of a secret one it shows only the id. Works without the butler
- `/done <id>`, `/cancel <id>` — close an open loop, which then leaves `/loops` and `/brief`. Confirmed like `/remember`. `/recall` still finds it
- `/forget <id>` — delete a note or a loop, open or closed. See [Deleting](#deleting)

An `<id>` is all 32 characters that `/loops` and `/recall` show in brackets, and that saving reports.

### Deleting

`/forget` is final, so unlike saving it **always asks first**, also in `--jsonl` without `--confirm-notes`:

- The confirmation shows the id, when it was saved, and the text, which is cut off if it is very long. Of a secret, or text that [looks like a credential](#credentials), it shows `(secret; not shown)`. It can be deleted all the same.
- In the REPL, approving takes `approve` and the code from the prompt, as for a send. The code alone is not enough. Speech and pasted text can neither ask for it nor approve it.
- If the note has changed since it was shown, or anything else is said before you approve, nothing is deleted.
- The attempt is recorded in the audit log first. If that fails, nothing is deleted. The log holds the id, never the text.
- **It deletes the note from the vault, and not from copies of it**, such as backups. The file may also keep the encrypted bytes until it reuses the space.

## Fae's folder

| | macOS | Linux |
| --- | --- | --- |
| Fae | `~/Library/Application Support/saorsa-fae` | `${XDG_DATA_HOME:-~/.local/share}/saorsa-fae` |
| `x0xd` | `~/Library/Application Support/x0x` | `${XDG_DATA_HOME:-~/.local/share}/x0x` |

`--live`, which is also what `fae` does at a terminal if you give it neither a transport nor a path, uses these. It cannot be combined with `--transport`, `--api`, `--token-file`, `--audit`, `--pinned-keys` or the vault options. In Fae's folder:

| File | |
| --- | --- |
| `vault.redb`, `vault.key` | The [encrypted vault](#encrypted-vault) and its key. Made on the first start |
| `audit.jsonl` | The [audit log](#startup-reconciliation) |
| `peers.json` | Optional: [who you know](#peers-and-signed-envelopes) |
| `config.json` | Optional: the address of a [model server](#natural-language-butler) |

- **Back up `vault.key`, and keep the copy somewhere else.** Without it nobody can read the vault.
- **The key lies beside the vault.** That protects a copy of `vault.redb` alone, such as one in a backup that leaves out the key. It does not protect a copy of the whole folder, nor against programs that run as you.
- The folder must have mode `0700` and the files `0600`, and none may be a symbolic link. Otherwise Fae does not start.
- If `vault.redb` is missing but `vault.key` or `audit.jsonl` is there, Fae does not start either, even if a `setup` folder was left behind. A new vault would forget which messages were already received. Restore it from a backup, or move the folder away to start afresh.
- A first start that was interrupted is finished, or done again, by the next one.
- Only one Fae can use the folder at a time.

### Finding `x0xd`

`x0xd` writes its address to `api.port` and its API token to `api-token`. Fae reads both when it starts, so restart it if they change.

- Without `api.port`, Fae tries `127.0.0.1:12700`. An address that is not a loopback one stops it from starting. So does an `api.port` that group or others can change, because whoever writes it could collect the token, and a token file that others can read.
- If `x0xd` is not running or has no token yet, Fae starts anyway. Notes work, and `/status` says what is wrong. Fae never starts `x0xd` itself.
- **The token gives Fae every right that `x0xd` gives its owner**, although Fae uses only the few routes listed above and asks before it sends. `x0xd` has no narrower token yet.

## Desktop UI (macOS)

[`ui/fae-ui`](ui/fae-ui/README.md) is an optional text-only front end: a menu bar item and a small panel that run `fae --jsonl --confirm-notes --live`. `ui/fae-ui/scripts/bundle.sh` builds it, together with `fae`, as an app that you can open from the Finder. It is a separate package in Blood with an Objective-C shim, outside the Cargo workspace, so what this README says about the workspace does not cover it, and CI does not build it.

## Natural language (butler)

Off until you name a model server; only slash commands work without one. Fae never downloads a model or starts a server; run [`llama-server`](https://github.com/ggml-org/llama.cpp) yourself:

```bash
llama-server -m MiniCPM5-2B-Q4_K_M.gguf --host 127.0.0.1 --port PORT \
  -c 4096 -np 1 --jinja --reasoning off --reasoning-budget 0
```

Then put its address in `config.json` in [Fae's folder](#faes-folder), with mode `0600`, and restart Fae:

```json
{"schema_version": 1, "butler_url": "http://127.0.0.1:PORT"}
```

or pass `--butler-url http://127.0.0.1:PORT`, which works with every transport and takes precedence. Fae does not start if `config.json` is malformed, has unknown fields, or can be read by others.

The URL must be `http://` with a loopback IP address and a port: no host names, TLS, or path. Prompts and rules were validated with `MiniCPM5-2B-Q4_K_M` (Apache-2.0) and a llama.cpp build with llguidance; Fae asks for that model by name but cannot verify what the server loaded.

Commands starting with `/` are never interpreted by the model. `/brief` is the only one that uses it, to order the lines. Anything else can become:

| You type | Result |
| --- | --- |
| `Remember that Ann prefers oolong` | same as `/remember`, with the same confirmation |
| `What did I tell you about oolong?` | same as `/recall` |
| `Text Ann that I'm running late` | a confirmation, then the same path as `/send` |
| `Was fae-1-0123456789abcdef delivered?` | same as `/receipt`, without asking the model |
| `What needs my attention?` | same as `/brief`; if you typed it, the model is not asked what it means |

How it stays safe:

- **The model only picks one of 21 intents.** It never supplies a recipient, message, note, or query. Those are cut verbatim from what you typed.
- **The model alone cannot cause a write.** Your own words must also start with a matching verb, such as "text" or "remember". The one exception runs without the model: a note that looks like a credential is saved locally on your verb alone, after the same confirmation as any note, and is never shown to the model.
- **Quoted, pasted, forwarded, fenced, tagged and JSON text is masked** before the model classifies the rest. The turn is then tainted: a send is marked `[TAINTED]` in its confirmation, and a note is stored as `[untrusted]`.
- **Sends need a dictated message** ("that…", "saying…", a colon, quotes, or "let Ann know…") and a recipient that is a name from [your peers file](#peers-and-signed-envelopes) or a 64-hex agent id. Otherwise Fae asks. A message that is only partly quoted, or runs into pasted or other masked text, is refused; put all of it in quotes to send it.
- **Input that [looks like it contains a credential](#credentials) is not shown to the model.**
- **If your words start a send but the model reads something else, nothing is sent**, and Fae says so. `Let Ann know dinner is at eight`, for example, can be taken for a note. If the model sees no request at all, your verb decides and you get the usual confirmation.
- **A failed or malformed model answer does nothing.** Slash commands keep working.
- **A brief shows Fae's own source lines.** To order them, the model is given your open loops and recent DMs, escaped and with secrets in DMs redacted, but not masked. It can only reorder the lines, and alerts are always shown.

### Pasting into the REPL

At a terminal, the REPL turns on [bracketed paste](https://en.wikipedia.org/wiki/Bracketed-paste), with which most terminals mark what was pasted. Pasted text can then supply words, but not act:

- **A pasted slash command is not run, and pasted plain language cannot send or save anything**, on one line or several. Type the command yourself; pasting its arguments is fine, as in `/send ` followed by a pasted agent id. Right after another paste, Fae shows such a command and asks `run it? [y]`, because pasted text with marks of its own can leave a line that looks the same. Only a typed `y` or `yes` runs it.
- **Sending, saving and deleting always need a random code**, also for slash commands. It appears only in the prompt of that confirmation, and has to be typed, not pasted: `approve 3fa91c` to send or delete, and `3fa91c` or `approve 3fa91c` to save a note or loop, or to close a loop. A plain `yes`, a wrong code, a pasted answer or any other text declines; an empty line does nothing. A note that looks like a credential is not repeated in its confirmation.
- **Several lines that arrive together are read as one pasted text**, so masking sees all of it. The line right after them counts as pasted too, unless the terminal marked the end of the paste and you pressed Enter there. Pressing Enter on an empty line also settles it.
- **A marked paste lasts until its end mark.** If it stalls, Fae says that it is waiting; press Enter to finish it. If you erased the end mark, an empty line gets you a prompt back, but what you enter still counts as pasted until you type the code in that prompt: `end 3fa91c`.

A paste can still look typed:

- Some terminals pass on control characters from the clipboard. A Ctrl-U, Ctrl-W or backspace among them can erase the mark at the start of the paste before Fae sees the line.
- Some terminals do not mark pastes, and with `TERM=dumb` or redirected output Fae does not ask them to. Lines that arrive together are still recognised there, but a single line looks typed. So does the last line of a paste of two, because only one line arrives before you press Enter.

Such a line cannot send, save or delete anything without the code. It can look something up, as `/recall` and `/inbox` do (what `/inbox` shows then counts as read), end the session, or bring up a confirmation. So read what a confirmation shows before you type its code.

When stdin is not a terminal, plain language cannot send or save anything. Slash commands and answers are taken line by line, except that a slash command directly after plain text is part of that text. `/remember` and `/loop` save, and `/done` and `/cancel` close, without a confirmation there. `/send` and `/forget` still need the code, so only a program that reads the prompt can approve them.

Leaving with `/quit` or Ctrl-D turns bracketed paste off again. After Ctrl-C it stays on until your shell resets it, which most shells do at their next prompt.

`--jsonl` is meant for programs, which have to say what was pasted:

- `{"type":"say","via":"typed","text":"…"}` is one text that the owner typed.
- `{"type":"pasted","text":"…"}` is one that the owner may not have written. As at a terminal, it runs no slash command and cannot send, save, delete or approve anything, but it can look things up. A typed command with pasted arguments is a `say`.
- Approving takes a `decide` with the `ask_id` and `shown_sha256` of the confirmation. A `decide` that claims to be pasted is not valid input.
- **Notes are saved without a confirmation unless you pass `--confirm-notes`.** With it, `/remember`, its plain-language form, `/loop`, `/done` and `/cancel` ask first, as `/send` and `/forget` always do, and the note or change is dropped if anything else is said before it is approved. It is a flag and not the default because existing scripts may have nobody to ask. Pass it from any program with a person at it; `fae-ui` always does.

After changing masks, prompts or the model, re-run the held-out evaluation by hand:

```bash
cargo run -p fae-butler --example eval_tier1 -- CASES.json --url http://127.0.0.1:PORT
```

and the smoke test, which drives the real binary against your server and a fake `x0xd`, and prints every turn with its latency:

```bash
FAE_LLAMA_URL=http://127.0.0.1:PORT \
  cargo test -p fae-cli --test live --locked -- --ignored --nocapture
```

It fails at once if `FAE_LLAMA_URL` is not set, or the server has another model file or context size.

## Credentials

Text is scanned for API keys, private keys, seed phrases, passwords and the like before it is stored, sent, or shown to the model. The scan also sees through the usual disguises:

- control, zero-width, bidirectional, private-use and other characters that show nothing or a blank, whether they split a word or stand for a space
- soft hyphens and combining marks, such as a separate accent, inside a word
- unusual spaces, hyphens, colons and equals signs
- terminal (ANSI) escape sequences, such as those for colors, titles and links. The text is scanned both with and without them, and so is text inside them, which a terminal does not show
- fullwidth, mathematical, circled and squared letters and digits, and small capitals
- the Cyrillic, Greek and Armenian letters that look most like Latin ones, Latin `ɑ` and `ɡ`, dotless `ı` and `ȷ`, and single-letter Roman numerals such as `ⅰ`

Other lookalikes, such as superscripts and letters with a built-in accent, are not recognised. `ОТР` written wholly in lookalikes is also the name of a broadcaster. So in text with real Russian or Greek in it, that counts as a one-time code only if a number of at least 5 digits follows, directly or after up to three words:

- The number can be whole or in groups, equal or not: `123456`, `123 456`, `123-456`, `123.456`, `123/456`, `123_456`, `1234 56`.
- After words other than "code" and the like it needs 6 digits, and must be in the same clause.
- Most dates, years, times, phone numbers, IP addresses, prices, ranges, round numbers, and numbers that count something, such as `120 500` before "viewers", are left alone. A code that is written like one of these, such as `12.34.56`, is missed. The other way round, `25-12-24`, `100-150` or `100500` is taken for a code.

What Fae does with such text:

- `/send` refuses such text, and `/remember` and `/loop` store it as a secret.
- In text from peers a plain credential is replaced by a marker. If it was disguised, the whole text is withheld, because cutting out only the visible part could leave the rest.
- A note saved before Fae could recognise its credential stays in the vault until you delete it, but `/recall`, `/loops` and `/brief` show `(hidden: this looks like a credential)` instead.

This is a safety net and not a guarantee: a secret that does not look like one is not recognised.

## Peers and signed envelopes

`peers.json` in [Fae's folder](#faes-folder), or the file given with `--pinned-keys`, names the agents you know and the Ed25519 keys that sign their envelopes. `name` and `envelope_key` are optional:

```json
{"schema_version": 1, "peers": [
  {"agent_id": "<64 hex>", "envelope_key": "<64 hex>", "name": "Ann"}
]}
```

The file must be a regular file with no group or other permissions, at most 256 KiB. Unknown fields, duplicate ids or names, a name that is itself an agent id, and unusable keys stop startup. Envelope keys require `--vault` on the live transport, because replay protection would otherwise end with the process.

A DM whose payload is `fae-envelope/1`, a newline, and `PeerEnvelope` JSON is a signed envelope. `/inbox` opens it only if the sender verified by `x0xd` matches the envelope, the signature matches that sender's pinned key, and its id was never accepted before, including in earlier runs.

- An accepted envelope is shown once, in full except for redacted secrets, and marked untrusted. Later it appears as already received.
- Envelopes are opened oldest first, and only if `/inbox` is about to show them. Of two unread DMs with the same envelope the older counts, and the newer is the replay. If the older one has to wait for the next `/inbox`, the newer waits too. (Only a DM without a `msg_id` is not waited for, because it may never be shown.)
- It counts as received only after it was written out. If Fae is stopped before that is recorded, the next `/inbox` shows it again, and the audit log then has two `envelope_accepted` records for it, but no `replayed_envelope`.
- Opening an envelope is recorded in the audit log before anything is shown. If that fails, it is not shown and can be opened later.
- An envelope that arrives again in a new DM is recorded as `replayed_envelope`. Reading the same DM again is not. If Fae cannot load what you have read, it says so, and records a replay only once it can tell. If that list is damaged, Fae starts a new one, and replays that are already in the inbox are not recorded. Either way they are refused.
- A rejected envelope is reported without its content, and never shown as a plain DM. Without `--pinned-keys` every envelope is rejected.
- An envelope sent by DM is limited to roughly 48 KiB, the most that `x0xd` accepts in a DM.

### Names

A name is only your label for an agent id, and nothing is decided by it:

- `/send` takes a 64-hex agent id, or else the longest name that the text begins with, as whole words and in any case: `/send Ann Smith hi` goes to "Ann Smith" and not to "Ann". A name that is unknown, or leaves no message, sends nothing. `/receipt` and `/inbox` need the whole name.
- **The confirmation shows the name beside the whole agent id**, `Send DM to "Ann", agent <64 hex> (compartment: dm): hi`, and both are part of the text that `shown_sha256` covers. What you approve, what is logged and what is sent is bound to the id.
- Characters in a name that could pass for others, or for the end of the name, are shown escaped, such as `\u{410}` for a Cyrillic А among Latin letters.
- `/inbox` and `/brief` show known peers as `"Ann", agent 41414141...`, going by the sender that `x0xd` verified. For others it shows the whole id, which you need to reply.

### Reading messages

Every line of a message begins with `[untrusted peer …]`, with the time your `x0xd` received it. Control and invisible characters are escaped, and [credentials](#credentials) are redacted.

`/inbox` and `/brief` look at the newest 100 DMs that you received, among the newest 500 that `x0xd` has stored in either direction. Older ones are not listed, and Fae cannot show them, even if you never read them. So it says that the list may be incomplete whenever

- you have received more than 100 DMs among those 500, and some of the older ones may be unread, with their number, or
- `x0xd` sent all 500, because it may have more.

`/brief` then never says that nothing needs your attention. An older DM is not reported if Fae has shown it to you, as far as it [remembers](#read-state). Those without a `msg_id` always are, and so are all of them if Fae cannot load what you have read. If you had more than 100 DMs before you first used Fae, it never showed you the older ones, so it reports those.

Besides that:

- One `/inbox` shows about 64 KiB of messages, but always at least one, however long. It says how many unread ones did not fit. They stay unread, and their envelopes unopened, until you run it again. (From an `x0xd` that sends no `msg_id`, those that do not fit cannot be reached, and Fae says so.)
- An event over 96 KiB is skipped, and Fae says how many were. The largest DM that `x0xd` accepts, 49,152 bytes, takes about 66 KiB, so this should never be a message.
- If `x0xd` stops, disconnects or takes longer than 5 seconds before it has sent everything, Fae shows what it got and says that the list is incomplete. `/brief` then never says that nothing needs your attention.
- **Fae cannot see every gap.** `x0xd` leaves some stored messages out, such as those of a revoked sender, and does not say so. Fewer than 500 can then arrive although there are older ones. And if `x0xd` fails to read its own history, it only logs that, and tells Fae that everything was sent. An empty inbox can therefore also mean trouble in `x0xd`; its log shows that.

### Read state

A message counts as read once `/inbox` has shown it in full and written it out, and `/brief` leaves it out from then on. Reading a brief, or a message cut short, marks nothing as read.

With a vault this survives restarts, for the latest 1,024 DMs; without one, for as many until Fae exits. It relies on the `msg_id` of each DM, a hash of the signed DM that your `x0xd` computes, so a sender cannot choose it; a message that its sender signs and sends again has a new one and counts as unread. From an `x0xd` that sends none, every DM stays unread, and rereading an envelope is recorded as a replay each time.

## Vault

- `--vault` and `--vault-key-file` are optional but must be given together. Without them notes and open loops are unavailable, and envelope replay protection lasts only as long as the process.
- The key file holds 64 hex characters (optional trailing newline) or exactly 32 raw bytes. Key and vault must be regular files, not symlinks, with no group or other permissions.
- **Back up the key file.** Without it the vault cannot be read, and there is no key rotation yet.
- A missing vault is an error without `--init-vault`: starting a new one would discard replay history.
- The vault file reveals row counts and sizes, and roughly how many DMs were read, but no content, compartment, tier, recipient, envelope id, or DM id. Restoring an older copy of the file is not detectable.
- Replay entries are never evicted. New envelopes are refused beyond 16,384 per sender or 262,144 in total, counting those that are accepted but not recorded yet.

## Startup reconciliation

Every start replays the audit log: `audit.jsonl` in Fae's folder, or the one given with `--audit`. Sends that were authorised but never settled are reported as unknown, after `Ready` in `--jsonl` mode and before the first prompt otherwise. An interrupted final line is removed and noted in the log; any other damage aborts startup. Use one audit log per running process, because the log itself is not locked.

A log that records a `/loop`, `/done`, `/cancel` or `/forget` cannot be read by versions of Fae from before those commands: they refuse to start. Logs from those versions work here.

## Verification

Minimum supported Rust version: 1.88 (required by the locked `sha2` 0.11.3).

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked
cargo +1.88 check --workspace --all-targets --all-features --locked
cargo deny check
```

Technologies we are watching but have not adopted are listed in [docs/WATCHLIST.md](docs/WATCHLIST.md).

## License

Dual-licensed under `MIT OR Apache-2.0`.
