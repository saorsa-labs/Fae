# fae-ui

A text-only desktop front end for [`fae`](../../README.md) on macOS, in three parts:

- **Glyph**: the menu bar item. A circle is calm, an ellipsis is busy, and a filled bubble wants your attention.
- **Bar**: a small panel where you type to Fae and read what it answers.
- **Stage**: the same panel while Fae waits for you to approve or decline a message or a note.

It draws and passes on text, and `fae --jsonl` does the rest. The UI has no speech input or output, no web view, and no network code. It is written in [Blood](https://github.com/anomalyco/blood) 0.0.22 with an Objective-C shim, and is not part of the Cargo workspace.

## Build

Needs macOS 15 or later on Apple silicon, Xcode's command line tools, and Blood 0.0.22. From the repository root:

```sh
cargo build -p fae-cli --locked
export PATH="$HOME/.blood/toolchains/v0.0.22:$PATH"
cd ui/fae-ui
mkdir -p build
blood build fae_ui.main -o build/fae-ui
```

### As an app

```sh
scripts/bundle.sh
open "build/Fae.app"
```

This builds a menu bar app without a Dock icon, with `fae-ui` and a release build of `fae` inside, checks what both link to, and signs it ad hoc. That is enough for this Mac, but not for others: it is not notarized. Nothing is installed; run it from `build/`.

**If you have the older `Fae.app`, leave this one in `build/`.** The two are different programs with the same file name and the same bundle identifier, `com.saorsalabs.fae`:

- macOS takes them for one app. `open -b com.saorsalabs.fae`, a login item or a link may start either, and they share one preferences domain and whatever permissions macOS keeps by identifier.
- They share no data. This one uses `~/Library/Application Support/saorsa-fae`, and the older one `~/Library/Application Support/fae`.
- To install this one, first quit the older app and move it out of `~/Applications` and `/Applications`.
- Never `cp -R` onto a `.app` that is already there, this one's earlier version included. That puts the new app inside the old one, or mixes the files of both, which breaks the signature. Move the old one away first.

## Run

```sh
# The x0xd on this Mac, and Fae's own folder. Opening the app does the same
build/fae-ui --fae ../../target/debug/fae

# Against fae's built-in mock; nothing leaves the process
build/fae-ui --fae ../../target/debug/fae -- --transport mock

# Against a live x0xd, with files of your choice
build/fae-ui --fae ../../target/debug/fae -- --transport x0x --token-file PATH --audit fae.audit.jsonl
```

Without `--`, `fae-ui` runs `fae --jsonl --confirm-notes --live`. The [main README](../../README.md#faes-folder) describes the folder this uses, `~/Library/Application Support/saorsa-fae`, and why you should back up `vault.key`. `x0xd` has to be running for messages; notes work without it.

**Plain language needs a `llama-server` that you run**, named in `config.json` in that folder. Without it only commands such as `/status` and `/remember` work, and the Bar says so. See [Natural language](../../README.md#natural-language-butler).

Everything after `--` goes to `fae` unchanged, with `--jsonl --confirm-notes` added, so vaults, `--pinned-keys` and `--butler-url` work as they do in the terminal. It has to include `--live`, `--transport mock` or `--transport x0x`; otherwise `fae-ui` exits with status 2.

| Option | Effect |
| --- | --- |
| `--fae PATH` | The `fae` to run. Otherwise the one beside `fae-ui`, then the one in `PATH` |
| `--start-hidden` | Show only the Glyph |
| `--log PATH` | Append a JSON line per event: kinds, sizes and process ids, never message text |

`fae`'s own error output is copied to `fae-ui`'s. Without a GUI session or a Metal device, as over ssh, `fae-ui` exits with status 69 and points to the terminal `fae`.

## Use

| Do this | To |
| --- | --- |
| Ctrl+Opt+Cmd+F | Show or hide the panel |
| Click the Glyph | The same, but it opens a waiting approval first |
| Right-click or Ctrl+click the Glyph | Open Bar, Quit Fae |
| Return in the Bar | Send. In an empty field: review a waiting approval |
| Page Up, Page Down | Scroll a long answer or approval |
| Cmd+V in the Bar | Paste. See [Pasting](#pasting) |
| Esc, Cmd+W | Hide the panel. An approval stays waiting |
| Cmd+Q | Quit, and stop `fae` |

The panel takes the keyboard without making `fae-ui` the active app. If VoiceOver is running, it does become active, so that VoiceOver follows, and hands back to the app you were in.

### Light and dark

The panel uses the Loch & Sandstone colours. It is light unless macOS is dark, and changes with macOS while it runs, also with an approval open, which stays exactly as it was. There is no setting for it. The Glyph takes its colour from the menu bar.

### Approving

The Stage shows exactly the text that `fae` hashed. If the text and its digest do not match, `fae-ui` declines without showing it and tells you.

- **Approve** is locked until the Stage has been on screen with the keyboard for 400 ms, and until you have scrolled to the end of a text that does not fit. It is an outline while locked and filled once it is not. Losing the keyboard or a change of text locks it again, and a held-down key never counts. Then click it or press Return.
- **Decline** works at any time, as does typing `no` and Return.
- **Not now**, or Esc, tells `fae` nothing. The Glyph keeps asking.

Notes are approved in the same way. `fae` drops a waiting note when you ask it anything else.

Then the Bar returns with the outcome, such as `Sent DM …`, `Declined.` or `DM outcome unknown …`. If you close the Bar first, the Glyph asks for attention when the outcome arrives.

### Pasting

What you paste into the Bar can supply words, but not act, as in the terminal `fae`:

- **A pasted command is not run, and pasted plain language cannot send or save anything.** It can still look things up.
- **A command counts as typed if you typed its name and the space after it yourself**, as in `/send ` followed by a pasted agent id.
- **Any other text with a paste in it counts as pasted.** If you delete the paste, what you typed after it can still count. Emptying the field starts afresh. Text that some tool puts in with a line break is a paste too.

Line breaks in a paste become spaces, so a paste cannot submit itself.

### When something is not available

If another app holds the shortcut, or this macOS or Blood version lacks something that `fae-ui` relies on, the Bar says what is missing and the Glyph asks for attention, each time `fae` starts. The rest keeps working.

### When `fae` stops

The Bar says how it ended and what it printed. Waiting approvals are gone, because `fae` forgets them. `fae` is never restarted by itself: press Return in the Bar to start it again.

Quit, Cmd+Q, Ctrl+C, `SIGTERM` and `SIGHUP` ask `fae` to stop, wait 2 s, then kill it. If `fae` is sending an approved message, they wait up to 22 s, because killing it then would leave the outcome unknown. A second signal ends both at once. Logging out waits 2 s, and leaves a `fae` that is still sending to finish by itself. If `fae-ui` crashes, `fae` sees the end of its input and exits.

## Limitations

- **Not every paste can be recognised.** `fae-ui` sees Cmd+V in its own field. A clipboard manager or text expander that types the text key by key looks like you.
- **One request at a time.** What you type while Fae is working stays in the field.
- **4,096 bytes per message**, a limit of `fae-io-v1`.
- **Approvals expire.** `fae` drops them after 120 s. From 115 s on, `fae-ui` declines one instead of opening or approving it. No timer runs for this, so the Glyph keeps asking until you look.
- **Quitting right after approving hides the outcome.** It is in the audit log, if there is one, and `fae` reports an unknown one the next time it starts.
- **One `fae-ui` per home folder**, whatever `TMPDIR` says. Its lock is `~/Library/Application Support/saorsa-fae.lock`, beside Fae's folder and not in it, because only `fae` creates and checks that folder.
- **One `fae` per folder.** While a terminal `fae` uses Fae's folder, the Bar says that Fae is already running. Nothing guards an audit file that you name with `--audit`; do not share it.
- **Ctrl+Opt are also VoiceOver's own keys.** If it takes the shortcut, use the Glyph.
- **Blood is pinned to 0.0.22.** The shim changes the behaviour of classes inside Blood's `ui` package. If one is missing, the Bar says so and `fae-ui` prints `not available: …` when it starts. Run the self-check after any upgrade.
- **The keyboard focus is faint on an unlocked Approve and on Decline.** Only the fill changes, and only a little. Return in the field approves too, and `no` declines.
- **CI does not cover this directory.** It runs on Linux.

## Verify

```sh
blood check && blood test && blood lint
blood build fae_ui.check.main -o build/fae-ui-check
FAE=../../target/debug/fae scripts/self-check.sh
```

The self-check takes about a minute and takes the keyboard for moments at a time, so leave the Mac alone while it runs. It uses the mock transport, and a temporary `HOME` so that it touches neither Fae's folder nor `x0xd`. Only `first-run` starts `fae` with `--live`, in that `HOME` and with an address where nothing listens. It prints one `PASS` or `FAIL` per check, and keeps its logs in a temporary directory. With `HIDDEN_ONLY=1` it runs only the checks that show no window and leave the keyboard alone, in a few seconds.

Each run gets a single-instance lock of its own through `FAE_UI_LOCK_DIR`, which must be an absolute path. That variable is for tests only: with it, two copies can fight over the shortcut.

If a focus check fails, look at its `front_lost` lines. `"to_fae_ui":true` is a fault in `fae-ui`. `"panel_key":false` with `"to_fae_ui":false` means that something else took the keyboard, which happens to any panel while the Mac is in use; run it again.

| Check | Proves |
| --- | --- |
| `no-transport`, `headless` | Exit status 2 and 69, each with its message. `headless` runs with the window server out of reach |
| `lock-dir-*` | An empty or relative `FAE_UI_LOCK_DIR` is refused with status 2 |
| `first-run-lock`, `first-run` | The lock is beside Fae's folder. Without arguments, `fae-ui` still sets that folder up |
| `life-*` | `SIGTERM`, `SIGINT`, `SIGHUP`, `SIGKILL` and the quit event that a logout sends all end `fae-ui` and leave no `fae` behind |
| `appearance` | `fae-ui` starts as macOS is, light or dark, and follows a change with the panel hidden. Only the check itself sees that change, not your Mac |
| `shots` | The colours of the panel, a field and Approve in pictures of the Bar and the Stage, light and dark. They are drawn without a window, and kept in `shots` beside the logs |
| `closed-stdio` | Started without standard streams, `fae-ui` still reaches `fae` |
| `per-user-lock` | A second copy with another `TMPDIR` does not start |
| `roundtrip` | Real `fae`: startup notices, `/status`, a send by name whose approval shows that name beside the whole agent id, approve, decline, not now, the size limit, Cmd+H and Cmd+Q |
| `dwell` | Early, repeated and doubled Return cannot approve, and a change between light and dark neither restarts nor ends the wait |
| `a11y`, `a11y-voiceover` | Focus, labels, parents, the disabled Approve, its one announcement, and which app is in front |
| `faults` | A stand-in `fae` sends many replies and a forged approval, dies, stops, and stops listening |
| `notes` | Real `fae`: a note is shown first and saved only if approved, and a pasted command is not run |
| `long` | Approve stays locked until a long text has been scrolled to its end |
| `startup` | A shortcut that is taken is reported in the Bar and by the Glyph, and again after `fae` restarts |
| `sending`, `logout` | Quitting waits for a message that is being sent, also when `fae` has stopped reading. A logout does not wait for it, and leaves `fae` to finish |
| `focus-100`, `focus-200` | Time to show the Bar 100 and 200 ms after hiding it, with the front app left alone |
| `idle` | No wake-ups, draws or GPU frames while hidden. `IDLE_MS` sets how long it counts |

By hand, because no script can judge them:

1. With VoiceOver on (Cmd+F5): it should land on "Ask Fae", read an approval as "Fae approval request" with its text, read Approve as dimmed and then say once that it is ready, and return to your app on Esc.
2. Ctrl+Opt+Cmd+F over a text editor and over a full-screen app.
3. Log out with `fae-ui` running. The logout should not be held up.

## Layout

- `src/model.blood`: the state machine and the approval guard. No window, clock or process.
- `src/wire.blood`: the client half of `fae-io-v1`.
- `src/view.blood`: Bar and Stage. `src/theme.blood`: their colours, light and dark.
- `src/app.blood`: the event loop. `src/child.blood`: the `fae` process.
- `native/shim.m`: the Glyph, light and dark, quitting, `fae`'s pipes, accessibility and VoiceOver.
- `src/check/`, `native/probe.m`: the self-check. The linker leaves both out of `fae-ui`.
