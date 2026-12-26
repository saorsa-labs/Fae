#!/bin/bash
# Checks the built UI on this Mac, in about a minute. Takes the keyboard for moments at a time.
#
#   FAE=PATH/TO/fae scripts/self-check.sh
#
# With HIDDEN_ONLY=1 it stops before the first check that shows a window or takes the keyboard.
# IDLE_MS sets how long the idle count lasts, 20000 by default. Every fae started here uses
# `--transport mock`, except in first-run, which gives it an x0xd address where nothing listens. HOME is a
# temporary folder throughout, so neither your Fae folder nor your x0xd is touched. Only processes this
# script started are ever signalled.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

fae=${FAE:-}
idle_ms=${IDLE_MS:-20000}
for need in "$fae" build/fae-ui build/fae-ui-check; do
    [ -x "$need" ] || { echo "not executable: '$need' (set FAE, and build both entries; see README.md)" >&2; exit 2; }
done
fae=$(cd "$(dirname "$fae")" && pwd)/$(basename "$fae")
out=$(mktemp -d "${TMPDIR:-/tmp}/fae-ui-check.XXXXXX") || exit 2
export HOME=$out/home
data="$HOME/Library/Application Support"
mkdir -p "$data/x0x" || exit 2
# Nothing listens on port 1, even if something here does go live.
echo 127.0.0.1:1 >"$data/x0x/api.port"

# run NAME WANTED_STATUS SECONDS CMD...: runs CMD, kills it (and only it) after SECONDS. Each run has a
# single-instance lock of its own.
run() {
    local name=$1 want=$2 limit=$3 pid timer got
    shift 3
    mkdir -p "$out/$name.tmp"
    FAE_UI_LOCK_DIR=$out/$name.tmp "$@" >"$out/$name.jsonl" 2>"$out/$name.err" &
    pid=$!
    ( sleep "$limit" & s=$!; trap 'kill $s; exit' TERM; wait $s; kill -9 "$pid" ) >/dev/null 2>&1 &
    timer=$!
    wait "$pid"
    got=$?
    kill "$timer" 2>/dev/null
    verdict "$name" "exit $got, wanted $want" test "$got" -eq "$want"
}

# verdict NAME DETAIL CMD...: CMD decides.
verdict() {
    local name=$1 detail=$2
    shift 2
    if "$@"; then echo "PASS $name"; else
        echo "FAIL $name ($detail; see $out/$name.*)"
        echo "$name" >>"$out/failed"
    fi
}

gone() { ! kill -0 "$1" 2>/dev/null; }

# until_true TENTHS CMD...
until_true() {
    local left=$1
    shift
    while ! "$@"; do
        [ "$left" -gt 0 ] || return 1
        left=$((left - 1))
        sleep 0.1
    done
}

fae_pid() { sed -n 's/.*"child_start","ok":true,"pid":\([0-9]*\).*/\1/p' "$1" 2>/dev/null | tail -1; }
has_fae() { [ -n "$(fae_pid "$1")" ]; }

quit_event() {
    osascript -l JavaScript -e "ObjC.import('AppKit'); $.NSRunningApplication.runningApplicationWithProcessIdentifier($1).terminate" >/dev/null
}

# lifecycle NAME WANTED_STATUS CMD...: starts the shipped binary, ends it with CMD PID, looks for orphans.
lifecycle() {
    local name=life-$1 want=$2 log=$out/life-$1.jsonl ui child got
    shift 2
    mkdir -p "$out/$name.tmp"
    FAE_UI_LOCK_DIR=$out/$name.tmp build/fae-ui --fae "$fae" --start-hidden --log "$log" -- --transport mock 2>"$out/$name.err" &
    ui=$!
    if ! until_true 50 has_fae "$log"; then
        kill -9 "$ui" 2>/dev/null
        verdict "$name" "fae never started" false
        return
    fi
    child=$(fae_pid "$log")
    # Two instances would fight over the hotkey and share an audit log.
    if [ "$name" = life-TERM ]; then
        FAE_UI_LOCK_DIR=$out/$name.tmp build/fae-ui --fae "$fae" -- --transport mock 2>"$out/second.err"
        verdict second-instance "status $?" grep -q "already running" "$out/second.err"
    fi
    "$@" "$ui"
    until_true 50 gone "$ui" || kill -9 "$ui" 2>/dev/null
    wait "$ui" 2>/dev/null
    got=$?
    until_true 30 gone "$child"
    verdict "$name" "exit $got, wanted $want" test "$got" -eq "$want"
    verdict "$name-orphan" "fae $child is still running" gone "$child"
}

# As lifecycle, but started without standard streams, as launchd or a careless parent may do.
closed_stdio() {
    local log=$out/closed-stdio.jsonl ui child
    mkdir -p "$out/closed-stdio.tmp"
    FAE_UI_LOCK_DIR=$out/closed-stdio.tmp build/fae-ui --fae "$fae" --start-hidden --log "$log" -- --transport mock <&- >&- 2>&- &
    ui=$!
    # The second `ready` answers a `hello`, so fae has both its stdin and its stdout.
    until_true 50 heard_twice "$log"
    verdict closed-stdio "fae did not answer" heard_twice "$log"
    child=$(fae_pid "$log")
    kill -TERM "$ui"
    until_true 50 gone "$ui" || kill -9 "$ui" 2>/dev/null
    wait "$ui" 2>/dev/null
    until_true 30 gone "${child:-0}"
    verdict closed-stdio-orphan "fae $child is still running" gone "${child:-0}"
}
heard_twice() { [ "$(cat "$1" 2>/dev/null | grep -c '"event":"from_fae","kind":"status"')" -ge 2 ]; }

# With the lock where it normally is, in this script's own HOME. Everything else sets FAE_UI_LOCK_DIR.
one_per_user() {
    local log=$out/per-user.jsonl first
    mkdir -p "$out/tmp-a" "$out/tmp-b"
    TMPDIR=$out/tmp-a build/fae-ui --fae "$fae" --start-hidden --log "$log" -- --transport mock 2>"$out/per-user.err" &
    first=$!
    until_true 50 has_fae_or_gone "$log" "$first"
    TMPDIR=$out/tmp-b build/fae-ui --fae "$fae" --start-hidden -- --transport mock 2>"$out/per-user-second.err" &
    local second=$!
    until_true 30 gone "$second" || kill -TERM "$second"
    wait "$second"
    verdict per-user-lock "a second fae-ui started" grep -q "already running" "$out/per-user-second.err"
    kill -TERM "$first" 2>/dev/null
    wait "$first" 2>/dev/null
}

# No arguments for fae, as from the Finder, in a home without a Fae folder. After one_per_user, because both
# use the normal lock.
first_run() {
    local log=$out/first-run.jsonl ui
    verdict first-run-lock "no lock file beside fae's folder, or a folder already" lock_only
    build/fae-ui --fae "$fae" --start-hidden --log "$log" 2>"$out/first-run.err" &
    ui=$!
    until_true 50 heard_twice "$log"
    verdict first-run "fae did not set up its folder" set_up
    kill -TERM "$ui"
    until_true 50 gone "$ui" || kill -9 "$ui" 2>/dev/null
    wait "$ui" 2>/dev/null
}
lock_only() { [ -f "$data/saorsa-fae.lock" ] && [ ! -e "$data/saorsa-fae" ]; }
set_up() {
    heard_twice "$out/first-run.jsonl" && [ "$(stat -f %Lp "$data/saorsa-fae")" = 700 ] &&
        [ "$(ls "$data/saorsa-fae" | xargs)" = "audit.jsonl vault.key vault.redb" ]
}
has_fae_or_gone() { has_fae "$1" || gone "$2"; }

# None of these shows a window.
run no-transport 2 5 build/fae-ui --fae "$fae" --start-hidden -- --confirm-notes
run lock-dir-empty 2 5 env FAE_UI_LOCK_DIR= build/fae-ui --fae "$fae" --start-hidden -- --transport mock
run lock-dir-relative 2 5 env FAE_UI_LOCK_DIR=build build/fae-ui --fae "$fae" --start-hidden -- --transport mock
verdict lock-dir-message "no reason given" grep -q "must be an absolute path" "$out/lock-dir-relative.err"
run help 0 5 build/fae-ui --help
no_gui='(version 1)(allow default)(deny mach-lookup (global-name-regex #"^com\.apple\.windowserver"))'
run headless 69 7 sandbox-exec -p "$no_gui" build/fae-ui --fae "$fae" -- --transport mock
verdict headless-hint "no pointer to fae" grep -q "terminal surface" "$out/headless.err"
lifecycle TERM 143 kill -TERM &
lifecycle INT 130 kill -INT &
lifecycle HUP 129 kill -HUP &
lifecycle KILL 137 kill -KILL &
lifecycle quit-event 0 quit_event &
closed_stdio &
{ one_per_user; first_run; } &
wait
run appearance 0 20 build/fae-ui-check appearance --fae "$fae"
mkdir -p "$out/shots"
run shots 0 30 build/fae-ui-check shots "$out/shots"

finish() {
    echo
    grep -h '"event":"focus"\|"event":"front_lost"\|"event":"idle"\|"ok":false' "$out"/*.jsonl
    echo "logs: $out"
    [ ! -e "$out/failed" ]
    exit
}
[ -z "${HIDDEN_ONLY:-}" ] || finish

# Shows the Bar for its first second, then counts while the others run.
run idle 0 $((idle_ms / 1000 + 20)) build/fae-ui-check idle --fae "$fae" --idle-ms "$idle_ms" &
sleep 3
# Most of it is a wait after the panel is gone.
run sending 0 20 build/fae-ui-check sending --fae "$PWD/scripts/fake-fae.py" &
sleep 3
FAKE_FAE_SENT=$out/logout.sent run logout 0 20 build/fae-ui-check logout --fae "$PWD/scripts/fake-fae.py" &
sleep 3
# The same peer as in src/check/run.blood.
(umask 077 && printf '{"schema_version":1,"peers":[{"agent_id":"%064d","name":"Ann Smith"}]}' 1 >"$out/peers.json")
if scripts/seed-audit.py "$fae" "$out/audit.jsonl"; then
    run roundtrip 0 30 build/fae-ui-check roundtrip --fae "$fae" --audit "$out/audit.jsonl" --peers "$out/peers.json"
else
    verdict roundtrip "cannot prepare an audit log" false
fi
run dwell 0 30 build/fae-ui-check dwell --fae "$fae"
run a11y 0 30 build/fae-ui-check a11y --fae "$fae"
run a11y-voiceover 0 30 build/fae-ui-check a11y --fae "$fae" --voiceover-mode
run faults 0 30 build/fae-ui-check faults --fae "$PWD/scripts/fake-fae.py"
run notes 0 30 build/fae-ui-check notes --fae "$fae" --new-vault "$out/vault"
run long 0 30 build/fae-ui-check long --fae "$PWD/scripts/fake-fae.py"
run startup 0 30 build/fae-ui-check startup --fae "$fae"
run focus-100 0 30 build/fae-ui-check focus --fae "$fae" --gap-ms 100
run focus-200 0 30 build/fae-ui-check focus --fae "$fae" --gap-ms 200
wait
verdict sending-finished "fae was killed while sending" grep -q "fake-fae: sent" "$out/sending.err"
verdict logout-finished "fae was killed while sending" until_true 50 test -e "$out/logout.sent"
finish
