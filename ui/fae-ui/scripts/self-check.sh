#!/bin/bash
# Checks the built UI on this Mac, in about a minute. Takes the keyboard for moments at a time.
#
#   FAE=PATH/TO/fae scripts/self-check.sh
#
# IDLE_MS sets how long the idle count lasts, 20000 by default. Every fae started here uses
# `--transport mock`. Only processes this script started are ever signalled.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

fae=${FAE:-}
idle_ms=${IDLE_MS:-20000}
for need in "$fae" build/fae-ui build/fae-ui-check; do
    [ -x "$need" ] || { echo "not executable: '$need' (set FAE, and build both entries; see README.md)" >&2; exit 2; }
done
fae=$(cd "$(dirname "$fae")" && pwd)/$(basename "$fae")
out=$(mktemp -d "${TMPDIR:-/tmp}/fae-ui-check.XXXXXX") || exit 2

# run NAME WANTED_STATUS SECONDS CMD...: runs CMD, kills it (and only it) after SECONDS. Each run has a
# TMPDIR, and so a single-instance lock, of its own.
run() {
    local name=$1 want=$2 limit=$3 pid timer got
    shift 3
    mkdir -p "$out/$name.tmp"
    TMPDIR=$out/$name.tmp "$@" >"$out/$name.jsonl" 2>"$out/$name.err" &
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
    TMPDIR=$out/$name.tmp build/fae-ui --fae "$fae" --start-hidden --log "$log" -- --transport mock 2>"$out/$name.err" &
    ui=$!
    if ! until_true 50 has_fae "$log"; then
        kill -9 "$ui" 2>/dev/null
        verdict "$name" "fae never started" false
        return
    fi
    child=$(fae_pid "$log")
    # Two instances would fight over the hotkey and share an audit log.
    if [ "$name" = life-TERM ]; then
        TMPDIR=$out/$name.tmp build/fae-ui --fae "$fae" -- --transport mock 2>"$out/second.err"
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

# None of these shows a window.
run no-transport 2 5 build/fae-ui
run help 0 5 build/fae-ui --help
no_gui='(version 1)(allow default)(deny mach-lookup (global-name-regex #"^com\.apple\.windowserver"))'
run headless 69 7 sandbox-exec -p "$no_gui" build/fae-ui --fae "$fae" -- --transport mock
verdict headless-hint "no pointer to fae" grep -q "terminal surface" "$out/headless.err"
lifecycle TERM 143 kill -TERM &
lifecycle INT 130 kill -INT &
lifecycle HUP 129 kill -HUP &
lifecycle KILL 137 kill -KILL &
lifecycle quit-event 0 quit_event &
wait

# Shows the Bar for its first second, then counts while the others run.
run idle 0 $((idle_ms / 1000 + 20)) build/fae-ui-check idle --fae "$fae" --idle-ms "$idle_ms" &
sleep 3
# Most of it is a wait after the panel is gone.
run sending 0 20 build/fae-ui-check sending --fae "$PWD/scripts/fake-fae.py" &
sleep 3
if scripts/seed-audit.py "$fae" "$out/audit.jsonl"; then
    run roundtrip 0 30 build/fae-ui-check roundtrip --fae "$fae" --audit "$out/audit.jsonl"
else
    verdict roundtrip "cannot prepare an audit log" false
fi
run dwell 0 30 build/fae-ui-check dwell --fae "$fae"
run a11y 0 30 build/fae-ui-check a11y --fae "$fae"
run a11y-voiceover 0 30 build/fae-ui-check a11y --fae "$fae" --voiceover-mode
run faults 0 30 build/fae-ui-check faults --fae "$PWD/scripts/fake-fae.py"
run focus-100 0 30 build/fae-ui-check focus --fae "$fae" --gap-ms 100
run focus-200 0 30 build/fae-ui-check focus --fae "$fae" --gap-ms 200
wait
verdict sending-finished "fae was killed while sending" grep -q "fake-fae: sent" "$out/sending.err"

echo
grep -h '"event":"focus"\|"event":"front_lost"\|"event":"idle"\|"ok":false' "$out"/*.jsonl
echo "logs: $out"
[ ! -e "$out/failed" ]
