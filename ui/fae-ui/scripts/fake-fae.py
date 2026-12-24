#!/usr/bin/env python3
"""Stands in for `fae --jsonl` in some runs of `fae-ui-check`: does on cue what real fae rarely does.

Each `say` text is a cue. Everything else follows fae-io-v1. If FAKE_FAE_SENT names a file, it is created
once an approved message has been sent.
"""
import hashlib
import json
import os
import pathlib
import signal
import sys
import time


def send(**frame):
    sys.stdout.write(json.dumps(frame) + "\n")
    sys.stdout.flush()


def ask(ask_id, shown, hashed):
    digest = hashlib.sha256(b"fae.io.v1.shown\0" + hashed.encode()).hexdigest()
    send(type="ask", ask_id=ask_id, shown=shown, shown_sha256=digest)


def say(cue):
    send(type="status", state="thinking")
    if cue == "slow":
        send(type="reply", text="first half")
        time.sleep(0.8)
        send(type="reply", text="second half")
    elif cue == "many":
        for i in range(40):
            send(type="reply", text=f"[{i}] ".ljust(4096, "x"))
    elif cue == "forge":
        ask("ask-forged", "Send DM to Ann: hello", "Send DM to Eve: hello")
    elif cue == "ask":
        ask("ask-honest", "Send DM to Ann: hello", "Send DM to Ann: hello")
    elif cue == "long":
        text = "Send DM to Ann: " + " ".join(f"word{i}" for i in range(500))
        ask("ask-long", text, text)
    elif cue == "stop":
        send(type="status", state="stopped")
        time.sleep(60)
    elif cue == "deaf":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        while True:
            time.sleep(60)
    send(type="status", state="ready")


def main():
    if sys.argv[1:] != ["--jsonl", "--confirm-notes", "--transport", "mock"]:
        sys.exit(f"fake-fae: unexpected arguments {sys.argv[1:]}")
    send(type="status", state="ready")
    for line in sys.stdin:
        frame = json.loads(line)
        kind = frame["type"]
        if kind == "hello":
            send(type="status", state="ready")
        elif kind == "say":
            say(frame["text"])
        elif kind == "decide":
            if frame["choice"] == "approve":
                time.sleep(4)
                if marker := os.environ.get("FAKE_FAE_SENT"):
                    pathlib.Path(marker).touch()
                print("fake-fae: sent", file=sys.stderr)
                send(type="reply", text="Sent DM.")
                continue
            if frame["ask_id"] == "ask-honest":
                print("fake-fae: the vault is locked", file=sys.stderr)
                sys.exit(3)
            send(type="retract", ask_id=frame["ask_id"])
            send(type="reply", text=f"Declined {frame['ask_id']}.")
        elif kind == "stop":
            break
    send(type="status", state="stopped")


main()
