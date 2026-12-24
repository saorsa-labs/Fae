#!/usr/bin/env python3
"""Writes the audit log of a fae that died while sending, with the last line half written.

usage: seed-audit.py FAE AUDIT

The next fae to open it reports both facts, as two startup notices.
"""
import json
import subprocess
import sys

fae, audit = sys.argv[1:]
peer = "1".rjust(64, "0")
child = subprocess.Popen(
    [fae, "--jsonl", "--transport", "mock", "--audit", audit],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
)


def put(**frame):
    child.stdin.write(json.dumps(frame) + "\n")
    child.stdin.flush()


put(type="say", via="typed", text=f"/send {peer} hello")
for line in child.stdout:
    frame = json.loads(line)
    if frame["type"] == "ask":
        put(type="decide", ask_id=frame["ask_id"], via="typed", choice="approve", shown_sha256=frame["shown_sha256"])
        child.stdin.close()
if child.wait() != 0:
    sys.exit("seed-audit: fae failed")

with open(audit, encoding="utf-8") as log:
    intents = [line for line in log if json.loads(line)["event"] == "intent"]
if len(intents) != 1:
    sys.exit(f"seed-audit: expected one intent in the audit log, found {len(intents)}")
with open(audit, "w", encoding="utf-8") as log:
    log.write(intents[0] + '{"event":"sett')
