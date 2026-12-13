"""Lightweight CLI helper for interacting with a running x0x-fae-daemon over Unix socket."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from bridge.config import default_fae_config_path, load_fae_config
from bridge.ipc_server import send_ipc_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Control a running x0x-Fae voice sidecar")
    parser.add_argument("--config", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("stop")
    sub.add_parser("circle-status")
    tog = sub.add_parser("listen")
    tog.add_argument("--enable", action="store_true")
    tog.add_argument("--disable", action="store_true")
    inj = sub.add_parser("inject-wav")
    inj.add_argument("path", type=Path)
    inj.add_argument("--hint", default=None)
    inj.add_argument("--confirmed", action="store_true")

    args = parser.parse_args()
    cfg = load_fae_config(args.config or default_fae_config_path())
    sock = Path(cfg.socket_path).expanduser()

    if args.command == "status":
        payload = {"cmd": "status"}
    elif args.command == "stop":
        payload = {"cmd": "stop"}
    elif args.command == "circle-status":
        payload = {"cmd": "circle_status"}
    elif args.command == "listen":
        payload = {"cmd": "toggle_listen", "enabled": False if args.disable else True}
    else:
        payload = {"cmd": "inject_wav", "path": str(args.path), "hint_text": args.hint, "confirmed": args.confirmed}

    resp = asyncio.run(send_ipc_command(sock, payload))
    print(json.dumps(resp, indent=2))


if __name__ == "__main__":
    main()
