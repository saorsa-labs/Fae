"""Live cross-area integration test against an isolated throwaway x0xd 0.63 node."""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
from pathlib import Path

import httpx
import pytest

from bridge.config import FaeConfig
from bridge.tool_executor import X0xToolExecutor
from bridge.x0x_client import X0xClient


def _find_x0xd_063() -> str | None:
    env_bin = os.environ.get("X0XD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in (
        Path.home() / ".local" / "bin" / "x0xd",
        Path("/tmp/x0xd-063-target/debug/x0xd"),
    ):
        if candidate.exists():
            return str(candidate)
    return shutil.which("x0xd")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_live_cross_area_workflow_on_isolated_x0xd(tmp_path: Path):
    x0xd_bin = _find_x0xd_063()
    if not x0xd_bin:
        pytest.skip("x0xd binary not found")

    api_port = _free_port()
    assert api_port not in (12700, 12711, 12712)
    data_dir = tmp_path / "x0x_data"
    id_dir = tmp_path / "x0x_id"
    data_dir.mkdir(parents=True, exist_ok=True)
    id_dir.mkdir(parents=True, exist_ok=True)

    x0x_cli = Path(x0xd_bin).with_name("x0x")
    x0x_bin = str(x0x_cli) if x0x_cli.exists() else shutil.which("x0x")
    if x0x_bin:
        subprocess.run(
            [x0x_bin, "user-id", "create", str(id_dir / "user.key")],
            check=True,
            capture_output=True,
            text=True,
        )

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'bind_address = "127.0.0.1:0"\n'
        f'api_address = "127.0.0.1:{api_port}"\n'
        f'data_dir = "{data_dir}"\n'
        f'identity_dir = "{id_dir}"\n'
        f'mdns_enabled = false\n'
        f'port_mapping_enabled = false\n'
        f'bootstrap_peers = []\n',
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [
            x0xd_bin,
            "--config",
            str(cfg_file),
            "--api-port",
            str(api_port),
            "--no-hard-coded-bootstrap",
            "--no-port-mapping",
            "--skip-update-check",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    base_url = f"http://127.0.0.1:{api_port}"
    client: X0xClient | None = None
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=3.0, trust_env=False) as http:
            ready = False
            for _ in range(80):
                try:
                    r = await http.get("/health")
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.25)
            assert ready, f"x0xd failed to start: {proc.stderr.read().decode() if proc.stderr else ''}"

        token = (data_dir / "api-token").read_text(encoding="utf-8").strip()
        cfg = FaeConfig(
            backend="mock",
            x0x_api_url=base_url,
            x0x_api_token=token,
            confirm_destructive=True,
        )
        client = X0xClient(cfg)
        ex = X0xToolExecutor(client, cfg)

        # Area 1: identity & node status
        health = await ex.execute("x0x_node_status", {"action": "health"})
        assert health["status"] in ("ok", "healthy")
        agent = await ex.execute("x0x_identity", {"action": "agent_info"})
        self_agent_id = agent["agent_id"]
        assert len(self_agent_id) == 64
        a2a = await ex.execute("x0x_identity", {"action": "a2a_card"})
        assert "name" in a2a

        # Area 2: contacts/trust (add & trust a peer id)
        peer_id = "ab" * 32
        added_contact = await ex.execute("x0x_contacts_and_trust", {"action": "add", "agent_id": peer_id, "trust_level": "known", "label": "qa-peer"})
        assert "error" not in added_contact
        contacts = await ex.execute("x0x_contacts_and_trust", {"action": "list"})
        assert "contacts" in contacts or isinstance(contacts, list)

        # Area 3: KV / Fae diary
        ev_res = await ex.execute("fae_diary", {"action": "add_event", "title": "0.63 Gate Check", "start_iso": "2026-12-14T10:00:00Z"})
        assert ev_res["event"]["title"] == "0.63 Gate Check"
        ev_list = await ex.execute("fae_diary", {"action": "list_events", "date_filter": "2026-12-14"})
        assert len(ev_list["events"]) >= 1

        # Area 4: task lists
        tl = await ex.execute("x0x_tasks", {"action": "create_list", "name": "live-063-tasks", "topic": "live.tasks.063"})
        list_id = tl.get("id") or tl.get("list_id")
        assert list_id
        task_added = await ex.execute("x0x_tasks", {"action": "add_task", "list_id": list_id, "title": "Verify cross-area flow"})
        assert "error" not in task_added

        # Area 5: groups/named groups + riders/harnesses + DMs + websocket + history
        grp = await ex.execute("x0x_named_groups", {"action": "create", "name": "live-063-circle", "preset": "private_secure"})
        gid = grp.get("group_id") or grp.get("id")
        assert gid
        sent = await ex.execute("x0x_named_groups", {"action": "secure_encrypt", "group_id": gid, "body": "Cross-area check green"})
        assert "error" not in sent

        riders = await ex.execute("x0x_harness_and_riders", {"action": "riders_list"})
        assert "error" not in riders
        harnesses = await ex.execute("x0x_harness_and_riders", {"action": "harness_list"})
        assert "error" not in harnesses
        conns = await ex.execute("x0x_direct_messaging", {"action": "connections"})
        assert "error" not in conns
        ws_sess = await ex.execute("x0x_websocket", {"action": "sessions"})
        assert "error" not in ws_sess
        hist_stats = await ex.execute("x0x_history", {"action": "stats"})
        assert "error" not in hist_stats
    finally:
        if client is not None:
            await client.aclose()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
