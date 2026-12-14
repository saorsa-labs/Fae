"""Live cross-area integration test against an isolated throwaway x0xd node."""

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


def _find_x0xd() -> str | None:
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
    x0xd_bin = _find_x0xd()
    if not x0xd_bin:
        pytest.skip("x0xd binary not found")

    ver_out = subprocess.run([x0xd_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    assert ver_out.startswith("x0xd 0.6"), f"Unexpected x0xd version: {ver_out}"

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

    stdout_log = (tmp_path / "x0xd_stdout.log").open("w", encoding="utf-8")
    stderr_log = (tmp_path / "x0xd_stderr.log").open("w", encoding="utf-8")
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
        stdout=stdout_log,
        stderr=stderr_log,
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
            stderr_text = (tmp_path / "x0xd_stderr.log").read_text(encoding="utf-8", errors="replace")
            assert ready, f"x0xd failed to start: {stderr_text}"

        token = (data_dir / "api-token").read_text(encoding="utf-8").strip()
        cfg = FaeConfig(
            backend="mock",
            x0x_api_url=base_url,
            x0x_api_token=token,
            confirm_destructive=True,
            supports_owner_rider_dm=False,
        )
        client = X0xClient(cfg)
        ex = X0xToolExecutor(client, cfg)

        # Area 1: identity, node status & constitution
        health = await ex.execute("x0x_node_status", {"action": "health"})
        assert health["status"] in ("ok", "healthy")
        status = await ex.execute("x0x_node_status", {"action": "status"})
        assert status.get("ok") is True or "uptime_secs" in status
        const_json = await ex.execute("x0x_node_status", {"action": "constitution"})
        assert "error" not in const_json
        agent = await ex.execute("x0x_identity", {"action": "agent_info"})
        self_agent_id = agent["agent_id"]
        assert len(self_agent_id) == 64
        a2a = await ex.execute("x0x_identity", {"action": "a2a_card"})
        assert "name" in a2a

        # Area 2: contacts/trust (add, list & dry-run prune on 0.64)
        peer_id = "ab" * 32
        added_contact = await ex.execute("x0x_contacts_and_trust", {"action": "add", "agent_id": peer_id, "trust_level": "known", "label": "qa-peer"})
        assert added_contact.get("ok") is True or "error" not in added_contact
        contacts = await ex.execute("x0x_contacts_and_trust", {"action": "list"})
        contact_list = contacts["contacts"] if isinstance(contacts, dict) else contacts
        assert any(c.get("agent_id") == peer_id for c in contact_list)
        if "0.64" in ver_out:
            pruned = await ex.execute("x0x_contacts_and_trust", {"action": "prune", "dry_run": True})
            assert "error" not in pruned

        # Area 3: KV / Fae diary
        ev_res = await ex.execute("fae_diary", {"action": "add_event", "title": "0.63 Gate Check", "start_iso": "2026-12-14T10:00:00Z"})
        assert ev_res["event"]["title"] == "0.63 Gate Check"
        ev_list = await ex.execute("fae_diary", {"action": "list_events", "date_filter": "2026-12-14"})
        assert any(ev.get("title") == "0.63 Gate Check" for ev in ev_list["events"])

        # Area 4: task lists
        tl = await ex.execute("x0x_tasks", {"action": "create_list", "name": "live-063-tasks", "topic": "live.tasks.063"})
        list_id = tl.get("id") or tl.get("list_id")
        assert list_id
        task_added = await ex.execute("x0x_tasks", {"action": "add_task", "list_id": list_id, "title": "Verify cross-area flow"})
        assert "error" not in task_added
        tasks = await ex.execute("x0x_tasks", {"action": "show_tasks", "list_id": list_id})
        task_rows = tasks["tasks"] if isinstance(tasks, dict) else tasks
        assert any(t.get("title") == "Verify cross-area flow" for t in task_rows)

        # Area 5: groups/named groups (secure_encrypt + decrypt roundtrip) + discovery
        grp = await ex.execute("x0x_named_groups", {"action": "create", "name": "live-063-circle", "preset": "private_secure"})
        gid = grp.get("group_id") or grp.get("id")
        assert gid
        enc = await ex.execute("x0x_named_groups", {"action": "secure_encrypt", "group_id": gid, "body": "Cross-area check green"})
        assert "ciphertext_b64" in enc, enc
        dec_args = {"action": "secure_decrypt", "group_id": gid, "ciphertext": enc["ciphertext_b64"]}
        if "nonce_b64" in enc:
            dec_args["nonce_b64"] = enc["nonce_b64"]
        if "secret_epoch" in enc:
            dec_args["secret_epoch"] = enc["secret_epoch"]
        dec = await ex.execute("x0x_named_groups", dec_args)
        assert "payload_b64" in dec or "error" not in dec
        disc = await ex.execute("x0x_named_groups", {"action": "discover", "tag": "fae"})
        assert "error" not in disc

        # Area 6: riders/harnesses, bounded SSE streams, DMs (fail-closed #2469), websocket & history
        riders = await ex.execute("x0x_harness_and_riders", {"action": "riders_list"})
        assert "riders" in riders or isinstance(riders, list)
        harnesses = await ex.execute("x0x_harness_and_riders", {"action": "harness_list"})
        assert "harnesses" in harnesses or isinstance(harnesses, list)
        sse_ev = await ex.execute("x0x_network_and_diagnostics", {"action": "events"})
        assert sse_ev["ok"] is True
        conns = await ex.execute("x0x_direct_messaging", {"action": "connections"})
        assert "connections" in conns or isinstance(conns, list)
        dm_rider = await ex.execute(
            "x0x_direct_messaging",
            {"action": "send_to_rider", "agent_id": peer_id, "target_sub_agent_id": "cc" * 32, "payload": "UGluZw=="},
        )
        assert "error" in dm_rider
        ws_sess = await ex.execute("x0x_websocket", {"action": "sessions"})
        assert "sessions" in ws_sess or isinstance(ws_sess, list)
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
        stdout_log.close()
        stderr_log.close()
