"""End-to-end integration test running mocked audio streams through FaeDaemon against a real local x0xd test node."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from bridge.audio_io import pcm16_to_wav_bytes, synthesize_mock_tone
from bridge.config import FaeConfig
from bridge.daemon import FaeDaemon
from bridge.ipc_server import send_ipc_command


def _find_x0xd() -> str | None:
    env_bin = os.environ.get("X0XD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in (
        Path("/Users/davidirvine/Desktop/Devel/projects/x0x-wt-fae-plugin/target/debug/x0xd"),
        Path("/Users/davidirvine/Desktop/Devel/projects/x0x/target/debug/x0xd"),
        Path("/Users/studio1/.local/bin/x0xd"),
    ):
        if candidate.exists():
            return str(candidate)
    return shutil.which("x0xd")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_fae_e2e_against_live_x0xd(tmp_path: Path):
    x0xd_bin = _find_x0xd()
    if not x0xd_bin:
        pytest.skip("x0xd binary not built/available (set X0XD_BIN)")

    api_port = _free_port()
    data_dir = tmp_path / "x0x_data"
    id_dir = tmp_path / "x0x_id"
    data_dir.mkdir(parents=True, exist_ok=True)
    id_dir.mkdir(parents=True, exist_ok=True)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'bind_address = "127.0.0.1:0"\n'
        f'api_address = "127.0.0.1:{api_port}"\n'
        f'data_dir = "{data_dir}"\n'
        f'identity_dir = "{id_dir}"\n'
        f'mdns_enabled = false\n'
        f'port_mapping_enabled = false\n'
        f'bootstrap_peers = []\n'
        f'[plugins.fae]\n'
        f'enabled = true\n'
        f'trigger_mode = "push_to_talk"\n'
        f'speaker = "Chelsie"\n',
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
    sock = Path(f"/tmp/fae_e2e_{os.getpid()}.sock")
    wav_file = tmp_path / "utterance.wav"
    wav_file.write_bytes(pcm16_to_wav_bytes(synthesize_mock_tone(0.15, sample_rate=16000), 16000))

    daemon_task = None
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

        token_file = data_dir / "api-token"
        token = token_file.read_text(encoding="utf-8").strip()

        fae_cfg = FaeConfig(
            backend="mock",
            socket_path=str(sock),
            pid_path=str(tmp_path / "fae.pid"),
            x0x_api_url=base_url,
            x0x_api_token=token,
        )
        daemon = FaeDaemon(fae_cfg)
        daemon_task = asyncio.create_task(daemon.run(enable_audio=False))
        for _ in range(40):
            if sock.exists():
                break
            await asyncio.sleep(0.05)
        assert sock.exists()

        # 1. Node status via mocked audio stream
        r_status = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": "Check node status"})
        assert r_status["ok"] is True
        assert r_status["tool_calls"][0]["name"] == "x0x_node_status"

        # 2. Fae Diary add + list backed by real x0xd CRDT KV store
        r_add = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": "Add diary meeting tomorrow"})
        assert r_add["ok"] is True
        assert r_add["tool_calls"][0]["name"] == "fae_diary"
        assert r_add["tool_results"][0]["response"]["event"]["title"] == "Fae Circle Sync"

        r_list = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": "Check what is in my diary"})
        assert r_list["ok"] is True
        assert len(r_list["tool_results"][0]["response"]["events"]) >= 1

        # 3. Video call signaling (POST /calls)
        r_call = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": f"Start a video call with {'ab' * 32}"})
        assert r_call["ok"] is True
        assert r_call["tool_calls"][0]["name"] == "x0x_calls"

        # 4. the Fae cooperative circle status
        r_circle = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": "Check the Fae circle status"})
        assert r_circle["ok"] is True
        assert r_circle["tool_calls"][0]["name"] == "fae_circle"

        # 5. Config section check
        r_cfg = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": "Inspect config network"})
        assert r_cfg["ok"] is True
        assert r_cfg["tool_calls"][0]["name"] == "x0x_config"

        await send_ipc_command(sock, {"cmd": "stop"})
        await asyncio.wait_for(daemon_task, timeout=5.0)
    finally:
        if daemon_task and not daemon_task.done():
            daemon_task.cancel()
        if sock.exists():
            sock.unlink()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
