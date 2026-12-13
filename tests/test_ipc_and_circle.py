"""Unix domain socket IPC server and daemon lifecycle tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from bridge.audio_io import pcm16_to_wav_bytes, synthesize_mock_tone
from bridge.config import FaeConfig
from bridge.daemon import FaeDaemon
from bridge.ipc_server import send_ipc_command


@pytest.mark.asyncio
async def test_ipc_unix_socket_lifecycle(tmp_path: Path):
    # macOS AF_UNIX sun_path max is 104 bytes; keep temp socket path short
    sock = Path(f"/tmp/fae_test_{tmp_path.name[:8]}.sock")
    pid_file = tmp_path / "fae.pid"
    wav_file = tmp_path / "req.wav"
    wav_file.write_bytes(pcm16_to_wav_bytes(synthesize_mock_tone(0.1, sample_rate=16000), 16000))

    cfg = FaeConfig(
        backend="mock",
        socket_path=str(sock),
        pid_path=str(pid_file),
    )
    daemon = FaeDaemon(cfg)
    task = asyncio.create_task(daemon.run(enable_audio=False))
    try:
        for _ in range(30):
            if sock.exists():
                break
            await asyncio.sleep(0.05)
        assert sock.exists()

        ping = await send_ipc_command(sock, {"cmd": "ping"})
        assert ping == {"ok": True, "pong": True}

        status = await send_ipc_command(sock, {"cmd": "status"})
        assert status["ok"] is True
        assert status["backend"] == "mock"

        inj = await send_ipc_command(sock, {"cmd": "inject_wav", "path": str(wav_file), "hint_text": "Check wallet"})
        assert inj["ok"] is True
        assert "native wallet" in inj["spoken_text"]

        stop = await send_ipc_command(sock, {"cmd": "stop"})
        assert stop["stopping"] is True
        await asyncio.wait_for(task, timeout=5.0)
    finally:
        if not task.done():
            task.cancel()
        if sock.exists():
            sock.unlink()
