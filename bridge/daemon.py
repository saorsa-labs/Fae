"""Daemon entry point (x0x-fae-daemon) and CLI helper (x0x-fae-cli)."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import time
from pathlib import Path
from typing import Any

from bridge.audio_io import AudioPlaybackBuffer, wav_bytes_to_float32
from bridge.config import FaeConfig, default_fae_config_path, load_fae_config
from bridge.ipc_server import FaeIpcServer
from bridge.omni_engine import OmniEngine
from bridge.tool_executor import X0xToolExecutor
from bridge.x0x_client import X0xClient


class FaeDaemon:
    def __init__(self, cfg: FaeConfig) -> None:
        self.cfg = cfg
        self.client = X0xClient(cfg)
        self.executor = X0xToolExecutor(self.client, cfg)
        self.playback = AudioPlaybackBuffer(cfg.sample_rate_out)
        self.engine = OmniEngine(cfg, self.executor, playback=self.playback)
        self.listening = cfg.trigger_mode == "always_listening"
        self.started_at = time.time()
        self.turns_processed = 0
        self._stop_event = asyncio.Event()
        self.ipc = FaeIpcServer(Path(cfg.socket_path).expanduser(), self._on_ipc)

    async def _on_ipc(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        if cmd == "ping":
            return {"ok": True, "pong": True}
        if cmd == "status":
            base_url, has_tok = self.client.resolve_connection()
            return {
                "ok": True,
                "name": self.cfg.name,
                "backend": self.cfg.backend,
                "model": self.cfg.model,
                "trigger_mode": self.cfg.trigger_mode,
                "listening": self.listening,
                "uptime_secs": round(time.time() - self.started_at, 2),
                "turns_processed": self.turns_processed,
                "x0x_api_url": base_url,
                "x0x_authenticated": bool(has_tok),
                "socket_path": self.cfg.socket_path,
            }
        if cmd == "toggle_listen":
            self.listening = bool(req.get("enabled", not self.listening))
            return {"ok": True, "listening": self.listening}
        if cmd == "barge_in":
            dropped = self.engine.interrupt()
            dropped = max(dropped, self.playback.interrupt())
            return {"ok": True, "dropped_samples": dropped}
        if cmd == "inject_wav":
            wav_path = Path(req["path"])
            arr, _ = wav_bytes_to_float32(wav_path.read_bytes(), self.cfg.sample_rate_in)
            res = await self.engine.process_audio_turn(arr, hint_text=req.get("hint_text"), confirmed=bool(req.get("confirmed", False)))
            self.turns_processed += 1
            return {
                "ok": True,
                "spoken_text": res.spoken_text,
                "tool_calls": res.tool_calls,
                "tool_results": res.tool_results,
            }
        if cmd == "circle_status":
            return {"ok": True, **(await self.executor.circle.circle_status())}
        if cmd == "stop":
            self._stop_event.set()
            return {"ok": True, "stopping": True}
        return {"ok": False, "error": f"Unknown IPC command: {cmd}"}

    async def run(self, *, enable_audio: bool = True) -> None:
        pid_path = Path(self.cfg.pid_path).expanduser()
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()), encoding="utf-8")
        await self.ipc.start()
        streams = None
        if enable_audio and self.cfg.backend != "mock":
            try:
                from bridge.audio_io import start_portaudio_duplex
                loop = asyncio.get_running_loop()

                def _on_utt(utt):
                    if not self.listening:
                        return
                    loop.create_task(self._process_live_utterance(utt))

                streams = await start_portaudio_duplex(
                    sample_rate_in=self.cfg.sample_rate_in,
                    sample_rate_out=self.cfg.sample_rate_out,
                    playback=self.playback,
                    on_utterance=_on_utt,
                    on_barge_in=self.engine.interrupt,
                    input_device=self.cfg.input_device,
                    output_device=self.cfg.output_device,
                    barge_in=self.cfg.barge_in_enabled,
                )
            except Exception:
                streams = None

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop_event.set)
            except NotImplementedError:
                pass
        try:
            await self._stop_event.wait()
        finally:
            if streams is not None:
                for st in streams:
                    try:
                        st.stop()
                        st.close()
                    except Exception:
                        pass
            await self.ipc.stop()
            await self.client.aclose()
            if pid_path.exists():
                pid_path.unlink()

    async def _process_live_utterance(self, utt) -> None:
        res = await self.engine.process_audio_turn(utt)
        self.turns_processed += 1
        # MLX backend streams decoded chunks directly into self.playback during generation
        if self.cfg.backend != "mlx":
            self.playback.enqueue(res.audio_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the x0x-Fae voice assistant daemon")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--backend", choices=["transformers", "vllm", "mlx", "mock"], default=None)
    parser.add_argument("--trigger", choices=["push_to_talk", "wake_word", "always_listening"], default=None)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    cfg = load_fae_config(args.config or default_fae_config_path())
    if args.backend:
        cfg.backend = args.backend
    if args.trigger:
        cfg.trigger_mode = args.trigger
    asyncio.run(FaeDaemon(cfg).run(enable_audio=not args.no_audio))


if __name__ == "__main__":
    main()
