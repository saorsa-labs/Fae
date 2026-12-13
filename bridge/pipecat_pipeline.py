"""Optional Pipecat real-time audio pipeline integrating Qwen3-Omni + x0x tools + barge-in."""

from __future__ import annotations

from typing import Any

from bridge.audio_io import AudioPlaybackBuffer
from bridge.omni_engine import OmniEngine


class FaePipecatBridge:
    """Bridges Pipecat streaming audio frames to OmniEngine with instant barge-in."""

    def __init__(self, engine: OmniEngine, playback: AudioPlaybackBuffer) -> None:
        self.engine = engine
        self.playback = playback

    async def handle_user_audio_frame(self, pcm_float32: Any, *, hint_text: str | None = None) -> dict[str, Any]:
        if self.playback.is_speaking:
            self.playback.interrupt()
        res = await self.engine.process_audio_turn(pcm_float32, hint_text=hint_text)
        self.playback.enqueue(res.audio_out)
        return {
            "spoken_text": res.spoken_text,
            "tool_calls": res.tool_calls,
            "tool_results": res.tool_results,
            "audio_samples": int(len(res.audio_out)),
        }
