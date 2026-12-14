"""Low-latency audio I/O, VAD, push-to-talk/wake-word gating, and barge-in cancellation."""

from __future__ import annotations

import asyncio
import io
import math
import threading
import wave
from dataclasses import dataclass
from typing import Callable

import numpy as np


def pcm16_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode mono float32/int16 PCM array to WAV bytes."""
    if samples.dtype != np.int16:
        clipped = np.clip(samples.astype(np.float32), -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
    else:
        pcm = samples
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def wav_bytes_to_float32(wav_bytes: bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to normalized mono float32 numpy array."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and len(arr) > 0:
        ratio = target_sr / float(sr)
        idx = np.linspace(0, len(arr) - 1, int(math.floor(len(arr) * ratio)))
        arr = np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)
        sr = target_sr
    return arr, sr


def rms_energy(frame: np.ndarray) -> float:
    if len(frame) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame.astype(np.float32)))))


@dataclass
class BargeInState:
    speaking: bool = False
    interrupted: bool = False
    frames_played: int = 0
    interrupt_count: int = 0


class AudioPlaybackBuffer:
    """Thread-safe 24 kHz playback buffer supporting instant barge-in cancellation."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self.state = BargeInState()

    def enqueue(self, audio: np.ndarray) -> None:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return
        with self._lock:
            self.state.interrupted = False
            self.state.speaking = True
            self._chunks.append(arr)

    def pull(self, n_frames: int) -> np.ndarray:
        with self._lock:
            if self.state.interrupted or not self._chunks:
                self.state.speaking = False
                return np.zeros(n_frames, dtype=np.float32)
            out = np.zeros(n_frames, dtype=np.float32)
            filled = 0
            while filled < n_frames and self._chunks:
                head = self._chunks[0]
                take = min(len(head), n_frames - filled)
                out[filled : filled + take] = head[:take]
                filled += take
                self.state.frames_played += take
                if take == len(head):
                    self._chunks.pop(0)
                else:
                    self._chunks[0] = head[take:]
            if not self._chunks:
                self.state.speaking = False
            return out

    def interrupt(self) -> int:
        """Immediately flush queued Talker audio when user speech triggers barge-in."""
        with self._lock:
            dropped = sum(len(c) for c in self._chunks)
            self._chunks.clear()
            self.state.speaking = False
            self.state.interrupted = True
            self.state.interrupt_count += 1
            return dropped

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self.state.speaking and bool(self._chunks)


class EnergyVADDetector:
    """Lightweight streaming speech onset & endpoint detector with barge-in trigger."""

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.018,
        min_speech_ms: int = 120,
        silence_hang_ms: int = 550,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_frames = max(1, int((sample_rate * min_speech_ms) / 1000))
        self.silence_hang_frames = max(1, int((sample_rate * silence_hang_ms) / 1000))
        self._buffer: list[np.ndarray] = []
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0

    def push(
        self,
        frame: np.ndarray,
        *,
        on_speech_start: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        energy = rms_energy(arr)
        if energy >= self.threshold:
            if not self._in_speech:
                self._in_speech = True
                self._speech_frames = 0
                self._silence_frames = 0
                self._buffer.clear()
                if on_speech_start is not None:
                    on_speech_start()
            self._buffer.append(arr)
            self._speech_frames += len(arr)
            self._silence_frames = 0
            return None

        if self._in_speech:
            self._buffer.append(arr)
            self._silence_frames += len(arr)
            if self._silence_frames >= self.silence_hang_frames:
                self._in_speech = False
                if self._speech_frames >= self.min_speech_frames:
                    utterance = np.concatenate(self._buffer)
                    self._buffer.clear()
                    return utterance
                self._buffer.clear()
        return None


async def start_portaudio_duplex(
    *,
    sample_rate_in: int,
    sample_rate_out: int,
    playback: AudioPlaybackBuffer,
    on_utterance: Callable[[np.ndarray], asyncio.Future | None],
    on_barge_in: Callable[[], int] | None = None,
    input_device: str | None = None,
    output_device: str | None = None,
    barge_in: bool = True,
) -> tuple[object, object]:
    """Open PortAudio streams via sounddevice when running live audio."""
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    vad = EnergyVADDetector(sample_rate=sample_rate_in)
    barge_cb = on_barge_in or playback.interrupt

    def in_cb(indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        utt = vad.push(
            mono,
            on_speech_start=(barge_cb if barge_in and playback.is_speaking else None),
        )
        if utt is not None:
            loop.call_soon_threadsafe(on_utterance, utt)

    def out_cb(outdata, frames, time_info, status):
        outdata[:, 0] = playback.pull(frames)

    in_stream = sd.InputStream(
        samplerate=sample_rate_in,
        channels=1,
        dtype="float32",
        blocksize=480,
        device=input_device,
        callback=in_cb,
    )
    out_stream = sd.OutputStream(
        samplerate=sample_rate_out,
        channels=1,
        dtype="float32",
        blocksize=480,
        device=output_device,
        callback=out_cb,
    )
    in_stream.start()
    out_stream.start()
    return in_stream, out_stream


def synthesize_mock_tone(duration_s: float = 0.25, freq: float = 440.0, sample_rate: int = 24000) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False, dtype=np.float32)
    return 0.15 * np.sin(2.0 * np.pi * freq * t)
