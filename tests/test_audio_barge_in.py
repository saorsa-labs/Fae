"""Audio WAV encoding, VAD endpointing, and barge-in cancellation tests."""

import numpy as np

from bridge.audio_io import (
    AudioPlaybackBuffer,
    EnergyVADDetector,
    pcm16_to_wav_bytes,
    synthesize_mock_tone,
    wav_bytes_to_float32,
)


def test_wav_roundtrip_16khz_mono():
    tone = synthesize_mock_tone(0.1, freq=300.0, sample_rate=16000)
    wav_bytes = pcm16_to_wav_bytes(tone, 16000)
    decoded, sr = wav_bytes_to_float32(wav_bytes, target_sr=16000)
    assert sr == 16000
    assert len(decoded) == len(tone)
    assert float(np.max(np.abs(decoded))) > 0.05


def test_barge_in_flushes_playback_immediately():
    buf = AudioPlaybackBuffer(sample_rate=24000)
    buf.enqueue(synthesize_mock_tone(1.0, sample_rate=24000))
    assert buf.is_speaking is True

    vad = EnergyVADDetector(sample_rate=16000, threshold=0.01, min_speech_ms=50, silence_hang_ms=50)
    speech_frame = np.full(480, 0.25, dtype=np.float32)
    vad.push(speech_frame, on_speech_start=buf.interrupt)

    assert buf.is_speaking is False
    assert buf.state.interrupt_count == 1
    pulled = buf.pull(480)
    assert float(np.max(np.abs(pulled))) == 0.0
