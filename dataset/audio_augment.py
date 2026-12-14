#!/usr/bin/env python3
"""Deterministic, seeded acoustic augmentation pipeline for x0x-Fae synthetic voice data.

Covers all PLAN-v3 robustness dimensions:
- Speed perturbation (0.80x - 1.25x)
- Pitch shift (-3.0 to +3.0 semitones)
- Additive noise (5 - 30 dB SNR; white, pink, brown, room_hum, babble)
- Synthetic Room Impulse Responses (RIRs) with varied RT60 and pre-delay
- Lossy codecs via ffmpeg (Opus 16-32 kbps, AAC 32-64 kbps, 8 kHz narrowband telephony)
- Microphone EQ curves (laptop_internal, smartphone, headset, far_field_conference)
- Dedicated `stress_10db_codec` preset for the PLAN-v3 10 dB SNR + codec eval gate
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

TARGET_SR = 16000

SPEED_RANGE = (0.80, 1.25)
PITCH_RANGE_ST = (-3.0, 3.0)
SNR_RANGE_DB = (5.0, 30.0)
STRESS_SNR_DB = 10.0

NOISE_TYPES = ("white", "pink", "brown", "room_hum", "babble")
MIC_PROFILES = ("laptop_internal", "smartphone", "headset", "far_field_conference")
CODEC_TYPES = ("opus", "aac", "narrowband_8k")


@dataclass(frozen=True)
class AugmentationSpec:
    """Explicit record of acoustic transforms applied to a single waveform."""

    preset: str
    speed: float
    pitch_semitones: float
    rir_rt60_s: float | None
    rir_predelay_ms: float | None
    mic_profile: str | None
    noise_type: str | None
    snr_db: float | None
    codec: str | None
    codec_bitrate: str | None
    gain: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) > 0 else 0.0


def _biquad_peaking(sr: int, f0: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """Return a single second-order section (SOS row) for a peaking EQ filter."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_mic_eq(wav: np.ndarray, profile: str, sr: int = TARGET_SR) -> np.ndarray:
    """Apply deterministic microphone frequency-response shaping."""
    if profile not in MIC_PROFILES:
        raise ValueError(f"Unknown mic profile: {profile!r}")
    if len(wav) < 32:
        return wav.astype(np.float32)

    nyq = sr / 2.0
    sections: list[np.ndarray] = []

    if profile == "laptop_internal":
        sections.append(signal.butter(2, 180.0 / nyq, btype="highpass", output="sos"))
        sections.append(_biquad_peaking(sr, 1250.0, +3.2, q=1.1))
        sections.append(signal.butter(2, min(6200.0 / nyq, 0.95), btype="lowpass", output="sos"))
    elif profile == "smartphone":
        sections.append(signal.butter(2, 150.0 / nyq, btype="highpass", output="sos"))
        sections.append(_biquad_peaking(sr, 2800.0, +3.5, q=1.0))
        sections.append(_biquad_peaking(sr, 450.0, -2.0, q=0.9))
    elif profile == "headset":
        sections.append(signal.butter(1, 90.0 / nyq, btype="highpass", output="sos"))
        sections.append(_biquad_peaking(sr, 280.0, +2.0, q=0.8))
        sections.append(_biquad_peaking(sr, 3800.0, +2.2, q=1.0))
    elif profile == "far_field_conference":
        sections.append(signal.butter(2, 110.0 / nyq, btype="highpass", output="sos"))
        sections.append(_biquad_peaking(sr, 360.0, +2.6, q=1.2))
        sections.append(signal.butter(2, min(4600.0 / nyq, 0.95), btype="lowpass", output="sos"))

    sos = np.vstack(sections)
    out = signal.sosfilt(sos, wav.astype(np.float64)).astype(np.float32)
    return out


def generate_synthetic_rir(
    rng: np.random.Generator,
    rt60_s: float,
    predelay_ms: float,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Generate a synthetic room impulse response with direct path, early reflections, and diffuse tail."""
    rt60_s = float(np.clip(rt60_s, 0.08, 1.2))
    predelay_samples = max(0, int(round(predelay_ms * sr / 1000.0)))
    ir_len = max(predelay_samples + int(sr * rt60_s * 1.1), 64)
    rir = np.zeros(ir_len, dtype=np.float32)

    # Direct arrival
    direct_idx = min(predelay_samples, ir_len - 1)
    rir[direct_idx] = 1.0

    # Sparse early reflections (5 ms to 55 ms after direct arrival)
    n_early = int(rng.integers(5, 11))
    for _ in range(n_early):
        offset = int(rng.uniform(0.004, 0.055) * sr)
        idx = direct_idx + offset
        if idx < ir_len:
            amp = float(rng.uniform(0.12, 0.45)) * float(rng.choice([-1.0, 1.0]))
            rir[idx] += amp

    # Exponentially decaying diffuse tail (-60 dB at RT60 -> ln(1000) ~= 6.907755)
    tail_start = direct_idx + int(0.008 * sr)
    if tail_start < ir_len:
        t = np.arange(ir_len - tail_start, dtype=np.float64) / sr
        decay = np.exp(-6.907755 * t / rt60_s)
        diffuse = rng.normal(0.0, 0.18, size=len(t)) * decay
        # Mild low-pass air absorption on late tail
        b, a = signal.butter(1, min(5500.0 / (sr / 2.0), 0.95), btype="lowpass")
        diffuse = signal.lfilter(b, a, diffuse)
        rir[tail_start:] += diffuse.astype(np.float32)

    energy = float(np.sqrt(np.sum(np.square(rir, dtype=np.float64))))
    if energy > 1e-8:
        rir = (rir / energy).astype(np.float32)
    return rir


def apply_rir(
    wav: np.ndarray,
    rng: np.random.Generator,
    rt60_s: float,
    predelay_ms: float,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Convolve waveform with a synthetic RIR while preserving original length and RMS scale."""
    if len(wav) < 16:
        return wav.astype(np.float32)
    rir = generate_synthetic_rir(rng, rt60_s=rt60_s, predelay_ms=predelay_ms, sr=sr)
    in_rms = _rms(wav)
    wet = signal.fftconvolve(wav.astype(np.float64), rir.astype(np.float64), mode="full")[: len(wav)]
    wet_rms = _rms(wet)
    if in_rms > 1e-6 and wet_rms > 1e-8:
        wet = wet * (in_rms / wet_rms)
    return wet.astype(np.float32)


def generate_noise(
    noise_type: str,
    length: int,
    rng: np.random.Generator,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Synthesize unit-RMS colored, room-hum, or multi-talker babble noise."""
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unknown noise_type: {noise_type!r}")
    if length <= 0:
        return np.zeros(0, dtype=np.float32)

    if noise_type == "white":
        n = rng.normal(0.0, 1.0, size=length)
    elif noise_type == "pink":
        white = rng.normal(0.0, 1.0, size=length)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(length, d=1.0 / sr)
        scale = np.ones_like(freqs)
        nonzero = freqs > 0
        scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
        scale[0] = 0.0
        n = np.fft.irfft(spec * scale, n=length)
    elif noise_type == "brown":
        white = rng.normal(0.0, 1.0, size=length)
        b, a = signal.butter(1, min(35.0 / (sr / 2.0), 0.9), btype="highpass")
        n = signal.lfilter(b, a, np.cumsum(white))
    elif noise_type == "room_hum":
        t = np.arange(length, dtype=np.float64) / sr
        f_mains = float(rng.choice([50.0, 60.0]))
        phase1, phase2, phase3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
        hum = (
            1.0 * np.sin(2.0 * math.pi * f_mains * t + phase1)
            + 0.45 * np.sin(2.0 * math.pi * (2.0 * f_mains) * t + phase2)
            + 0.25 * np.sin(2.0 * math.pi * (3.0 * f_mains) * t + phase3)
        )
        # HVAC low-frequency air rumble (40 - 220 Hz)
        rumble = rng.normal(0.0, 1.0, size=length)
        sos = signal.butter(2, [40.0 / (sr / 2.0), 220.0 / (sr / 2.0)], btype="bandpass", output="sos")
        n = 0.45 * hum + 0.85 * signal.sosfilt(sos, rumble)
    else:  # babble: 6 independent modulated speech-band formant tracks
        t = np.arange(length, dtype=np.float64) / sr
        n = np.zeros(length, dtype=np.float64)
        nyq = sr / 2.0
        for _ in range(6):
            raw = rng.normal(0.0, 1.0, size=length)
            lo = float(rng.uniform(220.0, 550.0))
            hi = float(rng.uniform(1800.0, 3600.0))
            sos = signal.butter(2, [lo / nyq, min(hi / nyq, 0.95)], btype="bandpass", output="sos")
            band = signal.sosfilt(sos, raw)
            mod_hz = float(rng.uniform(2.5, 6.5))
            mod_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            envelope = 0.55 + 0.45 * np.sin(2.0 * math.pi * mod_hz * t + mod_phase)
            n += band * envelope

    rms = _rms(n)
    if rms > 1e-8:
        n = n / rms
    return n.astype(np.float32)


def add_noise_snr(
    wav: np.ndarray,
    noise_type: str,
    snr_db: float,
    rng: np.random.Generator,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Mix synthesized noise at an exact target SNR (in dB)."""
    sig_rms = _rms(wav)
    if sig_rms < 1e-6 or len(wav) == 0:
        return wav.astype(np.float32)
    noise = generate_noise(noise_type, len(wav), rng=rng, sr=sr)
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (wav.astype(np.float32) + noise * float(noise_rms)).astype(np.float32)


def apply_codec_ffmpeg(
    wav: np.ndarray,
    codec: str,
    bitrate: str | None = None,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Transcode waveform through a lossy codec via ffmpeg and decode back to 16 kHz mono."""
    if codec not in CODEC_TYPES:
        raise ValueError(f"Unknown codec: {codec!r}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary is required for codec augmentation but was not found on PATH")
    if len(wav) < 16:
        return wav.astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="fae_codec_") as td:
        td_path = Path(td)
        in_wav = td_path / "in.wav"
        decoded_wav = td_path / "out.wav"
        sf.write(str(in_wav), np.clip(wav, -0.99, 0.99), sr, subtype="PCM_16")

        if codec == "opus":
            br = bitrate or "24k"
            encoded = td_path / "encoded.ogg"
            encode_cmd = [
                ffmpeg_bin, "-y", "-v", "error", "-i", str(in_wav),
                "-c:a", "libopus", "-b:a", br, "-ac", "1", str(encoded),
            ]
        elif codec == "aac":
            br = bitrate or "48k"
            encoded = td_path / "encoded.m4a"
            encode_cmd = [
                ffmpeg_bin, "-y", "-v", "error", "-i", str(in_wav),
                "-c:a", "aac", "-b:a", br, "-ac", "1", str(encoded),
            ]
        else:  # narrowband_8k (G.711 mu-law telephony at 8 kHz)
            encoded = td_path / "encoded_8k.wav"
            encode_cmd = [
                ffmpeg_bin, "-y", "-v", "error", "-i", str(in_wav),
                "-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw", str(encoded),
            ]

        subprocess.run(encode_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        decode_cmd = [
            ffmpeg_bin, "-y", "-v", "error", "-i", str(encoded),
            "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(decoded_wav),
        ]
        subprocess.run(decode_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        out, out_sr = sf.read(str(decoded_wav), dtype="float32")
        if len(out) == 0:
            return wav.astype(np.float32)
        if out.ndim > 1:
            out = out.mean(axis=1)
        if out_sr != sr:
            out = librosa.resample(out, orig_sr=out_sr, target_sr=sr).astype(np.float32)
        return out.astype(np.float32)


def apply_speed_and_pitch(
    wav: np.ndarray,
    speed: float,
    pitch_semitones: float,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Apply independent speed perturbation (0.8-1.25x) and pitch shift (+/-3 st)."""
    out = wav.astype(np.float32)
    if len(out) < 256:
        return out
    n_fft = 1024 if len(out) >= 1024 else max(256, 2 ** int(math.floor(math.log2(len(out)))))
    if abs(speed - 1.0) > 1e-3:
        speed_clamped = float(np.clip(speed, SPEED_RANGE[0], SPEED_RANGE[1]))
        out = librosa.effects.time_stretch(out, rate=speed_clamped, n_fft=n_fft).astype(np.float32)
    if abs(pitch_semitones) > 1e-3 and len(out) >= 256:
        st_clamped = float(np.clip(pitch_semitones, PITCH_RANGE_ST[0], PITCH_RANGE_ST[1]))
        n_fft_pitch = 1024 if len(out) >= 1024 else max(256, 2 ** int(math.floor(math.log2(len(out)))))
        out = librosa.effects.pitch_shift(out, sr=sr, n_steps=st_clamped, n_fft=n_fft_pitch).astype(np.float32)
    return out


def augment_audio(
    wav: np.ndarray,
    seed: int,
    sr: int = TARGET_SR,
    preset: str = "standard",
    enable_codec: bool | None = None,
) -> tuple[np.ndarray, AugmentationSpec]:
    """Deterministically augment a 16 kHz mono speech waveform according to `preset`.

    Presets:
    - "clean_light": Mild gain/speed/pitch jitter (for clean baseline / val consistency)
    - "standard": Full PLAN-v3 augmentation distribution (speed, pitch, RIR, mic EQ, 5-30 dB SNR noise, optional codec)
    - "stress_10db_codec": PLAN-v3 synthetic robustness gate preset (10 dB SNR noise + lossy codec + RIR + mic EQ)
    """
    rng = np.random.default_rng(seed)
    out = np.asarray(wav, dtype=np.float32)
    if out.ndim > 1:
        out = out.mean(axis=1).astype(np.float32)
    if sr != TARGET_SR and len(out) > 0:
        out = librosa.resample(out, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
        sr = TARGET_SR

    if _rms(out) < 1e-5 or len(out) < 32:
        spec = AugmentationSpec(
            preset=preset, speed=1.0, pitch_semitones=0.0,
            rir_rt60_s=None, rir_predelay_ms=None, mic_profile=None,
            noise_type=None, snr_db=None, codec=None, codec_bitrate=None, gain=1.0,
        )
        return out, spec

    if preset == "clean_light":
        speed = float(rng.uniform(0.95, 1.05))
        pitch_st = float(rng.uniform(-0.75, 0.75))
        out = apply_speed_and_pitch(out, speed=speed, pitch_semitones=pitch_st, sr=sr)
        snr_db = float(rng.uniform(26.0, 30.0))
        noise_type = str(rng.choice(["white", "pink"]))
        out = add_noise_snr(out, noise_type=noise_type, snr_db=snr_db, rng=rng, sr=sr)
        gain = float(rng.uniform(0.85, 1.02))
        out = np.clip(out * gain, -0.98, 0.98).astype(np.float32)
        spec = AugmentationSpec(
            preset=preset, speed=round(speed, 4), pitch_semitones=round(pitch_st, 3),
            rir_rt60_s=None, rir_predelay_ms=None, mic_profile=None,
            noise_type=noise_type, snr_db=round(snr_db, 2), codec=None, codec_bitrate=None,
            gain=round(gain, 4),
        )
        return out, spec

    if preset == "stress_10db_codec":
        speed = float(rng.uniform(0.90, 1.12))
        pitch_st = float(rng.uniform(-1.5, 1.5))
        out = apply_speed_and_pitch(out, speed=speed, pitch_semitones=pitch_st, sr=sr)

        rt60_s = float(rng.uniform(0.25, 0.70))
        predelay_ms = float(rng.uniform(4.0, 20.0))
        out = apply_rir(out, rng=rng, rt60_s=rt60_s, predelay_ms=predelay_ms, sr=sr)

        mic_profile = str(rng.choice(MIC_PROFILES))
        out = apply_mic_eq(out, mic_profile, sr=sr)

        noise_type = str(rng.choice(["babble", "pink", "room_hum", "white"]))
        snr_db = STRESS_SNR_DB
        out = add_noise_snr(out, noise_type=noise_type, snr_db=snr_db, rng=rng, sr=sr)

        codec = str(rng.choice(CODEC_TYPES))
        codec_bitrate = (
            str(rng.choice(["16k", "24k"])) if codec == "opus"
            else (str(rng.choice(["32k", "48k"])) if codec == "aac" else "8k_mulaw")
        )
        out = apply_codec_ffmpeg(out, codec=codec, bitrate=codec_bitrate, sr=sr)

        gain = float(rng.uniform(0.82, 0.98))
        out = np.clip(out * gain, -0.98, 0.98).astype(np.float32)
        spec = AugmentationSpec(
            preset=preset, speed=round(speed, 4), pitch_semitones=round(pitch_st, 3),
            rir_rt60_s=round(rt60_s, 3), rir_predelay_ms=round(predelay_ms, 2),
            mic_profile=mic_profile, noise_type=noise_type, snr_db=snr_db,
            codec=codec, codec_bitrate=codec_bitrate, gain=round(gain, 4),
        )
        return out, spec

    if preset != "standard":
        raise ValueError(f"Unknown augmentation preset: {preset!r}")

    # Full PLAN-v3 "standard" training/eval augmentation
    speed = float(rng.uniform(*SPEED_RANGE))
    pitch_st = float(rng.uniform(*PITCH_RANGE_ST))
    out = apply_speed_and_pitch(out, speed=speed, pitch_semitones=pitch_st, sr=sr)

    rt60_s: float | None = None
    predelay_ms: float | None = None
    if rng.random() < 0.70:
        rt60_s = float(rng.uniform(0.15, 0.80))
        predelay_ms = float(rng.uniform(2.0, 24.0))
        out = apply_rir(out, rng=rng, rt60_s=rt60_s, predelay_ms=predelay_ms, sr=sr)

    mic_profile: str | None = None
    if rng.random() < 0.75:
        mic_profile = str(rng.choice(MIC_PROFILES))
        out = apply_mic_eq(out, mic_profile, sr=sr)

    noise_type = str(rng.choice(NOISE_TYPES))
    snr_db = float(rng.uniform(*SNR_RANGE_DB))
    out = add_noise_snr(out, noise_type=noise_type, snr_db=snr_db, rng=rng, sr=sr)

    use_codec = (rng.random() < 0.45) if enable_codec is None else enable_codec
    codec: str | None = None
    codec_bitrate: str | None = None
    if use_codec:
        codec = str(rng.choice(CODEC_TYPES))
        if codec == "opus":
            codec_bitrate = str(rng.choice(["16k", "24k", "32k"]))
        elif codec == "aac":
            codec_bitrate = str(rng.choice(["32k", "48k", "64k"]))
        else:
            codec_bitrate = "8k_mulaw"
        out = apply_codec_ffmpeg(out, codec=codec, bitrate=codec_bitrate, sr=sr)

    gain = float(rng.uniform(0.75, 1.02))
    out = np.clip(out * gain, -0.98, 0.98).astype(np.float32)

    spec = AugmentationSpec(
        preset=preset,
        speed=round(speed, 4),
        pitch_semitones=round(pitch_st, 3),
        rir_rt60_s=round(rt60_s, 3) if rt60_s is not None else None,
        rir_predelay_ms=round(predelay_ms, 2) if predelay_ms is not None else None,
        mic_profile=mic_profile,
        noise_type=noise_type,
        snr_db=round(snr_db, 2),
        codec=codec,
        codec_bitrate=codec_bitrate,
        gain=round(gain, 4),
    )
    return out, spec
