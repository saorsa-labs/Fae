"""Unit and integration tests for Phase 3 multi-engine TTS, augmentation, holdout, and gate verification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from dataset import audio_augment as aug
from dataset import synthesize_audio as synth
from dataset import tts_engines as tts
from scripts.verify_synthetic_voice_dataset import verify_dataset


def _sine_speech_like(duration_s: float = 0.8, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)
    wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)) * env
    return wav.astype(np.float32)


def test_audio_augment_deterministic_and_presets():
    wav = _sine_speech_like(0.8)
    out1, spec1 = aug.augment_audio(wav, seed=12345, preset="standard", enable_codec=False)
    out2, spec2 = aug.augment_audio(wav, seed=12345, preset="standard", enable_codec=False)
    assert spec1 == spec2
    assert np.allclose(out1, out2)
    assert aug.SPEED_RANGE[0] <= spec1.speed <= aug.SPEED_RANGE[1]
    assert aug.PITCH_RANGE_ST[0] <= spec1.pitch_semitones <= aug.PITCH_RANGE_ST[1]
    assert aug.SNR_RANGE_DB[0] <= float(spec1.snr_db) <= aug.SNR_RANGE_DB[1]

    out_clean, spec_clean = aug.augment_audio(wav, seed=7, preset="clean_light")
    assert spec_clean.preset == "clean_light"
    assert spec_clean.codec is None
    assert len(out_clean) > 100


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required for codec tests")
def test_audio_augment_stress_10db_codec_and_all_codecs():
    wav = _sine_speech_like(0.7)
    for codec in aug.CODEC_TYPES:
        coded = aug.apply_codec_ffmpeg(wav, codec=codec)
        assert coded.dtype == np.float32
        assert len(coded) > 100
        assert np.all(np.isfinite(coded))

    for seed in range(10, 16):
        out, spec = aug.augment_audio(wav, seed=seed, preset="stress_10db_codec")
        assert spec.preset == "stress_10db_codec"
        assert spec.snr_db == 10.0
        assert spec.codec in aug.CODEC_TYPES
        assert spec.rir_rt60_s is not None
        assert spec.mic_profile in aug.MIC_PROFILES
        assert len(out) > 100


def test_audio_augment_short_waveform_and_filters():
    short_wav = _sine_speech_like(0.03)  # 480 samples < 1024
    stretched = aug.apply_speed_and_pitch(short_wav, speed=1.2, pitch_semitones=2.0)
    assert len(stretched) > 100
    assert np.all(np.isfinite(stretched))

    wav = _sine_speech_like(0.5)
    for prof in aug.MIC_PROFILES:
        eq = aug.apply_mic_eq(wav, prof)
        assert eq.shape == wav.shape
    for nt in aug.NOISE_TYPES:
        noisy = aug.add_noise_snr(wav, nt, snr_db=10.0, rng=np.random.default_rng(1))
        assert noisy.shape == wav.shape


def _mock_catalog() -> dict[str, list[tts.SpeakerSpec]]:
    return {
        "kokoro": [
            tts.SpeakerSpec("kokoro", "kokoro", f"kokoro:v{i}", f"v{i}", "en_US" if i < 12 else "en_GB")
            for i in range(20)
        ],
        "piper_vctk": [
            tts.SpeakerSpec("piper_vctk", "piper_vits", f"piper_vctk:p{i}", f"p{i}", "en_GB", sid=i)
            for i in range(25)
        ],
        "piper_libritts": [
            tts.SpeakerSpec("piper_libritts", "piper_vits", f"piper_libritts:l{i}", f"l{i}", "en_US", sid=i)
            for i in range(25)
        ],
        "macos_say": [
            tts.SpeakerSpec(
                "macos_say",
                "macos_say",
                f"macos_say:m{i}",
                f"m{i}",
                ["en_US", "en_GB", "en_AU", "en_IE", "en_IN", "en_ZA"][i % 6],
            )
            for i in range(18)
        ],
        "espeak_ng": [
            tts.SpeakerSpec(
                "espeak_ng",
                "espeak_ng",
                f"espeak_ng:e{i}",
                f"e{i}",
                ["en_US", "en_GB", "en_SC", "en_029"][i % 4],
            )
            for i in range(8)
        ],
    }


def test_speaker_engine_holdout_zero_overlap():
    catalog = _mock_catalog()
    plan = tts.partition_speakers_and_engines(catalog, held_out_engine="piper_vctk", speaker_holdout_frac=0.20, seed=42)

    assert "piper_vctk" not in plan.train_speakers
    assert "piper_vctk" in plan.heldout_speakers
    assert len(plan.heldout_speakers["piper_vctk"]) == 25

    train_ids = plan.all_train_speaker_ids()
    held_ids = plan.all_heldout_speaker_ids()
    assert train_ids.isdisjoint(held_ids)

    for eng in ("kokoro", "piper_libritts", "macos_say", "espeak_ng"):
        n_trn = len(plan.train_speakers[eng])
        n_hld = len(plan.heldout_speakers[eng])
        assert n_trn > 0 and n_hld > 0
        assert n_trn + n_hld == len(catalog[eng])

    train_assign = tts.assign_speakers_for_split("train", 200, plan, seed=42)
    test_assign = tts.assign_speakers_for_split("test", 100, plan, seed=42)
    assert all(s.engine != "piper_vctk" for s in train_assign)
    assert all(s.speaker_id in train_ids for s in train_assign)
    assert any(s.engine == "piper_vctk" for s in test_assign)
    assert all(s.speaker_id in held_ids for s in test_assign)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required for full pipeline verification")
def test_end_to_end_pipeline_and_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _mock_catalog()
    plan = tts.partition_speakers_and_engines(catalog, held_out_engine="piper_vctk", speaker_holdout_frac=0.20, seed=42)

    def fake_synth(self: tts.WorkerTtsPool, text: str, speaker: tts.SpeakerSpec, seed: int) -> np.ndarray:
        base_hz = 160.0 + (hash(speaker.speaker_id) % 120)
        t = np.linspace(0.0, 0.45, int(16000 * 0.45), endpoint=False, dtype=np.float32)
        return (0.28 * np.sin(2.0 * np.pi * base_hz * t)).astype(np.float32)

    monkeypatch.setattr(tts.WorkerTtsPool, "synthesize_raw_16k", fake_synth)

    def make_rows(prefix: str, n: int) -> list[dict[str, Any]]:
        areas = ["identity", "presence", "DMs", "riders"]
        rows = []
        for i in range(n):
            area = areas[i % len(areas)]
            rows.append({
                "id": f"{prefix}_{i:05d}",
                "category": "identity",
                "plan_area": area,
                "difficulty": "simple",
                "user_text": f"Check {area} status number {i}",
                "expected_tool_calls": [{"name": "x0x_node_status", "arguments": {"action": "status"}}],
                "spoken_reply": "Everything looks healthy.",
                "messages": [
                    {"role": "system", "content": "You are Fae."},
                    {"role": "user", "content": f"Check {area} status number {i}"},
                    {"role": "assistant", "content": "Everything looks healthy."},
                ],
            })
        return rows

    rows_by_split = {
        "train": make_rows("train", 120),
        "val": make_rows("val", 40),
        "test": make_rows("test", 40),
    }

    out_root = tmp_path / "voice_ds"
    audio_dir = out_root / "audio"
    dataset_dir = out_root / "hf_dataset"

    prepared_rows, jobs = synth.prepare_jobs(rows_by_split, audio_dir=audio_dir, plan=plan, seed=42)
    test_jobs = {j["id"]: j["speaker"] for j in jobs if j["split"] == "test"}
    stress_jobs = {j["id"]: j["speaker"] for j in jobs if j["split"] == "stress_10db_codec"}
    assert len(stress_jobs) == len(test_jobs)
    for base_id, base_spk in test_jobs.items():
        assert stress_jobs[f"stress_{base_id}"] == base_spk
    run_stats = synth.run_synthesis_jobs(jobs, prepared_rows=prepared_rows, workers=1)
    synth.write_metadata_manifests(prepared_rows, plan=plan, out_root=out_root, run_stats=run_stats)
    synth.build_hf_dataset_dict(prepared_rows, dataset_dir)

    report = verify_dataset(
        out_root,
        min_train_count=120,
        min_engines=5,
        min_engine_families=4,
        min_speakers=60,
        min_accents=6,
        min_unseen_eval=15,
        min_heldout_area_turns=15,
        wav_sample_limit=200,
    )
    assert report["all_gates_passed"], json.dumps(report["gates"], indent=2)
    assert report["counts"]["stress_10db_codec"] == 40
    assert report["diversity"]["speaker_overlap"] == []
    assert Path(prepared_rows["test"][0]["audio_path"]).exists()
    data, sr = sf.read(prepared_rows["test"][0]["audio_path"], dtype="float32")
    assert sr == 16000 and data.ndim == 1


@pytest.mark.skipif(not shutil.which("say") or not shutil.which("espeak-ng"), reason="macOS say and espeak-ng required")
def test_real_macos_say_and_espeak_ng_smoke():
    pool = tts.WorkerTtsPool()
    say_specs = tts.build_macos_say_speakers()
    espeak_specs = tts.build_espeak_ng_speakers()
    assert len(say_specs) >= 20
    assert len({s.accent for s in say_specs}) >= 6
    assert len(espeak_specs) >= 6

    w1 = pool.synthesize_raw_16k("Check x0x node status.", say_specs[0], seed=1)
    w2 = pool.synthesize_raw_16k("Check x0x node status.", espeak_specs[0], seed=2)
    assert len(w1) > 4000 and float(np.sqrt(np.mean(w1**2))) > 1e-3
    assert len(w2) > 4000 and float(np.sqrt(np.mean(w2**2))) > 1e-3
