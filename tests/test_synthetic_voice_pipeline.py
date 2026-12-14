"""Unit and integration tests for Phase 3 multi-engine TTS, augmentation, holdout, and gate verification."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from datasets import Audio, load_from_disk

from dataset import audio_augment as aug
from dataset import synthesize_audio as synth
from dataset import tts_engines as tts
from scripts.verify_synthetic_voice_dataset import BENCHMARK_WEAK_AREAS, verify_dataset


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
            # Include paired UK/US locale variants (Sandy, Eddy, Flo, Reed) to test base-name grouping
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Sandy (English (UK))", "Sandy (English (UK))", "en_GB"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Sandy (English (US))", "Sandy (English (US))", "en_US"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Eddy (English (UK))", "Eddy (English (UK))", "en_GB"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Eddy (English (US))", "Eddy (English (US))", "en_US"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Flo (English (UK))", "Flo (English (UK))", "en_GB"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Flo (English (US))", "Flo (English (US))", "en_US"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Daniel (English (UK))", "Daniel (English (UK))", "en_GB"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Samantha (English (US))", "Samantha (English (US))", "en_US"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Rishi (English (India))", "Rishi (English (India))", "en_IN"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Aman", "Aman", "en_IN"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Karen", "Karen", "en_AU"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Moira (English (Ireland))", "Moira (English (Ireland))", "en_IE"),
            tts.SpeakerSpec("macos_say", "macos_say", "macos_say:Tessa (English (South Africa))", "Tessa (English (South Africa))", "en_ZA"),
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


def test_speaker_engine_holdout_zero_overlap_and_val_isolation():
    catalog = _mock_catalog()
    plan = tts.partition_speakers_and_engines(catalog, held_out_engine="piper_vctk", speaker_holdout_frac=0.20, seed=42)

    assert "piper_vctk" not in plan.train_speakers
    assert "piper_vctk" in plan.heldout_speakers
    assert len(plan.heldout_speakers["piper_vctk"]) == 25

    train_ids = plan.all_train_speaker_ids()
    held_ids = plan.all_heldout_speaker_ids()
    assert train_ids.isdisjoint(held_ids)

    # Paired macOS base voice names (e.g., Sandy UK & US) must never straddle train vs heldout
    train_groups = {tts.speaker_group_key(s) for specs in plan.train_speakers.values() for s in specs}
    held_groups = {tts.speaker_group_key(s) for specs in plan.heldout_speakers.values() for s in specs}
    assert train_groups.isdisjoint(held_groups)

    for eng in ("kokoro", "piper_libritts", "macos_say", "espeak_ng"):
        n_trn = len(plan.train_speakers[eng])
        n_hld = len(plan.heldout_speakers[eng])
        assert n_trn > 0 and n_hld > 0
        assert n_trn + n_hld == len(catalog[eng])

    train_assign = tts.assign_speakers_for_split("train", 200, plan, seed=42)
    val_assign = tts.assign_speakers_for_split("val", 100, plan, seed=42)
    test_assign = tts.assign_speakers_for_split("test", 100, plan, seed=42)

    # Both train and val must exclude held-out engine and held-out speakers
    assert all(s.engine != "piper_vctk" for s in train_assign)
    assert all(s.engine != "piper_vctk" for s in val_assign)
    assert all(s.speaker_id in train_ids for s in train_assign)
    assert all(s.speaker_id in train_ids for s in val_assign)

    assert any(s.engine == "piper_vctk" for s in test_assign)
    assert all(s.speaker_id in held_ids for s in test_assign)


def _fake_synth_deterministic(self: tts.WorkerTtsPool, text: str, speaker: tts.SpeakerSpec, seed: int) -> np.ndarray:
    base_hz = 160.0 + (sum(ord(c) for c in speaker.speaker_id) % 120) + (seed % 17)
    t = np.linspace(0.0, 0.45, int(16000 * 0.45), endpoint=False, dtype=np.float32)
    return (0.28 * np.sin(2.0 * np.pi * base_hz * t)).astype(np.float32)


def _make_rows(prefix: str, n: int, include_plan_area: bool = True) -> list[dict[str, Any]]:
    areas = list(BENCHMARK_WEAK_AREAS)
    rows = []
    for i in range(n):
        area = areas[i % len(areas)]
        row: dict[str, Any] = {
            "id": f"{prefix}_{i:05d}",
            "category": "identity",
            "difficulty": "simple",
            "user_text": f"Check {area} status number {i}",
            "expected_tool_calls": [{"name": "x0x_node_status", "arguments": {"action": "status"}}],
            "spoken_reply": "Everything looks healthy.",
            "messages": [
                {"role": "system", "content": "You are Fae."},
                {"role": "user", "content": f"Check {area} status number {i}"},
                {"role": "assistant", "content": "Everything looks healthy."},
            ],
        }
        if include_plan_area:
            row["plan_area"] = area
        rows.append(row)
    return rows


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required for full pipeline verification")
def test_end_to_end_pipeline_and_trainer_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _mock_catalog()
    plan = tts.partition_speakers_and_engines(catalog, held_out_engine="piper_vctk", speaker_holdout_frac=0.20, seed=42)
    monkeypatch.setattr(tts.WorkerTtsPool, "synthesize_raw_16k", _fake_synth_deterministic)

    rows_by_split = {
        "train": _make_rows("train", 120),
        "val": _make_rows("val", 40),
        "test": _make_rows("test", 80),  # 10 per BENCHMARK_WEAK_AREAS (8 areas)
    }

    out_root = tmp_path / "voice_ds"
    audio_dir = out_root / "audio"
    dataset_dir = out_root / "hf_dataset"

    prepared_rows, jobs = synth.prepare_jobs(rows_by_split, audio_dir=audio_dir, plan=plan, seed=42)
    test_jobs = {j["id"]: j for j in jobs if j["split"] == "test"}
    stress_jobs = {j["id"]: j for j in jobs if j["split"] == "stress_10db_codec"}
    assert len(stress_jobs) == len(test_jobs)
    for base_id, base_job in test_jobs.items():
        s_job = stress_jobs[f"stress_{base_id}"]
        assert s_job["speaker"] == base_job["speaker"]
        assert s_job["raw_seed"] == base_job["raw_seed"]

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
        min_unseen_eval=30,
        min_heldout_area_turns=10,
        wav_sample_limit=300,
    )
    assert report["all_gates_passed"], json.dumps(report["gates"], indent=2)
    assert report["thresholds"]["min_train_count"] == 120
    assert report["counts"]["stress_10db_codec"] == 80
    assert report["diversity"]["speaker_overlap"] == []
    assert report["diversity"]["speaker_group_overlap"] == []
    assert report["gates"]["val_leakage_free"] is True

    # Verify trainer/eval loader compatibility (Audio(decode=False) -> BytesIO / path)
    dd = load_from_disk(str(dataset_dir))
    assert set(dd.keys()) == {"train", "val", "test", "stress_10db_codec"}
    test_split = dd["test"].cast_column("audio", Audio(decode=False))
    audio_info = test_split[0]["audio"]
    if audio_info.get("bytes"):
        arr, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
    else:
        arr, sr = sf.read(audio_info["path"], dtype="float32")
    assert sr == 16000 and arr.ndim == 1 and len(arr) > 320
    msgs = [json.loads(m) for m in test_split[0]["messages"]]
    assert msgs[1]["role"] == "user" and isinstance(msgs[1]["content"], list)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("espeak-ng"),
    reason="ffmpeg and espeak-ng required for multiprocess pairing test",
)
def test_multiprocess_stress_pairing_with_workers(tmp_path: Path):
    espeak_specs = tts.build_espeak_ng_speakers()
    catalog = {"espeak_ng": espeak_specs}
    plan = tts.partition_speakers_and_engines(catalog, held_out_engine="espeak_ng", speaker_holdout_frac=0.20, seed=42)
    rows_by_split = {"test": _make_rows("test", 6)}
    out_root = tmp_path / "mp_ds"
    prepared_rows, jobs = synth.prepare_jobs(rows_by_split, audio_dir=out_root / "audio", plan=plan, seed=42)
    run_stats = synth.run_synthesis_jobs(jobs, prepared_rows=prepared_rows, workers=2)
    assert run_stats["total_utterances"] == 12
    for row in prepared_rows["test"]:
        matches = list((out_root / "audio" / "_raw_test_cache").glob(f"{row['id']}.*.wav"))
        assert len(matches) == 1 and matches[0].stat().st_size > 1000
    for s_row in prepared_rows["stress_10db_codec"]:
        assert s_row["aug_spec"]["snr_db"] == 10.0
        assert Path(s_row["audio_path"]).exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required for raw cache invalidation test")
def test_raw_test_cache_keyed_by_speaker_on_catalogue_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tts.WorkerTtsPool, "synthesize_raw_16k", _fake_synth_deterministic)
    rows_by_split = {"test": _make_rows("test", 4)}
    out_root = tmp_path / "rerun_ds"

    cat1 = {"espeak_ng": tts.build_espeak_ng_speakers() or _mock_catalog()["espeak_ng"]}
    plan1 = tts.partition_speakers_and_engines(cat1, held_out_engine="espeak_ng", speaker_holdout_frac=0.20, seed=42)
    prep1, jobs1 = synth.prepare_jobs(rows_by_split, audio_dir=out_root / "audio", plan=plan1, seed=42)
    synth.run_synthesis_jobs(jobs1, prepared_rows=prep1, workers=1)

    # Re-run in the same out_root with a different speaker catalogue (piper_vctk held out)
    cat2 = _mock_catalog()
    plan2 = tts.partition_speakers_and_engines(cat2, held_out_engine="piper_vctk", speaker_holdout_frac=0.20, seed=42)
    prep2, jobs2 = synth.prepare_jobs(rows_by_split, audio_dir=out_root / "audio", plan=plan2, seed=42)
    synth.run_synthesis_jobs(jobs2, prepared_rows=prep2, workers=1)

    test_jobs1 = {j["id"]: j["raw_cache_path"] for j in jobs1 if j["split"] == "test"}
    test_jobs2 = {j["id"]: j["raw_cache_path"] for j in jobs2 if j["split"] == "test"}
    stress_jobs2 = {j["id"]: j["raw_cache_path"] for j in jobs2 if j["split"] == "stress_10db_codec"}
    for tid in test_jobs2:
        if prep1["test"][int(tid.split("_")[1])]["speaker_id"] != prep2["test"][int(tid.split("_")[1])]["speaker_id"]:
            assert test_jobs1[tid] != test_jobs2[tid]
        assert stress_jobs2[f"stress_{tid}"] == test_jobs2[tid]
        assert Path(test_jobs2[tid]).exists()


def test_verifier_fails_when_plan_area_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    catalog = _mock_catalog()
    plan = tts.partition_speakers_and_engines(catalog, held_out_engine="piper_vctk", speaker_holdout_frac=0.20, seed=42)
    monkeypatch.setattr(tts.WorkerTtsPool, "synthesize_raw_16k", _fake_synth_deterministic)

    rows_by_split = {
        "train": _make_rows("train", 20, include_plan_area=False),
        "val": _make_rows("val", 10, include_plan_area=False),
        "test": _make_rows("test", 10, include_plan_area=False),
    }
    out_root = tmp_path / "no_area_ds"
    prepared_rows, jobs = synth.prepare_jobs(rows_by_split, audio_dir=out_root / "audio", plan=plan, seed=42, include_stress_split=False)
    run_stats = synth.run_synthesis_jobs(jobs, prepared_rows=prepared_rows, workers=1)
    synth.write_metadata_manifests(prepared_rows, plan=plan, out_root=out_root, run_stats=run_stats)

    report = verify_dataset(out_root, min_train_count=20, min_unseen_eval=1, min_heldout_area_turns=1)
    assert report["gates"]["heldout_plan_areas_ge_floor"] is False
    assert report["all_gates_passed"] is False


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


def test_real_kokoro_offline_smoke():
    snap = tts.resolve_hf_snapshot(tts.KOKORO_SAFETENSORS_REPO)
    if not snap or not (snap / "kokoro-v1_0.safetensors").exists():
        pytest.skip("Local Kokoro safetensors cache not present")
    pool = tts.WorkerTtsPool()
    kokoro_specs = tts.build_kokoro_speakers()
    w = pool.synthesize_raw_16k("Check x0x node status.", kokoro_specs[0], seed=7)
    assert len(w) > 4000 and float(np.sqrt(np.mean(w**2))) > 1e-3
