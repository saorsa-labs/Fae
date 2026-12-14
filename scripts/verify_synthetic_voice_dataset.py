#!/usr/bin/env python3
"""Verify all PLAN-v3 synthetic-voice gates on a generated voice dataset directory."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Explicit PLAN-v3 weak/core areas derived from BENCHMARKS.md and PLAN-v3.md
PLAN_V3_AREAS: tuple[str, ...] = (
    "identity",
    "contacts/trust",
    "names",
    "DMs",
    "groups/named groups",
    "presence",
    "KV",
    "task lists",
    "files",
    "calls/GUI",
    "riders",
    "ACP/harnesses",
    "ShareGrants",
    "machines/exec",
    "network/discovery",
    "config/ACL",
    "upgrade",
    "history",
    "websocket",
    "AI gateway",
    "MCP tools",
    "multi-step",
)

BENCHMARK_WEAK_AREAS: tuple[str, ...] = (
    "presence",
    "KV",
    "ShareGrants",
    "DMs",
    "calls/GUI",
    "config/ACL",
    "contacts/trust",
    "identity",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _speaker_group(row: dict[str, Any]) -> str:
    sid = str(row.get("speaker_id", ""))
    if row.get("tts_engine") == "macos_say" and sid.startswith("macos_say:"):
        return "macos_say:" + sid.split(":", 1)[1].split(" (", 1)[0].strip()
    return sid


def _check_wav_integrity(
    rows: list[dict[str, Any]],
    sample_limit: int = 0,
) -> dict[str, Any]:
    checked = 0
    bad_files: list[str] = []
    durations: list[float] = []
    step = 1
    if sample_limit > 0 and len(rows) > sample_limit:
        step = max(1, len(rows) // sample_limit)
    for row in rows[::step]:
        wav_path = Path(row["audio_path"])
        if not wav_path.exists() or wav_path.stat().st_size <= 44:
            bad_files.append(str(wav_path))
            continue
        data, sr = sf.read(str(wav_path), dtype="float32")
        if sr != 16000 or data.ndim != 1 or len(data) < 320 or not np.all(np.isfinite(data)):
            bad_files.append(str(wav_path))
            continue
        rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
        if rms < 1e-5:
            bad_files.append(str(wav_path))
            continue
        durations.append(len(data) / 16000.0)
        checked += 1
    return {
        "checked_wavs": checked,
        "bad_wavs": len(bad_files),
        "bad_examples": bad_files[:10],
        "mean_duration_s": round(sum(durations) / max(1, len(durations)), 3),
        "min_duration_s": round(min(durations), 3) if durations else 0.0,
        "max_duration_s": round(max(durations), 3) if durations else 0.0,
    }


def verify_dataset(
    dataset_root: Path,
    min_train_count: int = 10000,
    min_engines: int = 4,
    min_engine_families: int = 4,
    min_speakers: int = 60,
    min_accents: int = 6,
    min_unseen_eval: int = 200,
    min_heldout_area_turns: int = 40,
    wav_sample_limit: int = 500,
) -> dict[str, Any]:
    """Audit generated metadata and WAV files against all PLAN-v3 synthetic-voice gates."""
    meta_dir = dataset_root / "metadata"
    manifest_path = meta_dir / "synthesis_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val", "test", "stress_10db_codec"):
        rows = _load_jsonl(meta_dir / f"{split}.jsonl")
        if rows:
            splits[split] = rows

    train_rows = splits.get("train", [])
    val_rows = splits.get("val", [])
    test_rows = splits.get("test", [])
    stress_rows = splits.get("stress_10db_codec", [])
    all_rows = train_rows + val_rows + test_rows + stress_rows

    train_val_rows = train_rows + val_rows
    test_eval_rows = test_rows + stress_rows

    train_speakers = {r["speaker_id"] for r in train_rows}
    val_speakers = {r["speaker_id"] for r in val_rows}
    train_val_speakers = train_speakers | val_speakers
    test_speakers = {r["speaker_id"] for r in test_eval_rows}
    speaker_overlap = sorted(train_val_speakers & test_speakers)

    train_val_groups = {_speaker_group(r) for r in train_val_rows}
    test_groups = {_speaker_group(r) for r in test_eval_rows}
    speaker_group_overlap = sorted(train_val_groups & test_groups)

    all_engines = sorted({r["tts_engine"] for r in all_rows})
    all_families = sorted({r["tts_engine_family"] for r in all_rows})
    all_speakers = sorted({r["speaker_id"] for r in all_rows})
    all_accents = sorted({r["accent"] for r in all_rows})

    held_out_engine = manifest.get("held_out_engine", "")
    train_engines = sorted({r["tts_engine"] for r in train_rows})
    val_engines = sorted({r["tts_engine"] for r in val_rows})
    test_engines = sorted({r["tts_engine"] for r in test_rows})
    held_out_engines_actual = sorted(set(test_engines) - set(train_engines) - set(val_engines))

    if held_out_engine:
        held_out_engine_ok = (
            held_out_engine in held_out_engines_actual
            and held_out_engine not in train_engines
            and held_out_engine not in val_engines
        )
    else:
        held_out_engine_ok = len(held_out_engines_actual) >= 1

    val_leakage_free = (
        (held_out_engine not in val_engines if held_out_engine else True)
        and val_speakers.isdisjoint(test_speakers)
    )

    # Augmentation coverage across train + test
    aug_rows = train_rows + test_rows
    speeds = [float(r["aug_spec"]["speed"]) for r in aug_rows if r.get("aug_spec")]
    pitches = [float(r["aug_spec"]["pitch_semitones"]) for r in aug_rows if r.get("aug_spec")]
    snrs = [
        float(r["aug_spec"]["snr_db"])
        for r in aug_rows
        if r.get("aug_spec") and r["aug_spec"].get("snr_db") is not None
    ]
    rirs = [r for r in aug_rows if r.get("aug_spec") and r["aug_spec"].get("rir_rt60_s") is not None]
    mics = Counter(r["aug_spec"]["mic_profile"] for r in aug_rows if r.get("aug_spec") and r["aug_spec"].get("mic_profile"))
    codecs = Counter(r["aug_spec"]["codec"] for r in aug_rows if r.get("aug_spec") and r["aug_spec"].get("codec"))
    noises = Counter(r["aug_spec"]["noise_type"] for r in aug_rows if r.get("aug_spec") and r["aug_spec"].get("noise_type"))

    # Stress split validation (safe against missing snr_db)
    stress_ok = (
        len(stress_rows) >= min_unseen_eval
        and all(r.get("aug_preset") == "stress_10db_codec" for r in stress_rows)
        and all(
            r.get("aug_spec", {}).get("snr_db") is not None
            and abs(float(r["aug_spec"]["snr_db"]) - 10.0) < 1e-3
            for r in stress_rows
        )
        and all(r.get("aug_spec", {}).get("codec") in ("opus", "aac", "narrowband_8k") for r in stress_rows)
    )

    # Unseen-speaker & held-out-engine counts on test
    unseen_speaker_test = sum(1 for r in test_rows if r["speaker_id"] not in train_val_speakers)
    held_out_engine_test = sum(1 for r in test_rows if r["tts_engine"] in held_out_engines_actual)

    # Plan-area coverage on TEST ONLY (never passes when plan_area is missing on any test row)
    area_test = Counter(r.get("plan_area", "") for r in test_rows if r.get("plan_area"))
    missing_plan_area_test = sum(1 for r in test_rows if not r.get("plan_area"))
    areas_below_floor = {k: v for k, v in sorted(area_test.items()) if v < min_heldout_area_turns}
    weak_area_counts = {a: int(area_test.get(a, 0)) for a in BENCHMARK_WEAK_AREAS}
    weak_areas_below_floor = {a: c for a, c in weak_area_counts.items() if c < min_heldout_area_turns}

    # Check speaker holdout per train engine (train vs test)
    per_engine_holdout: dict[str, dict[str, int]] = {}
    for eng in train_engines:
        trn_e = {r["speaker_id"] for r in train_rows if r["tts_engine"] == eng}
        tst_e = {r["speaker_id"] for r in test_rows if r["tts_engine"] == eng}
        per_engine_holdout[eng] = {"train_speakers": len(trn_e), "heldout_speakers": len(tst_e)}

    wav_integrity = _check_wav_integrity(all_rows, sample_limit=wav_sample_limit)

    hf_dir = dataset_root / "hf_dataset"
    hf_exists = (hf_dir / "dataset_dict.json").exists()

    gates = {
        "train_count_ge_min": len(train_rows) >= min_train_count,
        "distinct_engines_ge_min": len(all_engines) >= min_engines,
        "distinct_engine_families_ge_min": len(all_families) >= min_engine_families,
        "distinct_speakers_ge_min": len(all_speakers) >= min_speakers,
        "distinct_accents_ge_min": len(all_accents) >= min_accents,
        "full_engine_held_out": held_out_engine_ok,
        "val_leakage_free": val_leakage_free,
        "zero_speaker_overlap": len(speaker_overlap) == 0 and len(speaker_group_overlap) == 0,
        "per_train_engine_has_heldout_speakers": all(v["heldout_speakers"] >= 1 for v in per_engine_holdout.values()),
        "speed_range_covered": bool(speeds) and min(speeds) <= 0.85 and max(speeds) >= 1.20,
        "pitch_range_covered": bool(pitches) and min(pitches) <= -2.5 and max(pitches) >= 2.5,
        "noise_snr_range_covered": bool(snrs) and min(snrs) <= 8.0 and max(snrs) >= 27.0,
        "rir_present": len(rirs) > 0,
        "mic_profiles_covered": len(mics) >= 4,
        "codecs_all_present": {"opus", "aac", "narrowband_8k"} <= set(codecs.keys()),
        "stress_10db_codec_valid": stress_ok,
        "unseen_speaker_test_ge_min": unseen_speaker_test >= min_unseen_eval,
        "held_out_engine_test_ge_min": held_out_engine_test >= min_unseen_eval,
        "heldout_plan_areas_ge_floor": (
            len(area_test) > 0
            and missing_plan_area_test == 0
            and len(areas_below_floor) == 0
            and len(weak_areas_below_floor) == 0
        ),
        "wav_integrity_ok": wav_integrity["bad_wavs"] == 0 and wav_integrity["checked_wavs"] > 0,
        "hf_dataset_saved": hf_exists,
    }

    all_passed = all(gates.values())
    return {
        "all_gates_passed": all_passed,
        "thresholds": {
            "min_train_count": min_train_count,
            "min_engines": min_engines,
            "min_engine_families": min_engine_families,
            "min_speakers": min_speakers,
            "min_accents": min_accents,
            "min_unseen_eval": min_unseen_eval,
            "min_heldout_area_turns": min_heldout_area_turns,
            "wav_sample_limit": wav_sample_limit,
        },
        "gates": gates,
        "counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
            "stress_10db_codec": len(stress_rows),
            "total": len(all_rows),
            "unseen_speaker_test_turns": unseen_speaker_test,
            "held_out_engine_test_turns": held_out_engine_test,
        },
        "diversity": {
            "engines": all_engines,
            "engine_families": all_families,
            "held_out_engines": held_out_engines_actual,
            "total_speakers": len(all_speakers),
            "train_speakers": len(train_speakers),
            "val_speakers": len(val_speakers),
            "eval_speakers": len(test_speakers),
            "speaker_overlap": speaker_overlap,
            "speaker_group_overlap": speaker_group_overlap,
            "per_engine_holdout": per_engine_holdout,
            "accents": all_accents,
            "engine_counts_by_split": {
                sp: dict(sorted(Counter(r["tts_engine"] for r in rows).items())) for sp, rows in splits.items()
            },
            "accent_counts": dict(sorted(Counter(r["accent"] for r in all_rows).items())),
        },
        "augmentation_summary": {
            "speed_min": min(speeds) if speeds else None,
            "speed_max": max(speeds) if speeds else None,
            "pitch_min": min(pitches) if pitches else None,
            "pitch_max": max(pitches) if pitches else None,
            "snr_min": min(snrs) if snrs else None,
            "snr_max": max(snrs) if snrs else None,
            "rir_count": len(rirs),
            "mic_profiles": dict(sorted(mics.items())),
            "codecs": dict(sorted(codecs.items())),
            "noise_types": dict(sorted(noises.items())),
        },
        "test_plan_areas": dict(sorted(area_test.items())),
        "missing_plan_area_test": missing_plan_area_test,
        "weak_area_test_counts": weak_area_counts,
        "areas_below_floor": areas_below_floor,
        "weak_areas_below_floor": weak_areas_below_floor,
        "wav_integrity": wav_integrity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PLAN-v3 synthetic-voice gates")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-train-count", type=int, default=10000)
    parser.add_argument("--min-unseen-eval", type=int, default=200)
    parser.add_argument("--min-area-turns", type=int, default=40)
    parser.add_argument("--wav-sample-limit", type=int, default=500)
    args = parser.parse_args()

    report = verify_dataset(
        args.dataset_root,
        min_train_count=args.min_train_count,
        min_unseen_eval=args.min_unseen_eval,
        min_heldout_area_turns=args.min_area_turns,
        wav_sample_limit=args.wav_sample_limit,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not report["all_gates_passed"]:
        failed = [k for k, v in report["gates"].items() if not v]
        print(f"FAILED GATES: {failed}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
