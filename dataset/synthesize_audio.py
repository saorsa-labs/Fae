#!/usr/bin/env python3
"""Multi-engine synthetic 16 kHz mono WAV pipeline, augmentation, holdout splits, and HF DatasetDict builder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from dataset.audio_augment import TARGET_SR, augment_audio
from dataset.tts_engines import (
    HELD_OUT_ENGINE,
    SpeakerSpec,
    SplitSpeakerPlan,
    WorkerTtsPool,
    assign_speakers_for_split,
    build_speaker_catalog,
    partition_speakers_and_engines,
)

_WORKER_TTS: WorkerTtsPool | None = None


def _init_worker(sherpa_threads: int) -> None:
    global _WORKER_TTS
    _WORKER_TTS = WorkerTtsPool(sherpa_threads=sherpa_threads)


def _deterministic_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def _pick_aug_preset(split_name: str, row_id: str, raw_seed: int) -> str:
    if split_name == "stress_10db_codec":
        return "stress_10db_codec"
    if split_name == "test":
        return "standard"
    # train and val: 90% full PLAN-v3 standard, 10% clean_light baseline
    return "clean_light" if (raw_seed % 10 == 0) else "standard"


def _synth_and_augment_one(job: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_TTS
    if _WORKER_TTS is None:
        _WORKER_TTS = WorkerTtsPool(sherpa_threads=2)

    out_wav = Path(job["audio_path"])
    meta_path = out_wav.with_suffix(".meta.json")
    speaker = SpeakerSpec(**job["speaker"])
    seed = int(job["seed"])
    raw_seed = int(job.get("raw_seed", seed))

    if out_wav.exists() and out_wav.stat().st_size > 1000 and meta_path.exists():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                cached_meta.get("speaker_id") == speaker.speaker_id
                and cached_meta.get("aug_preset") == job["aug_preset"]
                and cached_meta.get("seed") == seed
                and cached_meta.get("raw_seed") == raw_seed
            ):
                return cached_meta
        except Exception:
            pass

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_cache_wav = Path(job["raw_cache_path"]) if job.get("raw_cache_path") else None
    if raw_cache_wav and raw_cache_wav.exists() and raw_cache_wav.stat().st_size > 1000:
        raw_wav, raw_sr = sf.read(str(raw_cache_wav), dtype="float32")
        if raw_sr != TARGET_SR:
            from dataset.tts_engines import _resample_to_16k

            raw_wav = _resample_to_16k(raw_wav, raw_sr)
    else:
        if job.get("require_raw_cache"):
            raise FileNotFoundError(
                f"Paired raw test recording missing for stress job {job['id']}: {raw_cache_wav}"
            )
        raw_wav = _WORKER_TTS.synthesize_raw_16k(job["user_text"], speaker=speaker, seed=raw_seed)
        if len(raw_wav) < 320:
            raise RuntimeError(
                f"TTS synthesis produced <320 samples ({len(raw_wav)}) for {job['id']} ({speaker.speaker_id})"
            )
        if raw_cache_wav is not None:
            raw_cache_wav.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = raw_cache_wav.with_name(f".{raw_cache_wav.name}.{os.getpid()}.tmp.wav")
            sf.write(str(tmp_cache), np.clip(raw_wav, -0.98, 0.98), TARGET_SR, subtype="PCM_16")
            os.replace(tmp_cache, raw_cache_wav)

    aug_wav, aug_spec = augment_audio(
        raw_wav,
        seed=seed ^ 0xA5A5A5A5,
        sr=TARGET_SR,
        preset=job["aug_preset"],
    )
    tmp_out = out_wav.with_name(f".{out_wav.name}.{os.getpid()}.tmp.wav")
    sf.write(str(tmp_out), aug_wav, TARGET_SR, subtype="PCM_16")
    os.replace(tmp_out, out_wav)

    result = {
        "id": job["id"],
        "split": job["split"],
        "audio_path": str(out_wav),
        "duration_s": round(len(aug_wav) / TARGET_SR, 3),
        "seed": seed,
        "raw_seed": raw_seed,
        "tts_engine": speaker.engine,
        "tts_engine_family": speaker.engine_family,
        "speaker_id": speaker.speaker_id,
        "accent": speaker.accent,
        "is_held_out_engine": bool(job["is_held_out_engine"]),
        "is_held_out_speaker": bool(job["is_held_out_speaker"]),
        "aug_preset": job["aug_preset"],
        "aug_spec": aug_spec.to_dict(),
    }
    tmp_meta = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.tmp")
    tmp_meta.write_text(json.dumps(result) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return result


def prepare_jobs(
    rows_by_split: dict[str, list[dict[str, Any]]],
    audio_dir: Path,
    plan: SplitSpeakerPlan,
    seed: int = 42,
    include_stress_split: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Attach speaker, engine, and augmentation specs to every row across all splits."""
    prepared_rows: dict[str, list[dict[str, Any]]] = {}
    jobs: list[dict[str, Any]] = []
    heldout_sids = plan.all_heldout_speaker_ids()

    raw_test_cache_dir = audio_dir / "_raw_test_cache"

    for split_name, rows in rows_by_split.items():
        speakers = assign_speakers_for_split(split_name, len(rows), plan=plan, seed=seed)
        out_rows: list[dict[str, Any]] = []
        for idx, (row, spk) in enumerate(zip(rows, speakers)):
            row_copy = dict(row)
            row_id = str(row_copy.get("id") or f"{split_name}_{idx:05d}")
            row_copy["id"] = row_id
            out_wav = audio_dir / split_name / f"{row_id}.wav"
            raw_seed = _deterministic_seed(f"{seed}:{split_name}:{row_id}")
            preset = _pick_aug_preset(split_name, row_id, raw_seed)

            row_copy["audio_path"] = str(out_wav)
            row_copy["tts_engine"] = spk.engine
            row_copy["tts_engine_family"] = spk.engine_family
            row_copy["speaker_id"] = spk.speaker_id
            row_copy["accent"] = spk.accent
            row_copy["is_held_out_engine"] = spk.engine == plan.held_out_engine
            row_copy["is_held_out_speaker"] = spk.speaker_id in heldout_sids
            row_copy["aug_preset"] = preset
            out_rows.append(row_copy)

            raw_cache_path = None
            if split_name == "test":
                cache_tag = hashlib.sha256(
                    f"{spk.speaker_id}:{raw_seed}:{row_copy['user_text']}".encode("utf-8")
                ).hexdigest()[:12]
                raw_cache_path = str(raw_test_cache_dir / f"{row_id}.{cache_tag}.wav")
            jobs.append({
                "id": row_id,
                "split": split_name,
                "user_text": row_copy["user_text"],
                "audio_path": str(out_wav),
                "raw_cache_path": raw_cache_path,
                "require_raw_cache": False,
                "speaker": spk.to_dict(),
                "seed": raw_seed,
                "raw_seed": raw_seed,
                "aug_preset": preset,
                "is_held_out_engine": spk.engine == plan.held_out_engine,
                "is_held_out_speaker": spk.speaker_id in heldout_sids,
            })
        prepared_rows[split_name] = out_rows

    if include_stress_split and "test" in prepared_rows:
        test_jobs_by_id = {j["id"]: j for j in jobs if j["split"] == "test"}
        stress_rows: list[dict[str, Any]] = []
        for base_row in prepared_rows["test"]:
            s_row = dict(base_row)
            base_id = base_row["id"]
            s_id = f"stress_{base_id}"
            s_row["id"] = s_id
            s_row["aug_preset"] = "stress_10db_codec"
            out_wav = audio_dir / "stress_10db_codec" / f"{s_id}.wav"
            s_row["audio_path"] = str(out_wav)
            stress_rows.append(s_row)

            aug_seed = _deterministic_seed(f"{seed}:stress_10db_codec:{base_id}")
            base_job = test_jobs_by_id[base_id]
            jobs.append({
                "id": s_id,
                "split": "stress_10db_codec",
                "user_text": base_row["user_text"],
                "audio_path": str(out_wav),
                "raw_cache_path": base_job["raw_cache_path"],
                "require_raw_cache": True,
                "speaker": dict(base_job["speaker"]),
                "seed": aug_seed,
                "raw_seed": int(base_job["raw_seed"]),
                "aug_preset": "stress_10db_codec",
                "is_held_out_engine": base_row["is_held_out_engine"],
                "is_held_out_speaker": base_row["is_held_out_speaker"],
            })
        prepared_rows["stress_10db_codec"] = stress_rows

    return prepared_rows, jobs


def run_synthesis_jobs(
    jobs: list[dict[str, Any]],
    prepared_rows: dict[str, list[dict[str, Any]]],
    workers: int = 8,
    sherpa_threads: int = 2,
) -> dict[str, Any]:
    """Execute primary synthesis first, then paired stress jobs using the cached test WAVs."""
    t0 = time.perf_counter()
    results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    primary_jobs = [j for j in jobs if j["split"] != "stress_10db_codec"]
    stress_jobs = [j for j in jobs if j["split"] == "stress_10db_codec"]
    total = len(jobs)

    if workers <= 1:
        _init_worker(sherpa_threads)
        done = 0
        for batch in (primary_jobs, stress_jobs):
            for job in batch:
                res = _synth_and_augment_one(job)
                results_by_key[(res["split"], res["id"])] = res
                done += 1
                if done % 200 == 0 or done == total:
                    elapsed = max(0.01, time.perf_counter() - t0)
                    print(
                        f"[synth] {done}/{total} wavs ({done/elapsed:.2f} utt/s, elapsed {elapsed:.1f}s)",
                        flush=True,
                    )
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(sherpa_threads,)) as pool:
            done = 0
            for batch in (primary_jobs, stress_jobs):
                if not batch:
                    continue
                futs = [pool.submit(_synth_and_augment_one, j) for j in batch]
                for fut in as_completed(futs):
                    res = fut.result()
                    results_by_key[(res["split"], res["id"])] = res
                    done += 1
                    if done % 250 == 0 or done == total:
                        elapsed = max(0.01, time.perf_counter() - t0)
                        print(
                            f"[synth] {done}/{total} wavs ({done/elapsed:.2f} utt/s, elapsed {elapsed:.1f}s)",
                            flush=True,
                        )

    for split_name, rows in prepared_rows.items():
        for row in rows:
            res = results_by_key[(split_name, row["id"])]
            row["duration_s"] = res["duration_s"]
            row["aug_spec"] = res["aug_spec"]

    elapsed = max(0.01, time.perf_counter() - t0)
    return {
        "total_utterances": len(jobs),
        "elapsed_s": round(elapsed, 2),
        "throughput_utt_per_s": round(len(jobs) / elapsed, 3),
    }


def write_metadata_manifests(
    prepared_rows: dict[str, list[dict[str, Any]]],
    plan: SplitSpeakerPlan,
    out_root: Path,
    run_stats: dict[str, Any],
) -> None:
    """Persist per-split JSONL metadata and holdout plan summary."""
    meta_dir = out_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in prepared_rows.items():
        out_jsonl = meta_dir / f"{split_name}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    plan_doc = {
        "held_out_engine": plan.held_out_engine,
        "speaker_holdout_frac": plan.speaker_holdout_frac,
        "train_speaker_counts": {k: len(v) for k, v in sorted(plan.train_speakers.items())},
        "heldout_speaker_counts": {k: len(v) for k, v in sorted(plan.heldout_speakers.items())},
        "train_speakers": sorted(plan.all_train_speaker_ids()),
        "heldout_speakers": sorted(plan.all_heldout_speaker_ids()),
        "run_stats": run_stats,
    }
    (meta_dir / "synthesis_manifest.json").write_text(json.dumps(plan_doc, indent=2) + "\n", encoding="utf-8")


def build_hf_dataset_dict(rows_by_split: dict[str, list[dict[str, Any]]], out_dataset_dir: Path) -> None:
    """Save 16 kHz mono audio + ChatML trajectories + provenance as an HF DatasetDict."""
    from datasets import Audio, Dataset, DatasetDict

    ds_dict: dict[str, Dataset] = {}
    for split, rows in rows_by_split.items():
        records = []
        for r in rows:
            msgs = []
            for m in r["messages"]:
                if m["role"] == "user":
                    msgs.append(
                        json.dumps({
                            "role": "user",
                            "content": [
                                {"type": "audio", "audio": r["audio_path"]},
                                {"type": "text", "text": r["user_text"]},
                            ],
                        })
                    )
                else:
                    msgs.append(json.dumps(m))
            records.append({
                "id": r["id"],
                "audio": r["audio_path"],
                "messages": msgs,
                "user_text": r["user_text"],
                "category": r.get("category", ""),
                "plan_area": r.get("plan_area", ""),
                "difficulty": r.get("difficulty", ""),
                "expected_tool_calls": json.dumps(r["expected_tool_calls"]),
                "spoken_reply": r["spoken_reply"],
                "tts_engine": r["tts_engine"],
                "tts_engine_family": r["tts_engine_family"],
                "speaker_id": r["speaker_id"],
                "accent": r["accent"],
                "is_held_out_engine": bool(r["is_held_out_engine"]),
                "is_held_out_speaker": bool(r["is_held_out_speaker"]),
                "aug_preset": r["aug_preset"],
                "aug_spec": json.dumps(r["aug_spec"]),
            })
        ds = Dataset.from_list(records).cast_column("audio", Audio(sampling_rate=TARGET_SR))
        ds_dict[split] = ds

    dd = DatasetDict(ds_dict)
    out_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(str(out_dataset_dir))
    print(f"Saved Hugging Face DatasetDict to {out_dataset_dir}: { {k: len(v) for k, v in dd.items()} }", flush=True)


def _load_trajectories(traj_dir: Path, splits: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in splits:
        p = traj_dir / f"{split}.jsonl"
        if p.exists():
            rows_by_split[split] = [
                json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
    return rows_by_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-engine synthetic voice pipeline for x0x-Fae")
    parser.add_argument("--traj-dir", type=Path, default=Path("data/trajectories"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/r3_voice_dataset"))
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--held-out-engine", default=HELD_OUT_ENGINE)
    parser.add_argument("--speaker-holdout-frac", type=float, default=0.20)
    parser.add_argument("--piper-libritts-speakers", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 8))
    parser.add_argument("--sherpa-threads", type=int, default=2)
    parser.add_argument("--benchmark-n", type=int, default=0, help="If >0, synthesize only N utterances for throughput benchmark")
    parser.add_argument("--skip-stress-split", action="store_true")
    parser.add_argument("--skip-hf-dataset", action="store_true")
    args = parser.parse_args()

    audio_dir = args.audio_dir or (args.out_dir / "audio")
    dataset_dir = args.dataset_dir or (args.out_dir / "hf_dataset")

    catalog = build_speaker_catalog(piper_libritts_max_speakers=args.piper_libritts_speakers)
    plan = partition_speakers_and_engines(
        catalog,
        held_out_engine=args.held_out_engine,
        speaker_holdout_frac=args.speaker_holdout_frac,
        seed=args.seed,
    )
    print(
        f"Discovered {len(catalog)} TTS engines, "
        f"{sum(len(v) for v in catalog.values())} speakers; "
        f"held-out engine={plan.held_out_engine}",
        flush=True,
    )

    rows_by_split = _load_trajectories(args.traj_dir, ("train", "val", "test"))
    if not rows_by_split:
        raise FileNotFoundError(f"No trajectory JSONL files found in {args.traj_dir}")

    if args.benchmark_n > 0:
        # Stratified sample from train + test so benchmark exercises all 5 engines + stress preset
        n_train = max(1, int(round(args.benchmark_n * 0.7)))
        n_test = max(1, args.benchmark_n - n_train)
        rows_by_split = {
            "train": rows_by_split.get("train", [])[:n_train],
            "test": rows_by_split.get("test", [])[:n_test],
        }

    prepared_rows, jobs = prepare_jobs(
        rows_by_split,
        audio_dir=audio_dir,
        plan=plan,
        seed=args.seed,
        include_stress_split=not args.skip_stress_split,
    )
    print(f"Prepared {len(jobs)} synthesis+augmentation jobs across {sorted(prepared_rows)}", flush=True)

    run_stats = run_synthesis_jobs(
        jobs,
        prepared_rows=prepared_rows,
        workers=args.workers,
        sherpa_threads=args.sherpa_threads,
    )
    write_metadata_manifests(prepared_rows, plan=plan, out_root=args.out_dir, run_stats=run_stats)
    print(f"Synthesis stats: {json.dumps(run_stats)}", flush=True)

    if not args.skip_hf_dataset:
        build_hf_dataset_dict(prepared_rows, dataset_dir)


if __name__ == "__main__":
    main()
