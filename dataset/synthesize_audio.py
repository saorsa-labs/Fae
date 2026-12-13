#!/usr/bin/env python3
"""Synthesize 16 kHz mono WAV audio inputs for all ChatML trajectories & save HF DatasetDict."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


MACOS_VOICES = [
    "Samantha",
    "Daniel",
    "Karen",
    "Moira",
    "Rishi",
    "Tessa",
    "Eddy (English (UK))",
    "Reed (English (US))",
]

KOKORO_VOICES = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
]


def augment_audio(wav: np.ndarray, seed: int, sr: int = 16000) -> np.ndarray:
    """Apply speaking-rate variation / light room noise augmentation (24-38 dB SNR)."""
    rng = np.random.default_rng(seed)
    wav = wav.astype(np.float32)
    rms = float(np.sqrt(np.mean(wav**2))) if len(wav) > 0 else 0.0
    if rms < 1e-5:
        return wav
    snr_db = float(rng.uniform(24.0, 38.0))
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(wav)).astype(np.float32)
    gain = float(rng.uniform(0.80, 1.05))
    out = np.clip((wav + noise) * gain, -0.98, 0.98)
    return out


def _synth_one_macos(args: tuple[str, str, str, int, Path]) -> str:
    row_id, text, voice, rate_wpm, out_wav = args
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return str(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=True) as tmp:
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate_wpm), "-o", tmp.name, text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_wav_tmp = tmp.name + ".wav"
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", tmp.name, raw_wav_tmp],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data, sr = sf.read(raw_wav_tmp, dtype="float32")
        Path(raw_wav_tmp).unlink(missing_ok=True)
    seed = int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16)
    aug = augment_audio(data, seed=seed, sr=sr)
    sf.write(str(out_wav), aug, 16000, subtype="PCM_16")
    return str(out_wav)


_WORKER_PIPELINES: dict[str, Any] | None = None


def _init_kokoro_worker() -> None:
    global _WORKER_PIPELINES
    from kokoro import KPipeline

    _WORKER_PIPELINES = {
        "a": KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M"),
        "b": KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M"),
    }


def _synth_one_kokoro(job: tuple[str, str, str, float, str]) -> str:
    row_id, text, voice, speed, out_wav_str = job
    out_wav = Path(out_wav_str)
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return out_wav_str
    assert _WORKER_PIPELINES is not None
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    lang = "b" if voice.startswith("b") else "a"
    chunks = [audio for _, _, audio in _WORKER_PIPELINES[lang](text, voice=voice, speed=speed)]
    wav24 = np.concatenate(chunks) if chunks else np.zeros(24000, dtype=np.float32)
    target_len = max(1, int(len(wav24) * 16000 / 24000))
    wav16 = np.interp(np.linspace(0, len(wav24) - 1, target_len), np.arange(len(wav24)), wav24).astype(np.float32)
    seed = int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16)
    sf.write(str(out_wav), augment_audio(wav16, seed=seed, sr=16000), 16000, subtype="PCM_16")
    return out_wav_str


def synthesize_with_kokoro(rows_by_split: dict[str, list[dict[str, Any]]], audio_dir: Path, workers: int = 6) -> None:
    jobs: list[tuple[str, str, str, float, str]] = []
    for split, rows in rows_by_split.items():
        for idx, row in enumerate(rows):
            out_wav = audio_dir / split / f"{row['id']}.wav"
            row["audio_path"] = str(out_wav)
            voice = KOKORO_VOICES[idx % len(KOKORO_VOICES)]
            speed = 0.90 + ((idx % 7) * 0.04)
            jobs.append((row["id"], row["user_text"], voice, speed, str(out_wav)))

    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_kokoro_worker) as pool:
        futs = [pool.submit(_synth_one_kokoro, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"[kokoro] synthesized {done}/{len(jobs)} 16kHz mono wavs", flush=True)


def synthesize_with_macos(rows_by_split: dict[str, list[dict[str, Any]]], audio_dir: Path, workers: int) -> None:
    jobs = []
    for split, rows in rows_by_split.items():
        for idx, row in enumerate(rows):
            out_wav = audio_dir / split / f"{row['id']}.wav"
            row["audio_path"] = str(out_wav)
            voice = MACOS_VOICES[idx % len(MACOS_VOICES)]
            rate = 165 + ((idx % 6) * 12)  # 165..225 wpm (~0.88x..1.18x)
            jobs.append((row["id"], row["user_text"], voice, rate, out_wav))

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_synth_one_macos, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"[tts] synthesized {done}/{len(jobs)} 16kHz mono wavs")


def build_hf_dataset_dict(rows_by_split: dict[str, list[dict[str, Any]]], out_dataset_dir: Path) -> None:
    from datasets import Audio, Dataset, DatasetDict

    ds_dict: dict[str, Dataset] = {}
    for split, rows in rows_by_split.items():
        records = []
        for r in rows:
            msgs = []
            for m in r["messages"]:
                if m["role"] == "user":
                    msgs.append(json.dumps({
                        "role": "user",
                        "content": [{"type": "audio", "audio": r["audio_path"]}, {"type": "text", "text": r["user_text"]}],
                    }))
                else:
                    msgs.append(json.dumps(m))
            records.append({
                "id": r["id"],
                "audio": r["audio_path"],
                "messages": msgs,
                "user_text": r["user_text"],
                "category": r["category"],
                "difficulty": r["difficulty"],
                "expected_tool_calls": json.dumps(r["expected_tool_calls"]),
                "spoken_reply": r["spoken_reply"],
            })
        ds = Dataset.from_list(records).cast_column("audio", Audio(sampling_rate=16000))
        ds_dict[split] = ds

    dd = DatasetDict(ds_dict)
    out_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    dd.save_to_disk(str(out_dataset_dir))
    print(f"Saved Hugging Face DatasetDict to {out_dataset_dir}: { {k: len(v) for k, v in dd.items()} }")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize 16kHz mono audio & build HF DatasetDict")
    parser.add_argument("--traj-dir", type=Path, default=Path("data/trajectories"))
    parser.add_argument("--audio-dir", type=Path, default=Path("data/audio"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/x0x_fae_voice_dataset"))
    parser.add_argument("--tts-backend", choices=["auto", "kokoro", "macos"], default="auto")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    args = parser.parse_args()

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val", "test"):
        p = args.traj_dir / f"{split}.jsonl"
        rows_by_split[split] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    backend = args.tts_backend
    if backend == "auto":
        try:
            import kokoro  # noqa: F401
            backend = "kokoro"
        except Exception:
            backend = "macos"

    print(f"Using TTS backend: {backend}")
    if backend == "kokoro":
        synthesize_with_kokoro(rows_by_split, args.audio_dir, workers=min(6, args.workers))
    else:
        synthesize_with_macos(rows_by_split, args.audio_dir, workers=args.workers)

    build_hf_dataset_dict(rows_by_split, args.dataset_dir)


if __name__ == "__main__":
    main()
