#!/usr/bin/env python3
"""Reproducible 50-turn held-out MLX benchmark runner across PLAN-v3 Steps 1-7."""

from __future__ import annotations

import argparse
import asyncio
import gc
import io
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import soundfile as sf
from datasets import Audio, load_from_disk

from bridge.audio_io import AudioPlaybackBuffer
from bridge.config import FaeConfig
from bridge.mlx_omni_engine import (
    MlxOmniEngine,
    MlxOptimizationFlags,
    StreamingAuTEncoder,
    evaluate_talker_voice_quality_ab,
)

PROSE_FIELDS = {"body", "payload", "title", "task_title", "message", "words"}
OPTIONAL_OMITTABLE_FIELDS = {"limit", "timeout_ms", "description"}


def _norm_prose(val: Any) -> str:
    s = str(val).strip().lower()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _strict_norm(c: dict[str, Any]) -> tuple[str, str]:
    return (c["name"], json.dumps(c.get("arguments", {}), sort_keys=True))


def _structured_match_call(pred: dict[str, Any], exp: dict[str, Any]) -> bool:
    if pred.get("name") != exp.get("name"):
        return False
    p_args = dict(pred.get("arguments", {}))
    e_args = dict(exp.get("arguments", {}))
    for k, ev in e_args.items():
        if k not in p_args:
            if k in OPTIONAL_OMITTABLE_FIELDS:
                continue
            return False
        pv = p_args[k]
        if k in PROSE_FIELDS:
            if _norm_prose(pv) != _norm_prose(ev):
                return False
        elif isinstance(ev, (bool, int, float)):
            if str(pv).lower() != str(ev).lower():
                return False
        elif isinstance(ev, list):
            if [str(x).lower() for x in pv] != [str(x).lower() for x in ev]:
                return False
        else:
            if str(pv).strip() != str(ev).strip():
                return False
    return True


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), pct)), 2)


def select_stratified_50_turns(ds: Any, limit: int = 50, seed: int = 42) -> list[dict[str, Any]]:
    """Select deterministic stratified 50-turn subset preserving direct/non-tool turns and category coverage."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        by_cat.setdefault(row["category"], []).append(row)

    selected: list[dict[str, Any]] = []
    # Guarantee all non-tool turns (clarification + wallet_refusal) and at least 1 per category
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        if cat in ("clarification", "wallet_refusal"):
            selected.extend(rows)
        else:
            selected.append(rows[0])

    # Round-robin fill up to `limit`
    idx = 1
    cats_sorted = sorted(by_cat)
    while len(selected) < limit:
        added = False
        for cat in cats_sorted:
            if len(selected) >= limit:
                break
            rows = by_cat[cat]
            if idx < len(rows) and rows[idx]["id"] not in {r["id"] for r in selected}:
                selected.append(rows[idx])
                added = True
        if not added:
            break
        idx += 1

    return selected[:limit]


def _decode_audio(audio_info: dict[str, Any]) -> tuple[np.ndarray, int]:
    if audio_info.get("bytes"):
        data, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
    else:
        data, sr = sf.read(audio_info["path"], dtype="float32")
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, int(sr)


def _score_tool_calls(pred_calls: list[dict[str, Any]], expected_calls: list[dict[str, Any]]) -> bool:
    pred_norm = [_strict_norm(c) for c in pred_calls]
    exp_norm = [_strict_norm(c) for c in expected_calls]
    if pred_norm == exp_norm:
        return True
    return len(pred_calls) == len(expected_calls) and all(
        _structured_match_call(p, e) for p, e in zip(pred_calls, expected_calls)
    )


async def run_step_4_talker_ab(
    model_path: str,
    rows: list[dict[str, Any]],
    tools_path: Path,
    sample_count: int = 3,
) -> dict[str, Any]:
    """Compare bf16 vs 8-bit vs 4-bit Talker voice quality on deterministic turns."""
    tools = json.loads(tools_path.read_text(encoding="utf-8"))
    probe_rows = rows[:sample_count]

    async def _synth_with_bits(bits: int) -> list[np.ndarray]:
        flags = MlxOptimizationFlags.for_step(3)
        flags.talker_quant_bits = bits
        cfg = FaeConfig(backend="mlx", mlx_model_path=model_path, mlx_step=3, mlx_talker_bits=bits)
        eng = MlxOmniEngine(cfg, None, tools=tools, flags=flags)
        eng.ensure_loaded()
        first_sys = json.loads(probe_rows[0]["messages"][0])["content"]
        eng.warmup(first_sys)
        wavs: list[np.ndarray] = []
        for row in probe_rows:
            arr, _ = _decode_audio(row["audio"])
            raw_msgs = [json.loads(m) for m in row["messages"]]
            sys_msg = raw_msgs[0]["content"]
            tool_resps = [m["content"] for m in raw_msgs if m["role"] == "tool"] or None
            res = await eng.process_audio_turn(arr, system_prompt=sys_msg, tool_response_override=tool_resps)
            wavs.append(res.audio_out)
        return wavs

    ref_wavs = await _synth_with_bits(0)
    gc.collect()
    mx.clear_cache()
    wavs_8bit = await _synth_with_bits(8)
    gc.collect()
    mx.clear_cache()
    wavs_4bit = await _synth_with_bits(4)
    gc.collect()
    mx.clear_cache()

    ab_8bit = [evaluate_talker_voice_quality_ab(r, c) for r, c in zip(ref_wavs, wavs_8bit)]
    ab_4bit = [evaluate_talker_voice_quality_ab(r, c) for r, c in zip(ref_wavs, wavs_4bit)]

    pass_4bit = all(x["passes_gate"] for x in ab_4bit)
    chosen_bits = 4 if pass_4bit else 8
    return {
        "chosen_talker_bits": chosen_bits,
        "8bit_ab": ab_8bit,
        "4bit_ab": ab_4bit,
        "8bit_mean_mel_cos": round(float(np.mean([x["mel_cosine_sim"] for x in ab_8bit])), 4),
        "4bit_mean_mel_cos": round(float(np.mean([x["mel_cosine_sim"] for x in ab_4bit])), 4),
        "8bit_mean_lsd_db": round(float(np.mean([x["lsd_db"] for x in ab_8bit])), 3),
        "4bit_mean_lsd_db": round(float(np.mean([x["lsd_db"] for x in ab_4bit])), 3),
    }


async def _measure_barge_in_latencies(eng: MlxOmniEngine, row: dict[str, Any], n_trials: int = 6) -> list[float]:
    """Measure real mid-Talker barge-in abort + playback flush latencies (<200 ms target)."""
    arr, _ = _decode_audio(row["audio"])
    raw_msgs = [json.loads(m) for m in row["messages"]]
    sys_txt = raw_msgs[0]["content"]
    tool_resps = [m["content"] for m in raw_msgs if m["role"] == "tool"] or None
    playback = AudioPlaybackBuffer(sample_rate=eng.cfg.sample_rate_out)
    eng.barge_in._playback = playback

    latencies: list[float] = []
    for _ in range(n_trials):
        playback.enqueue(np.ones(24000, dtype=np.float32) * 0.1)
        req_ts: list[float] = []
        done_ev = threading.Event()

        def _fire_interrupt() -> None:
            if not done_ev.wait(timeout=0.12):
                req_ts.append(time.perf_counter())
                eng.interrupt()

        t = threading.Thread(target=_fire_interrupt, daemon=True)
        t.start()
        await eng.process_audio_turn(arr, system_prompt=sys_txt, tool_response_override=tool_resps)
        stop_ts = time.perf_counter()
        done_ev.set()
        t.join(timeout=1.0)
        if req_ts:
            latencies.append(round((stop_ts - req_ts[0]) * 1000.0, 2))
    return latencies


async def benchmark_step(
    *,
    step: int,
    model_path: str,
    rows: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    baseline_accuracy_pct: float | None = None,
    talker_bits_override: int | None = None,
    concise_prompt_override: bool | None = None,
    prewarm_override: bool | None = None,
) -> dict[str, Any]:
    flags = MlxOptimizationFlags.for_step(step)
    if talker_bits_override is not None:
        flags.talker_quant_bits = talker_bits_override
    if concise_prompt_override is not None:
        flags.concise_prompt = concise_prompt_override
    if prewarm_override is not None:
        flags.prewarm_kv_cache = prewarm_override

    cfg = FaeConfig(
        backend="mlx",
        mlx_model_path=model_path,
        mlx_step=step,
        mlx_talker_bits=flags.talker_quant_bits,  # type: ignore[arg-type]
    )
    playback = AudioPlaybackBuffer(sample_rate=cfg.sample_rate_out)
    eng = MlxOmniEngine(cfg, None, tools=tools, flags=flags, playback=playback)
    eng.ensure_loaded()

    first_sys = json.loads(rows[0]["messages"][0])["content"]
    t_warm0 = time.perf_counter()
    warm_info = eng.warmup(first_sys)
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    # Prime compiled graphs on 1 throwaway warmup call so step timings reflect steady-state latency
    warm_row = rows[0]
    w_arr, _ = _decode_audio(warm_row["audio"])
    w_msgs = [json.loads(m) for m in warm_row["messages"]]
    w_tools = [m["content"] for m in w_msgs if m["role"] == "tool"] or None
    await eng.process_audio_turn(w_arr, system_prompt=w_msgs[0]["content"], tool_response_override=w_tools)

    audio_encode_ms: list[float] = []
    thinker_ttft_ms: list[float] = []
    talker_first_ms: list[float] = []
    code2wav_first_ms: list[float] = []
    first_audio_ms: list[float] = []
    rtfs: list[float] = []
    barge_in_ms: list[float] = []
    tool_matches = 0
    ack_tool_triggered = 0
    ack_direct_triggered = 0

    streaming_aut = (
        StreamingAuTEncoder(eng.processor.feature_extractor, eng.model.thinker.audio_tower, cfg.sample_rate_in)
        if flags.streaming_aut
        else None
    )

    t_bench0 = time.perf_counter()
    for idx, row in enumerate(rows):
        arr, _ = _decode_audio(row["audio"])
        raw_msgs = [json.loads(m) for m in row["messages"]]
        sys_txt = raw_msgs[0]["content"]
        tool_resps = [m["content"] for m in raw_msgs if m["role"] == "tool"] or None
        expected_calls = json.loads(row["expected_tool_calls"])

        precomputed_feats = None
        tail_ms = None
        if streaming_aut is not None:
            streaming_aut.reset()
            hop_samples = int(0.2 * cfg.sample_rate_in)
            for s in range(0, len(arr), hop_samples):
                streaming_aut.push_audio_chunk(arr[s : s + hop_samples])
            precomputed_feats, tail_ms = streaming_aut.finalize_on_vad_eos()

        res = await eng.process_audio_turn(
            arr,
            system_prompt=sys_txt,
            precomputed_audio_features=precomputed_feats,
            audio_encode_ms_override=tail_ms,
            tool_response_override=tool_resps,
        )
        t = eng.last_timings
        audio_encode_ms.append(t.audio_encode_ms)
        thinker_ttft_ms.append(t.thinker_ttft_ms)
        talker_first_ms.append(t.talker_first_chunk_ms)
        code2wav_first_ms.append(t.code2wav_first_chunk_ms)
        first_audio_ms.append(t.first_audio_ms)
        rtfs.append(t.rtf)

        if _score_tool_calls(res.tool_calls, expected_calls):
            tool_matches += 1
        if t.ack_triggered:
            if expected_calls:
                ack_tool_triggered += 1
            else:
                ack_direct_triggered += 1

        if (idx + 1) % 10 == 0 or (idx + 1) == len(rows):
            print(
                f"[step {step}] {idx + 1}/{len(rows)} "
                f"ttft_p50={_percentile(thinker_ttft_ms, 50):.1f}ms "
                f"first_audio_p50={_percentile(first_audio_ms, 50):.1f}ms "
                f"rtf_p50={_percentile(rtfs, 50):.3f}",
                flush=True,
            )

    if step >= 3:
        barge_in_ms = await _measure_barge_in_latencies(eng, rows[0], n_trials=6)

    acc_pct = round(100.0 * tool_matches / max(1, len(rows)), 2)
    delta_pts = round(acc_pct - baseline_accuracy_pct, 2) if baseline_accuracy_pct is not None else 0.0

    # Safety assertion: Step 7 ack must NEVER fire on direct conversational replies
    assert ack_direct_triggered == 0, f"Step 7 ack fired on {ack_direct_triggered} direct replies!"

    del eng
    gc.collect()
    mx.clear_cache()

    return {
        "step": step,
        "turns": len(rows),
        "elapsed_s": round(time.perf_counter() - t_bench0, 2),
        "warmup_ms": round(warmup_ms, 2),
        "warmup_info": warm_info,
        "flags": {
            "prewarm_kv_cache": flags.prewarm_kv_cache,
            "concise_prompt": flags.concise_prompt,
            "overlap_talker": flags.overlap_talker,
            "first_chunk_frames": flags.first_chunk_frames,
            "stateful_code2wav": flags.stateful_code2wav,
            "talker_quant_bits": flags.talker_quant_bits,
            "fused_metal_kernels": flags.fused_metal_kernels,
            "streaming_aut": flags.streaming_aut,
            "idle_ack_enabled": flags.idle_ack_enabled,
        },
        "audio_encode_p50_ms": _percentile(audio_encode_ms, 50),
        "audio_encode_p95_ms": _percentile(audio_encode_ms, 95),
        "thinker_ttft_p50_ms": _percentile(thinker_ttft_ms, 50),
        "thinker_ttft_p95_ms": _percentile(thinker_ttft_ms, 95),
        "talker_first_chunk_p50_ms": _percentile(talker_first_ms, 50),
        "talker_first_chunk_p95_ms": _percentile(talker_first_ms, 95),
        "code2wav_first_chunk_p50_ms": _percentile(code2wav_first_ms, 50),
        "code2wav_first_chunk_p95_ms": _percentile(code2wav_first_ms, 95),
        "first_audio_p50_ms": _percentile(first_audio_ms, 50),
        "first_audio_p95_ms": _percentile(first_audio_ms, 95),
        "rtf_p50": round(float(np.percentile(np.asarray(rtfs), 50)), 3),
        "rtf_p95": round(float(np.percentile(np.asarray(rtfs), 95)), 3),
        "tool_accuracy_pct": acc_pct,
        "tool_accuracy_delta_pts": delta_pts,
        "barge_in_p50_ms": _percentile(barge_in_ms, 50) if barge_in_ms else None,
        "barge_in_p95_ms": _percentile(barge_in_ms, 95) if barge_in_ms else None,
        "step7_ack_tool_triggered": ack_tool_triggered,
        "step7_ack_direct_triggered": ack_direct_triggered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PLAN-v3 Steps 1-7 on 50 held-out turns")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/x0x_fae_voice_dataset"))
    parser.add_argument("--tools-path", type=Path, default=Path("schemas/x0x_tools.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--steps", default="1,2,3,4,5,6,7")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--baseline-json", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tools = json.loads(args.tools_path.read_text(encoding="utf-8"))
    ds = load_from_disk(str(args.dataset_dir))["test"].cast_column("audio", Audio(decode=False))
    rows = select_stratified_50_turns(ds, limit=args.max_turns)
    print(f"Selected {len(rows)} stratified held-out test turns.")

    baseline_acc: float | None = None
    baseline_report: dict[str, Any] | None = None
    if args.baseline_json and args.baseline_json.exists():
        baseline_report = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        baseline_acc = float(baseline_report["tool_accuracy_pct"])
    elif not args.skip_baseline:
        print("Running full-prompt baseline (Step 1 without concise prompt / KV pre-warm)...")
        baseline_report = asyncio.run(
            benchmark_step(
                step=1,
                model_path=args.model_path,
                rows=rows,
                tools=tools,
                concise_prompt_override=False,
                prewarm_override=False,
            )
        )
        baseline_acc = baseline_report["tool_accuracy_pct"]
        (args.out_dir / "mlx_step_0_baseline.json").write_text(
            json.dumps(baseline_report, indent=2) + "\n", encoding="utf-8"
        )

    step_list = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    step_reports: list[dict[str, Any]] = []
    talker_ab: dict[str, Any] | None = None
    chosen_talker_bits = 8

    for step in step_list:
        if step == 4:
            print("Running Step 4 Talker bf16 vs 8-bit vs 4-bit voice-quality A/B check...")
            talker_ab = asyncio.run(run_step_4_talker_ab(args.model_path, rows, args.tools_path))
            chosen_talker_bits = int(talker_ab["chosen_talker_bits"])
            (args.out_dir / "mlx_step_4_talker_ab.json").write_text(
                json.dumps(talker_ab, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Step 4 A/B decision: using {chosen_talker_bits}-bit Talker (mel cos 8b={talker_ab['8bit_mean_mel_cos']}, 4b={talker_ab['4bit_mean_mel_cos']})")

        print(f"=== Benchmarking Step {step} ===")
        rep = asyncio.run(
            benchmark_step(
                step=step,
                model_path=args.model_path,
                rows=rows,
                tools=tools,
                baseline_accuracy_pct=baseline_acc,
                talker_bits_override=chosen_talker_bits if step >= 4 else 0,
            )
        )
        step_reports.append(rep)
        (args.out_dir / f"mlx_step_{step}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    summary = {
        "model_path": args.model_path,
        "turns": len(rows),
        "baseline": baseline_report,
        "step_4_talker_ab": talker_ab,
        "steps": step_reports,
    }
    (args.out_dir / "mlx_stages_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved complete benchmark summary to {args.out_dir / 'mlx_stages_summary.json'}")


if __name__ == "__main__":
    main()
