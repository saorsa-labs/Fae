#!/usr/bin/env python3
"""Evaluate held-out test split tool-call accuracy across all 33 x0x-Fae categories."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import Audio, load_from_disk
from peft import PeftModel
from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

from bridge.tool_executor import extract_tool_calls
from training.train_thinker_lora import _decode_audio_field, detect_compute_backend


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
        elif isinstance(ev, bool) or isinstance(ev, (int, float)):
            if str(pv).lower() != str(ev).lower():
                return False
        elif isinstance(ev, list):
            if [str(x).lower() for x in pv] != [str(x).lower() for x in ev]:
                return False
        else:
            if str(pv).strip() != str(ev).strip():
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out tool-call accuracy")
    parser.add_argument("--model-id", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/fae-thinker-lora"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/x0x_fae_voice_dataset"))
    parser.add_argument("--tools-path", type=Path, default=Path("schemas/x0x_tools.json"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("artifacts/test_eval_report.json"))
    args = parser.parse_args()

    hw = detect_compute_backend()
    device = hw["device"]
    dtype = hw["dtype"]

    tools = json.loads(args.tools_path.read_text(encoding="utf-8"))
    dd = load_from_disk(str(args.dataset_dir))[args.split].cast_column("audio", Audio(decode=False))
    if args.max_samples > 0:
        dd = dd.select(range(min(args.max_samples, len(dd))))

    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_id)
    thinker = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype)
    if device != "cuda":
        thinker = thinker.to(device)
    else:
        thinker = thinker.cuda()
    model = PeftModel.from_pretrained(thinker, str(args.adapter_dir))
    model.eval()

    per_cat: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "strict_literal": 0, "structured": 0, "tool_name_match": 0}
    )
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []
    json_parse_errors = 0

    eos_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = processor.tokenizer.pad_token_id or eos_id

    for idx, row in enumerate(dd):
        audio_arr, sr = _decode_audio_field(row["audio"])
        raw_msgs = [json.loads(m) for m in row["messages"]]
        sys_msg = raw_msgs[0]
        user_msg = {"role": "user", "content": [{"type": "audio", "audio": "in_memory"}, {"type": "text", "text": ""}]}

        conv = [sys_msg, user_msg]
        pred_calls: list[dict[str, Any]] = []
        raw_samples: list[str] = []
        ref_tool_responses = [m for m in raw_msgs if m["role"] == "tool"]
        expected_calls = json.loads(row["expected_tool_calls"])
        num_tool_turns = max(1, len(ref_tool_responses)) if expected_calls else 1

        for turn_i in range(num_tool_turns):
            prompt = processor.apply_chat_template(conv, tools=tools, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=prompt, audio=[audio_arr], sampling_rate=sr, return_tensors="pt", padding=True).to(device)

            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            gen_text = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
            raw_samples.append(gen_text)
            if "<tool_call>" in gen_text and not extract_tool_calls(gen_text):
                json_parse_errors += 1
            turn_calls = extract_tool_calls(gen_text)
            if not turn_calls:
                break
            pred_calls.extend(turn_calls)
            if turn_i < len(ref_tool_responses):
                conv.append({"role": "assistant", "content": gen_text})
                conv.append(ref_tool_responses[turn_i])

        cat = row["category"]
        per_cat[cat]["total"] += 1

        pred_norm = [_strict_norm(c) for c in pred_calls]
        exp_norm = [_strict_norm(c) for c in expected_calls]

        if pred_norm == exp_norm:
            per_cat[cat]["strict_literal"] += 1
            per_cat[cat]["structured"] += 1
            per_cat[cat]["tool_name_match"] += 1
        elif len(pred_calls) == len(expected_calls) and all(
            _structured_match_call(p, e) for p, e in zip(pred_calls, expected_calls)
        ):
            per_cat[cat]["structured"] += 1
            per_cat[cat]["tool_name_match"] += 1
        else:
            if [p[0] for p in pred_norm] == [e[0] for e in exp_norm]:
                per_cat[cat]["tool_name_match"] += 1
            failures.append({
                "id": row["id"],
                "category": cat,
                "expected": expected_calls,
                "predicted": pred_calls,
                "raw": "\n".join(raw_samples)[:240],
            })

        if (idx + 1) % 25 == 0 or (idx + 1) == len(dd):
            tot = sum(v["total"] for v in per_cat.values())
            st = sum(v["structured"] for v in per_cat.values())
            sl = sum(v["strict_literal"] for v in per_cat.values())
            tn = sum(v["tool_name_match"] for v in per_cat.values())
            print(
                f"[eval] {idx + 1}/{len(dd)} tool_name={100*tn/tot:.2f}% "
                f"structured={100*st/tot:.2f}% strict={100*sl/tot:.2f}% avg_ms={sum(latencies_ms)/len(latencies_ms):.0f}",
                flush=True,
            )

    total_n = sum(v["total"] for v in per_cat.values())
    strict_n = sum(v["strict_literal"] for v in per_cat.values())
    struct_n = sum(v["structured"] for v in per_cat.values())
    name_n = sum(v["tool_name_match"] for v in per_cat.values())
    report = {
        "split": args.split,
        "adapter_dir": str(args.adapter_dir),
        "total": total_n,
        "json_parse_errors": json_parse_errors,
        "tool_name_match": name_n,
        "tool_name_match_pct": round(100.0 * name_n / max(1, total_n), 2),
        "structured_call_match": struct_n,
        "structured_call_match_pct": round(100.0 * struct_n / max(1, total_n), 2),
        "strict_literal_match": strict_n,
        "strict_literal_match_pct": round(100.0 * strict_n / max(1, total_n), 2),
        "mean_thinker_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
        "per_category": {
            k: {
                **v,
                "tool_name_pct": round(100.0 * v["tool_name_match"] / max(1, v["total"]), 2),
                "structured_pct": round(100.0 * v["structured"] / max(1, v["total"]), 2),
                "strict_pct": round(100.0 * v["strict_literal"] / max(1, v["total"]), 2),
            }
            for k, v in sorted(per_cat.items())
        },
        "sample_failures": failures[:30],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved evaluation report to {args.out}: "
        f"tool_name={report['tool_name_match_pct']}% structured={report['structured_call_match_pct']}% strict={report['strict_literal_match_pct']}%"
    )


if __name__ == "__main__":
    main()
