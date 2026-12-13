#!/usr/bin/env python3
"""End-to-end audio-in -> Thinker <tool_call> -> <tool_response> -> frozen Talker audio-out benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

from bridge.tool_executor import extract_tool_calls
from training.train_thinker_lora import _decode_audio_field, detect_compute_backend


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark merged Qwen3-Omni audio-to-audio loop")
    parser.add_argument("--merged-dir", type=Path, default=Path("artifacts/x0x-fae-qwen3-omni-merged"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/x0x_fae_voice_dataset"))
    parser.add_argument("--tools-path", type=Path, default=Path("schemas/x0x_tools.json"))
    parser.add_argument("--out-wav", type=Path, default=Path("artifacts/e2e_sample_reply.wav"))
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/e2e_benchmark.json"))
    args = parser.parse_args()

    hw = detect_compute_backend()
    device = hw["device"]
    dtype = hw["dtype"]

    tools = json.loads(args.tools_path.read_text(encoding="utf-8"))
    ds = load_from_disk(str(args.dataset_dir))["test"].cast_column("audio", Audio(decode=False))
    row = next(r for r in ds if json.loads(r["expected_tool_calls"]))
    audio_arr, sr = _decode_audio_field(row["audio"])
    raw_msgs = [json.loads(m) for m in row["messages"]]
    sys_msg = raw_msgs[0]
    user_msg = {"role": "user", "content": [{"type": "audio", "audio": "in_memory"}, {"type": "text", "text": ""}]}

    processor = Qwen3OmniMoeProcessor.from_pretrained(str(args.merged_dir))
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(str(args.merged_dir), torch_dtype=dtype)
    if device != "cuda":
        model = model.to(device)
    else:
        model = model.cuda()
    model.eval()

    eos_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = processor.tokenizer.pad_token_id or eos_id

    prompt1 = processor.apply_chat_template([sys_msg, user_msg], tools=tools, add_generation_prompt=True, tokenize=False)
    inputs1 = processor(text=prompt1, audio=[audio_arr], sampling_rate=sr, return_tensors="pt", padding=True).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        think_ids = model.thinker.generate(**inputs1, max_new_tokens=160, do_sample=False, eos_token_id=eos_id, pad_token_id=pad_id)
    thinker_ms = (time.perf_counter() - t0) * 1000.0
    think_text = processor.batch_decode(think_ids[:, inputs1["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    calls = extract_tool_calls(think_text)

    tool_resp_msg = next((m for m in raw_msgs if m["role"] == "tool"), {"role": "tool", "content": '{"ok": true}'})
    conv2 = [sys_msg, user_msg, {"role": "assistant", "content": think_text}, tool_resp_msg]
    prompt2 = processor.apply_chat_template(conv2, tools=tools, add_generation_prompt=True, tokenize=False)
    inputs2 = processor(text=prompt2, audio=[audio_arr], sampling_rate=sr, return_tensors="pt", padding=True).to(device)
    t1 = time.perf_counter()
    with torch.no_grad():
        text_ids, wav_tensor = model.generate(**inputs2, speaker="Chelsie", thinker_max_new_tokens=128, return_audio=True)
    talker_ms = (time.perf_counter() - t1) * 1000.0

    spoken_text = processor.batch_decode(text_ids[:, inputs2["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    wav_np = wav_tensor.reshape(-1).detach().cpu().float().numpy() if wav_tensor is not None else np.zeros(0, dtype=np.float32)
    args.out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_wav), wav_np, 24000, subtype="PCM_16")

    result = {
        "sample_id": row["id"],
        "category": row["category"],
        "user_text": row["user_text"],
        "tool_calls": calls,
        "spoken_text": spoken_text.strip(),
        "thinker_latency_ms": round(thinker_ms, 1),
        "talker_code2wav_latency_ms": round(talker_ms, 1),
        "total_turn_latency_ms": round(thinker_ms + talker_ms, 1),
        "output_samples_24khz": int(len(wav_np)),
        "output_duration_s": round(len(wav_np) / 24000.0, 2),
        "output_rms": round(float(np.sqrt(np.mean(wav_np**2))) if len(wav_np) else 0.0, 5),
    }
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
