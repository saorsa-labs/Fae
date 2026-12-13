#!/usr/bin/env python3
"""Merge Thinker+AuT LoRA into Qwen3OmniMoeForConditionalGeneration while verifying frozen Talker/Code2Wav."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeProcessor,
    Qwen3OmniMoeThinkerForConditionalGeneration,
)


def _state_hash(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Thinker LoRA & assert Talker/Code2Wav invariance")
    parser.add_argument("--model-id", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=Path("artifacts/fae-thinker-lora"))
    parser.add_argument("--merged-out", type=Path, default=Path("artifacts/x0x-fae-qwen3-omni-merged"))
    args = parser.parse_args()

    print("1. Loading and merging Thinker LoRA...")
    thinker = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    peft_thinker = PeftModel.from_pretrained(thinker, str(args.adapter_dir))
    merged_thinker = peft_thinker.merge_and_unload()

    print("2. Loading full Qwen3OmniMoeForConditionalGeneration & recording Talker/Code2Wav hashes...")
    full_model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    talker_hash_before = _state_hash(full_model.talker)
    code2wav_hash_before = _state_hash(full_model.code2wav)

    print("3. Replacing full_model.thinker weights with merged Thinker weights...")
    full_model.thinker.load_state_dict(merged_thinker.state_dict(), strict=True)

    talker_hash_after = _state_hash(full_model.talker)
    code2wav_hash_after = _state_hash(full_model.code2wav)
    assert talker_hash_before == talker_hash_after, "Talker weights mutated!"
    assert code2wav_hash_before == code2wav_hash_after, "Code2Wav weights mutated!"
    print(f"Verified Talker SHA-256 unchanged: {talker_hash_after[:16]}...")
    print(f"Verified Code2Wav SHA-256 unchanged: {code2wav_hash_after[:16]}...")

    args.merged_out.mkdir(parents=True, exist_ok=True)
    full_model.save_pretrained(str(args.merged_out), safe_serialization=True)
    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_id)
    processor.save_pretrained(str(args.merged_out))
    manifest = {
        "base_model": args.model_id,
        "adapter_dir": str(args.adapter_dir),
        "talker_sha256": talker_hash_after,
        "code2wav_sha256": code2wav_hash_after,
    }
    (args.merged_out / "fae_merge_receipt.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved merged checkpoint to {args.merged_out}")


if __name__ == "__main__":
    main()
