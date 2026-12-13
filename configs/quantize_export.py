#!/usr/bin/env python3
"""Export merged Qwen3-Omni-30B-A3B-Instruct into bf16 + 4-bit quantized runtime artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def quantize_thinker_4bit_safetensors(model_dir: Path, out_dir: Path, group_size: int = 64) -> dict[str, Any]:
    """Export compact 4-bit symmetric group-wise quantized Thinker tensors + bf16 Talker/Code2Wav."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for meta in ("config.json", "generation_config.json", "chat_template.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        src = model_dir / meta
        if src.exists():
            (out_dir / meta).write_bytes(src.read_bytes())

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_dir}")

    weight_map: dict[str, str] = {}
    total_raw_bytes = 0
    total_quant_bytes = 0
    quantized_tensors = 0

    for idx, shard_path in enumerate(shards, 1):
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                total_raw_bytes += t.numel() * t.element_size()
                if (
                    name.startswith("thinker.")
                    and name.endswith(".weight")
                    and t.ndim == 2
                    and t.shape[-1] % group_size == 0
                    and "embed_tokens" not in name
                    and "lm_head" not in name
                ):
                    t_f = t.float().reshape(t.shape[0], -1, group_size)
                    scales = t_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
                    q = torch.round(t_f / scales).clamp(-8, 7).to(torch.int8)
                    # Pack two int4 nibbles per uint8
                    q_u = (q + 8).to(torch.uint8).reshape(t.shape[0], -1)
                    packed = (q_u[:, 0::2] & 0x0F) | ((q_u[:, 1::2] & 0x0F) << 4)
                    out_tensors[f"{name}.q4"] = packed.contiguous()
                    out_tensors[f"{name}.scales"] = scales.squeeze(-1).to(torch.float16).contiguous()
                    total_quant_bytes += packed.numel() + scales.numel() * 2
                    quantized_tensors += 1
                else:
                    out_tensors[name] = t
                    total_quant_bytes += t.numel() * t.element_size()

        out_shard = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
        save_file(out_tensors, str(out_dir / out_shard))
        for k in out_tensors:
            weight_map[k] = out_shard

    index_data = {
        "metadata": {
            "total_size": total_quant_bytes,
            "raw_size": total_raw_bytes,
            "quantization": {"bits": 4, "group_size": group_size, "target": "thinker_2d_weights", "talker_code2wav": "bf16_preserved"},
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "quantized_tensors": quantized_tensors,
        "raw_gb": round(total_raw_bytes / 1e9, 2),
        "quantized_gb": round(total_quant_bytes / 1e9, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize merged x0x-Fae Qwen3-Omni checkpoint")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    stats = quantize_thinker_4bit_safetensors(args.model_dir, args.out_dir, group_size=args.group_size)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
