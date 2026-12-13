#!/usr/bin/env python3
"""Fine-tune Qwen3-Omni-30B-A3B-Instruct's Thinker + AuT modules with LoRA (Talker & Code2Wav frozen/excluded)."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    Qwen3OmniMoeProcessor,
    Qwen3OmniMoeThinkerForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)


CANDIDATE_LINEAR_NAMES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "fc1",
    "fc2",
    "proj1",
    "proj2",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def detect_compute_backend() -> dict[str, Any]:
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        return {
            "device": "cuda",
            "vram_gb": round(vram_gb, 1),
            "dtype": torch.bfloat16,
            "recommend_4bit": vram_gb < 75.0,
        }
    if torch.backends.mps.is_available():
        return {
            "device": "mps",
            "vram_gb": None,
            "dtype": torch.bfloat16,
            "recommend_4bit": False,
        }
    return {
        "device": "cpu",
        "vram_gb": None,
        "dtype": torch.float32,
        "recommend_4bit": False,
    }


def discover_thinker_aut_targets(model: torch.nn.Module) -> list[str]:
    """Find exact linear module full-paths inside Thinker text decoder & AuT audio tower only."""
    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if any(bad in name for bad in ("visual", "talker", "code2wav", "lm_head")):
            continue
        if not name.startswith(("model.language_model.", "model.audio_tower.", "model.layers.", "audio_tower.")):
            continue
        leaf = name.split(".")[-1]
        if leaf in CANDIDATE_LINEAR_NAMES:
            targets.append(name)
    if not targets:
        raise RuntimeError("No Thinker/AuT target linear modules discovered!")
    return sorted(targets)


def mask_assistant_labels(input_ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    """Keep loss only on assistant turns (<|im_start|>assistant\\n ... <|im_end|>)."""
    labels = torch.full_like(input_ids, -100)
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_toks = tokenizer.encode("assistant\n", add_special_tokens=False)

    seq = input_ids[0].tolist()
    i = 0
    n = len(seq)
    while i < n:
        if seq[i] == im_start_id and i + 1 + len(asst_toks) <= n:
            if seq[i + 1 : i + 1 + len(asst_toks)] == asst_toks:
                start = i + 1 + len(asst_toks)
                end = start
                while end < n and seq[end] != im_end_id:
                    end += 1
                if end < n:
                    end += 1  # include <|im_end|>
                labels[0, start:end] = input_ids[0, start:end]
                i = end
                continue
        i += 1
    return labels


def _decode_audio_field(audio_info: dict[str, Any]) -> tuple[np.ndarray, int]:
    if audio_info.get("bytes"):
        data, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
    else:
        data, sr = sf.read(audio_info["path"], dtype="float32")
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, int(sr)


class FaeAudioTrajectoryDataset(Dataset):
    def __init__(self, hf_split: Any, processor: Qwen3OmniMoeProcessor, tools: list[dict[str, Any]], max_samples: int | None = None) -> None:
        base = hf_split.cast_column("audio", Audio(decode=False))
        self.ds = base.select(range(min(max_samples, len(base)))) if max_samples else base
        self.processor = processor
        self.tools = tools

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.ds[idx]
        audio_arr, sr = _decode_audio_field(row["audio"])

        messages = [json.loads(m) for m in row["messages"]]
        # Replace audio path placeholder in user message with in-memory waveform so chat template + processor align
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], list):
                m["content"] = [{"type": "audio", "audio": "in_memory"}, {"type": "text", "text": ""}]

        text = self.processor.apply_chat_template(
            messages,
            tools=self.tools,
            add_generation_prompt=False,
            tokenize=False,
        )
        encoded = self.processor(
            text=text,
            audio=[audio_arr],
            sampling_rate=sr,
            return_tensors="pt",
            padding=False,
        )
        labels = mask_assistant_labels(encoded["input_ids"], self.processor.tokenizer)
        encoded["labels"] = labels
        return dict(encoded)


def collate_single(batch: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(batch) == 1, "Dynamic audio feature lengths use batch_size=1 + grad_accum"
    return batch[0]


def verify_frozen_submodules(model: torch.nn.Module) -> dict[str, int]:
    trainable = 0
    frozen = 0
    for name, p in model.named_parameters():
        if any(bad in name for bad in ("visual", "talker", "code2wav")):
            assert not p.requires_grad, f"Forbidden trainable parameter outside Thinker/AuT: {name}"
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return {"trainable_params": trainable, "frozen_params": frozen}


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen3-Omni Thinker+AuT on x0x-Fae dataset")
    parser.add_argument("--model-id", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/x0x_fae_voice_dataset"))
    parser.add_argument("--tools-path", type=Path, default=Path("schemas/x0x_tools.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/fae-thinker-lora"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--resume-adapter", type=Path, default=None)
    args = parser.parse_args()

    hw = detect_compute_backend()
    print(f"Detected hardware: {hw}")
    device = hw["device"]
    dtype = hw["dtype"]

    tools = json.loads(args.tools_path.read_text(encoding="utf-8"))
    dd = load_from_disk(str(args.dataset_dir))
    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_id)

    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if device == "cuda" and (args.load_in_4bit or hw["recommend_4bit"]):
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    print(f"Loading Thinker-only checkpoint ({args.model_id}) — Talker and Code2Wav excluded/untouched...")
    thinker = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(args.model_id, **load_kwargs)
    if device != "cuda":
        thinker = thinker.to(device)

    for p in thinker.parameters():
        p.requires_grad_(False)
    if not args.no_grad_ckpt:
        thinker.gradient_checkpointing_enable()
        if hasattr(thinker, "enable_input_require_grads"):
            thinker.enable_input_require_grads()

    targets = discover_thinker_aut_targets(thinker)
    print(f"Discovered {len(targets)} Thinker+AuT linear target modules (sample: {targets[:4]})")

    if args.resume_adapter:
        print(f"Resuming LoRA weights from {args.resume_adapter}...")
        model = PeftModel.from_pretrained(thinker, str(args.resume_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        )
        model = get_peft_model(thinker, lora_cfg)
    param_stats = verify_frozen_submodules(model)
    print(f"Parameter audit: {param_stats}")

    train_ds = FaeAudioTrajectoryDataset(dd["train"], processor, tools, max_samples=args.max_train_samples or None)
    val_ds = FaeAudioTrajectoryDataset(dd["val"], processor, tools, max_samples=args.max_val_samples or None)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_single)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_single)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(total_steps * 0.05)), num_training_steps=total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict[str, Any]] = []
    global_step = 0
    best_val_loss = float("inf")
    t0 = time.time()

    model.train()
    optimizer.zero_grad()

    def run_val() -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for vb in val_loader:
                vb = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in vb.items()}
                out = model(**vb)
                losses.append(float(out.loss.detach().cpu()))
        model.train()
        return sum(losses) / max(1, len(losses))

    for epoch in range(args.epochs):
        running_loss = 0.0
        micro = 0
        for batch in train_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"Non-finite loss encountered at step {global_step}: {loss}")
            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach().cpu())
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 5 == 0 or global_step <= 5:
                    elapsed = time.time() - t0
                    avg_loss = running_loss / args.grad_accum
                    print(f"epoch={epoch+1} step={global_step}/{total_steps} loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s", flush=True)
                    log_rows.append({"step": global_step, "train_loss": avg_loss, "elapsed_s": round(elapsed, 2)})
                running_loss = 0.0

                if args.eval_every > 0 and global_step % args.eval_every == 0:
                    vloss = run_val()
                    print(f"[val] step={global_step} val_loss={vloss:.4f}", flush=True)
                    log_rows.append({"step": global_step, "val_loss": round(vloss, 4)})
                    if vloss < best_val_loss:
                        best_val_loss = vloss
                        model.save_pretrained(str(args.output_dir / "best"))

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_val = run_val()
    model.save_pretrained(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    metrics = {
        "model_id": args.model_id,
        "hardware": {k: str(v) for k, v in hw.items()},
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_count": len(targets)},
        "param_stats": param_stats,
        "steps_completed": global_step,
        "final_val_loss": round(final_val, 4),
        "best_val_loss": round(min(best_val_loss, final_val), 4),
        "total_seconds": round(time.time() - t0, 1),
        "history": log_rows,
    }
    (args.output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Training complete:", json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
