"""Native Apple Silicon MLX Qwen3-Omni engine implementing Steps 1-7 latency optimizations."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from bridge.audio_io import AudioPlaybackBuffer
from bridge.config import FaeConfig
from bridge.tool_executor import X0xToolExecutor, extract_tool_calls, strip_tool_calls


# Thinker token IDs in Qwen3-Omni-30B-A3B-Instruct
TOOL_CALL_OPEN_ID = 151657
THINK_OPEN_ID = 151667
IM_END_ID = 151645

DEFAULT_ACK_PHRASES = (
    "One moment.",
    "Checking that now.",
)


@dataclass
class MlxOptimizationFlags:
    """Composable flags enabling PLAN-v3 Steps 1-7 cleanly for benchmarking and runtime."""

    step: int = 7
    # Step 1: Native MLX + pre-warmed prompt KV cache + concise prompt (compile_graph reserved for future mx.compile integration)
    prewarm_kv_cache: bool = True
    compile_graph: bool = True
    concise_prompt: bool = True
    # Step 2: Overlapped Thinker -> Talker at token 1, 4-8 frame first chunk, <tool_call> gate
    overlap_talker: bool = True
    first_chunk_frames: int = 6
    # Step 3: Stateful causal sliding-window Code2Wav (window=72) + crossfade + <200 ms barge-in
    stateful_code2wav: bool = True
    code2wav_sliding_window: int = 72
    code2wav_chunk_frames: int = 16
    code2wav_crossfade_samples: int = 192
    code2wav_conv_context_frames: int = 4
    # Step 4: Talker quantization (0=bf16, 8=8-bit, 4=4-bit only if quality holds)
    talker_quant_bits: int = 8
    # Step 5: Fused Metal SDPA + Metal kernels (SnakeBeta, RVQ gather+sum) + compiled MTP
    fused_metal_kernels: bool = True
    # Step 6: Chunked streaming AuT during user speech + VAD endpoint prefill
    streaming_aut: bool = True
    # Step 7: Idle pre-rendered native-voice ack gated strictly to slow tool turns (>400 ms)
    idle_ack_enabled: bool = True
    idle_ack_delay_ms: float = 400.0

    @classmethod
    def for_step(cls, step: int) -> MlxOptimizationFlags:
        if step < 1 or step > 7:
            raise ValueError(f"MLX optimization step must be 1..7, got {step}")
        return cls(
            step=step,
            prewarm_kv_cache=step >= 1,
            compile_graph=step >= 1,
            concise_prompt=step >= 1,
            overlap_talker=step >= 2,
            first_chunk_frames=6 if step >= 2 else 300,
            stateful_code2wav=step >= 3,
            talker_quant_bits=8 if step >= 4 else 0,
            fused_metal_kernels=step >= 5,
            streaming_aut=step >= 6,
            idle_ack_enabled=step >= 7,
        )


@dataclass
class TurnTimings:
    """Per-stage latency measurements (ms) for a single turn."""

    audio_encode_ms: float = 0.0
    thinker_ttft_ms: float = 0.0
    thinker_total_ms: float = 0.0
    tool_exec_ms: float = 0.0
    talker_first_chunk_ms: float = 0.0
    code2wav_first_chunk_ms: float = 0.0
    first_audio_ms: float = 0.0  # Native first audio ONLY (never includes Step-7 ack)
    total_audio_ms: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float = 0.0
    barge_in_ms: float | None = None
    ack_triggered: bool = False
    ack_played: bool = False
    ack_latency_ms: float | None = None
    talker_frames: int = 0
    prompt_prefix_cached_tokens: int = 0
    prompt_tail_tokens: int = 0


def normalize_qwen3_omni_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize transformers v5 rope_parameters/num_local_experts into mlx_vlm ModelConfig shape."""
    cfg = copy.deepcopy(raw)

    def _fix_text_cfg(tc: dict[str, Any]) -> None:
        if "num_experts" not in tc and "num_local_experts" in tc:
            tc["num_experts"] = tc["num_local_experts"]
        rp = tc.get("rope_parameters")
        if isinstance(rp, dict):
            if "rope_theta" not in tc and "rope_theta" in rp:
                tc["rope_theta"] = rp["rope_theta"]
            if not tc.get("rope_scaling"):
                rs = {k: v for k, v in rp.items() if k != "rope_theta"}
                if "rope_type" in rs and "type" not in rs:
                    rs["type"] = rs.pop("rope_type")
                tc["rope_scaling"] = rs or {"type": "default"}

    if "thinker_config" in cfg and "text_config" in cfg["thinker_config"]:
        _fix_text_cfg(cfg["thinker_config"]["text_config"])
    if "talker_config" in cfg:
        if "text_config" in cfg["talker_config"]:
            _fix_text_cfg(cfg["talker_config"]["text_config"])
        if "code_predictor_config" in cfg["talker_config"]:
            _fix_text_cfg(cfg["talker_config"]["code_predictor_config"])
    if "code2wav_config" in cfg:
        _fix_text_cfg(cfg["code2wav_config"])
    return cfg


def build_concise_tools(tools: list[dict[str, Any]], max_desc_chars: int = 240) -> list[dict[str, Any]]:
    """Compact tool schemas by trimming whitespace and truncating descriptions over max_desc_chars."""
    compact: list[dict[str, Any]] = []
    for item in tools:
        fn = item.get("function", {})
        desc = " ".join(str(fn.get("description", "")).split())
        if len(desc) > max_desc_chars:
            desc = desc[:max_desc_chars].rsplit(" ", 1)[0].rstrip(",; ")
        params = copy.deepcopy(fn.get("parameters", {}))
        if isinstance(params, dict):
            params.pop("additionalProperties", None)
        compact.append(
            {
                "type": item.get("type", "function"),
                "function": {
                    "name": fn.get("name", ""),
                    "description": desc,
                    "parameters": params,
                },
            }
        )
    return compact


def build_concise_system_prompt(system_prompt: str) -> str:
    """Compact redundant whitespace in system prompt while preserving exact trained wording."""
    return "\n".join(line.strip() for line in system_prompt.splitlines() if line.strip() or line == "")


def _metal_available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


_SNAKE_METAL_KERNEL: Any = None
_RVQ_SUM_METAL_KERNEL: Any = None


def _get_snake_metal_kernel() -> Any:
    global _SNAKE_METAL_KERNEL
    if _SNAKE_METAL_KERNEL is None:
        _SNAKE_METAL_KERNEL = mx.fast.metal_kernel(
            name="fae_fused_snake_beta",
            input_names=["x", "alpha", "beta"],
            output_names=["out"],
            source="""
                uint elem = thread_position_in_grid.x;
                if (elem >= TOTAL) return;
                uint ch = (elem / L) % C;
                float xv = float(x[elem]);
                float a = exp(float(alpha[ch]));
                float b = exp(float(beta[ch]));
                float s = sin(xv * a);
                out[elem] = T(xv + (s * s) / (b + 1e-9f));
            """,
        )
    return _SNAKE_METAL_KERNEL


def _get_rvq_sum_metal_kernel() -> Any:
    global _RVQ_SUM_METAL_KERNEL
    if _RVQ_SUM_METAL_KERNEL is None:
        _RVQ_SUM_METAL_KERNEL = mx.fast.metal_kernel(
            name="fae_fused_rvq_embed_sum",
            input_names=["table", "codes"],
            output_names=["out"],
            source="""
                uint idx = thread_position_in_grid.x;
                if (idx >= TOTAL) return;
                uint d = idx % D;
                uint pos = idx / D;
                float acc = 0.0f;
                for (uint q = 0; q < Q; ++q) {
                    int tok = codes[pos * Q + q];
                    acc += float(table[tok * D + d]);
                }
                out[idx] = T(AVG ? (acc / float(Q)) : acc);
            """,
        )
    return _RVQ_SUM_METAL_KERNEL


def fused_snake_beta(x: mx.array, alpha: mx.array, beta: mx.array) -> mx.array:
    """Fused SnakeBeta activation: x + exp(-beta) * sin(x * exp(alpha))^2."""
    if x.ndim == 3 and x.size > 0 and _metal_available() and mx.default_device() == mx.gpu:
        _, C, L = x.shape
        n = x.size
        tg = min(256, n)
        return _get_snake_metal_kernel()(
            inputs=[x, alpha.reshape(-1), beta.reshape(-1)],
            template=[("T", x.dtype), ("C", C), ("L", L), ("TOTAL", n)],
            grid=(n, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
    a = mx.exp(alpha.reshape(1, -1, 1))
    b = mx.exp(beta.reshape(1, -1, 1))
    return x + (1.0 / (b + 1e-9)) * mx.square(mx.sin(x * a))


def fused_rvq_embed_gather_reduce(
    table: mx.array,
    codes: mx.array,
    *,
    average: bool = True,
) -> mx.array:
    """Gather (B, Q, L) RVQ codebook embeddings from flat table (V_total, D) and sum/average over Q."""
    B, Q, L = codes.shape
    D = table.shape[-1]
    scale = (1.0 / float(Q)) if average else 1.0
    if B * L * D > 0 and _metal_available() and mx.default_device() == mx.gpu:
        # Transpose codes to (B, L, Q) contiguous int32 for coalesced per-frame loop
        codes_blq = mx.contiguous(codes.transpose(0, 2, 1).astype(mx.int32))
        n = B * L * D
        tg = min(256, n)
        out = _get_rvq_sum_metal_kernel()(
            inputs=[table, codes_blq],
            template=[("T", table.dtype), ("Q", Q), ("D", D), ("AVG", bool(average)), ("TOTAL", n)],
            grid=(n, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, L, D)],
            output_dtypes=[table.dtype],
        )[0]
        return out
    gathered = table[codes]  # (B, Q, L, D)
    reduced = mx.sum(gathered, axis=1)
    return reduced * scale if average else reduced


class BargeInController:
    """Thread-safe sub-200 ms cancellation signal shared by VAD, Talker, Code2Wav, and playback."""

    def __init__(self, playback: AudioPlaybackBuffer | None = None) -> None:
        self._event = threading.Event()
        self._playback = playback
        self.abort_requested_at: float | None = None
        self.abort_completed_at: float | None = None

    def reset(self) -> None:
        self._event.clear()
        self.abort_requested_at = None
        self.abort_completed_at = None

    def trigger(self) -> int:
        self.abort_requested_at = time.perf_counter()
        self._event.set()
        dropped = self._playback.interrupt() if self._playback is not None else 0
        self.abort_completed_at = time.perf_counter()
        return dropped

    @property
    def is_aborted(self) -> bool:
        return self._event.is_set()

    def elapsed_ms(self) -> float | None:
        if self.abort_requested_at is None:
            return None
        end = self.abort_completed_at or time.perf_counter()
        return (end - self.abort_requested_at) * 1000.0


class ToolCallStreamGate:
    """Step 2 guard: intercepts <tool_call> / <think> at token 1 before emitting speech audio."""

    def __init__(self, tool_call_open_id: int = TOOL_CALL_OPEN_ID, think_open_id: int = THINK_OPEN_ID) -> None:
        self.tool_call_open_id = tool_call_open_id
        self.think_open_id = think_open_id
        self.tokens: list[int] = []
        self.text_parts: list[str] = []
        self.tool_mode = False
        self.confirmed_speech = False

    def feed(self, token_id: int, token_text: str) -> str:
        """Feed one Thinker token; returns 'tool' (suppress Talker), 'hold' (wait), or 'stream'."""
        self.tokens.append(token_id)
        self.text_parts.append(token_text)
        joined = "".join(self.text_parts).lstrip()

        if token_id in (self.tool_call_open_id, self.think_open_id):
            self.tool_mode = True
            self.confirmed_speech = False
            return "tool"

        if "<tool_call>" in joined or "<think>" in joined:
            self.tool_mode = True
            self.confirmed_speech = False
            return "tool"

        # If text begins with '<', wait until tag prefix resolves before letting audio play
        if joined.startswith("<") and len(joined) < 12:
            return "hold"

        if not self.tool_mode:
            self.confirmed_speech = True
            return "stream"
        return "tool"


class _SimpleKVCache:
    """Pure-MLX KVCache compatible with mlx_vlm's KVCache interface for standalone testing."""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=-2)
            self.values = mx.concatenate([self.values, values], axis=-2)
        self.offset = int(self.keys.shape[-2])
        return self.keys, self.values

    @property
    def state(self) -> tuple[mx.array | None, mx.array | None]:
        return self.keys, self.values


def _make_kv_cache(language_model: Any) -> list[Any]:
    try:
        from mlx_vlm.models import cache as kv_cache

        return kv_cache.make_prompt_cache(language_model)
    except ImportError:
        return [_SimpleKVCache() for _ in range(len(language_model.layers))]


def _new_kv_cache_item() -> Any:
    try:
        from mlx_vlm.models.cache import KVCache

        return KVCache()
    except ImportError:
        return _SimpleKVCache()


def _sample_token(logits_2d: mx.array, top_p: float, temperature: float) -> mx.array:
    if temperature == 0:
        return mx.argmax(logits_2d, axis=-1)
    from mlx_vlm.sample_utils import top_p_sampling

    return top_p_sampling(logits_2d, top_p, temperature)


def _apply_rotary_pos_emb(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
    cos_e = mx.expand_dims(cos, axis=1)
    sin_e = mx.expand_dims(sin, axis=1)
    half_q = q.shape[-1] // 2
    q_rot = mx.concatenate([-q[..., half_q:], q[..., :half_q]], axis=-1)
    half_k = k.shape[-1] // 2
    k_rot = mx.concatenate([-k[..., half_k:], k[..., :half_k]], axis=-1)
    return (q * cos_e) + (q_rot * sin_e), (k * cos_e) + (k_rot * sin_e)


class PromptKVCacheManager:
    """Step 1: Pre-warmed system/tool prompt KV cache with immutable longest-prefix restore."""

    def __init__(self) -> None:
        self.prefix_ids: list[int] = []
        self.layer_states: list[tuple[mx.array, mx.array]] = []
        self.offset: int = 0

    @property
    def is_warm(self) -> bool:
        return bool(self.prefix_ids) and bool(self.layer_states)

    def warm(self, language_model: Any, prefix_ids: mx.array) -> int:
        cache = _make_kv_cache(language_model)
        embeds = language_model.model.embed_tokens(prefix_ids)
        seq_len = int(prefix_ids.shape[1])
        pos_ids = mx.arange(seq_len, dtype=mx.int32).reshape(1, -1)
        pos_ids = mx.broadcast_to(pos_ids, (3, 1, seq_len))
        language_model(prefix_ids, inputs_embeds=embeds, cache=cache, position_ids=pos_ids)
        states: list[tuple[mx.array, mx.array]] = []
        for c in cache:
            k, v = c.state
            k_slice = mx.contiguous(k[:, :, :seq_len, :])
            v_slice = mx.contiguous(v[:, :, :seq_len, :])
            states.append((k_slice, v_slice))
        mx.eval(*[arr for pair in states for arr in pair])
        self.prefix_ids = prefix_ids[0].tolist()
        self.layer_states = states
        self.offset = seq_len
        return seq_len

    def match_and_clone(self, full_ids: list[int]) -> tuple[int, list[Any] | None]:
        """Return (matched_prefix_len, cloned_kv_cache) for matching system/tool token prefix."""
        if not self.is_warm:
            return 0, None
        limit = min(len(self.prefix_ids), len(full_ids))
        matched = 0
        while matched < limit and self.prefix_ids[matched] == full_ids[matched]:
            matched += 1
        if matched < 32:
            return 0, None

        cloned: list[Any] = []
        for k_cached, v_cached in self.layer_states:
            c = _new_kv_cache_item()
            # Slice exactly to matched length so KVCache allocates a fresh buffer on first append
            c.keys = k_cached[:, :, :matched, :]
            c.values = v_cached[:, :, :matched, :]
            c.offset = matched
            cloned.append(c)
        return matched, cloned


class StatefulCausalCode2Wav:
    """Step 3: Causal sliding-window=72 KV-cached pre_transformer + conv context + crossfade."""

    def __init__(
        self,
        code2wav_model: Any,
        *,
        sliding_window: int = 72,
        conv_context_frames: int = 4,
        crossfade_samples: int = 192,
        use_fused_metal: bool = True,
    ) -> None:
        self.model = code2wav_model
        self.sliding_window = max(8, int(sliding_window))
        self.conv_context_frames = max(0, int(conv_context_frames))
        self.crossfade_samples = max(0, int(crossfade_samples))
        self.use_fused_metal = use_fused_metal
        self.total_upsample_factor = self._compute_upsample_factor()
        self.kv_cache: list[tuple[mx.array, mx.array] | None] = []
        self.offset: int = 0
        self.prev_hidden_tail: mx.array | None = None
        self.prev_tail_samples: np.ndarray | None = None
        self.reset()

    def _compute_upsample_factor(self) -> int:
        cfg = self.model.config
        factor = 1
        for r in cfg.upsampling_ratios:
            factor *= int(r)
        for r in cfg.upsample_rates:
            factor *= int(r)
        return factor

    def reset(self) -> None:
        n_layers = len(self.model.pre_transformer.layers)
        self.kv_cache = [None] * n_layers
        self.offset = 0
        self.prev_hidden_tail = None
        self.prev_tail_samples = None

    def _embed_codes(self, codes: mx.array) -> mx.array:
        offset_arr = mx.array(self.model.code_offset)
        shifted = codes + offset_arr
        if self.use_fused_metal and hasattr(self.model.code_embedding, "weight"):
            return fused_rvq_embed_gather_reduce(self.model.code_embedding.weight, shifted, average=True)
        return self.model.code_embedding(shifted).mean(1)

    def _step_pre_transformer(self, hidden: mx.array) -> mx.array:
        pre = self.model.pre_transformer
        B, L, _ = hidden.shape
        pos_ids = mx.arange(self.offset, self.offset + L, dtype=mx.int32).reshape(1, L)
        pos_ids = mx.broadcast_to(pos_ids, (B, L))
        cos, sin = pre.rotary_emb(hidden, pos_ids)

        for layer_idx, layer in enumerate(pre.layers):
            residual = hidden
            h_norm = layer.input_layernorm(hidden)
            attn = layer.self_attn
            h_shape = (B, L, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h_norm).reshape(*h_shape)).transpose(0, 2, 1, 3)
            k = attn.k_norm(attn.k_proj(h_norm).reshape(*h_shape)).transpose(0, 2, 1, 3)
            v = attn.v_proj(h_norm).reshape(*h_shape).transpose(0, 2, 1, 3)
            q, k = _apply_rotary_pos_emb(q, k, cos, sin)

            prev_kv = self.kv_cache[layer_idx]
            if prev_kv is not None:
                k_prev, v_prev = prev_kv
                k = mx.concatenate([k_prev, k], axis=2)
                v = mx.concatenate([v_prev, v], axis=2)

            kv_len = int(k.shape[2])
            # Exact causal + sliding-window mask over (L, kv_len)
            kv_start = (self.offset + L) - kv_len
            q_pos = (self.offset + mx.arange(L, dtype=mx.int32))[:, None]
            k_pos = (kv_start + mx.arange(kv_len, dtype=mx.int32))[None, :]
            diff = q_pos - k_pos
            valid = (diff >= 0) & (diff < self.sliding_window)
            mask = mx.where(valid, 0.0, -1e9).astype(q.dtype)[None, None, :, :]

            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scaling, mask=mask)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            attn_out = attn.o_proj(attn_out)
            hidden = residual + layer.self_attn_layer_scale(attn_out)

            residual = hidden
            h_mlp = layer.mlp(layer.post_attention_layernorm(hidden))
            hidden = residual + layer.mlp_layer_scale(h_mlp)

            # Retain at most sliding_window - 1 past frames for next chunk
            keep_n = self.sliding_window
            if kv_len > keep_n:
                k = k[:, :, -keep_n:, :]
                v = v[:, :, -keep_n:, :]
            self.kv_cache[layer_idx] = (k, v)

        self.offset += L
        return pre.norm(hidden)

    def _run_conv_decoder(self, hidden_seq: mx.array) -> mx.array:
        x = hidden_seq.transpose(0, 2, 1)
        for blocks in self.model.upsample:
            for block in blocks:
                x = block(x)
        for block in self.model.decoder:
            x = block(x)
        return mx.clip(x, -1.0, 1.0)

    def decode_chunk(self, codes_chunk: mx.array, *, is_final: bool = False) -> np.ndarray:
        """Decode (1, Q, L_chunk) codes incrementally using sliding-window KV cache + crossfade."""
        L_chunk = int(codes_chunk.shape[-1])
        if L_chunk == 0:
            if is_final and self.prev_tail_samples is not None:
                tail = self.prev_tail_samples
                self.prev_tail_samples = None
                return tail
            return np.zeros(0, dtype=np.float32)

        emb = self._embed_codes(codes_chunk)
        new_hidden = self._step_pre_transformer(emb)

        if self.prev_hidden_tail is not None:
            ctx_len = int(self.prev_hidden_tail.shape[1])
            conv_in = mx.concatenate([self.prev_hidden_tail, new_hidden], axis=1)
        else:
            ctx_len = 0
            conv_in = new_hidden

        wav_mx = self._run_conv_decoder(conv_in)
        mx.eval(wav_mx, new_hidden)
        if self.conv_context_frames > 0:
            self.prev_hidden_tail = conv_in[:, -self.conv_context_frames :, :]

        valid_start = ctx_len * self.total_upsample_factor
        raw_full = np.array(wav_mx[0, 0].astype(mx.float32), dtype=np.float32)

        # Extract cf overlap samples before valid_start when left context exists so crossfade preserves exact sample count
        cf = min(self.crossfade_samples, max(0, (L_chunk * self.total_upsample_factor) // 2))
        if self.prev_tail_samples is not None and cf > 0 and valid_start >= cf and len(self.prev_tail_samples) == cf:
            raw_wav = raw_full[valid_start - cf :]
            fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(cf, dtype=np.float32) / float(cf)))
            fade_out = 1.0 - fade_in
            blended = self.prev_tail_samples * fade_out + raw_wav[:cf] * fade_in
            raw_wav = np.concatenate([blended, raw_wav[cf:]])
        else:
            raw_wav = raw_full[valid_start:]
            if self.prev_tail_samples is not None:
                raw_wav = np.concatenate([self.prev_tail_samples, raw_wav])

        if not is_final and cf > 0 and len(raw_wav) > cf:
            self.prev_tail_samples = raw_wav[-cf:].copy()
            return raw_wav[:-cf]
        self.prev_tail_samples = None
        return raw_wav


def patch_fused_metal_modules(model: Any) -> None:
    """Step 5: Enable fused SDPA in AuT and fused SnakeBeta Metal kernels in Code2Wav (process-wide class patch)."""
    # Patch AuT attention class safely without breaking instance attributes
    audio_tower = getattr(getattr(model, "thinker", None), "audio_tower", None)
    if audio_tower is not None and getattr(audio_tower, "layers", None):
        attn_cls = type(audio_tower.layers[0].self_attn)
        if not getattr(attn_cls, "_fae_sdpa_patched", False):
            def _sdpa_call(self, hidden_states: mx.array, cu_seqlens: mx.array, attention_mask: Any = None) -> mx.array:
                seq_length = hidden_states.shape[0]
                q = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1).transpose(1, 0, 2)[None]
                k = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1).transpose(1, 0, 2)[None]
                v = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1).transpose(1, 0, 2)[None]
                lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
                if not lengths:
                    lengths = [seq_length]
                if len(lengths) == 1 and lengths[0] == seq_length:
                    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling)
                else:
                    outs = []
                    offset = 0
                    for length in lengths:
                        if length <= 0:
                            continue
                        end = offset + length
                        outs.append(
                            mx.fast.scaled_dot_product_attention(
                                q[:, :, offset:end],
                                k[:, :, offset:end],
                                v[:, :, offset:end],
                                scale=self.scaling,
                            )
                        )
                        offset = end
                    out = mx.concatenate(outs, axis=2) if outs else mx.zeros_like(q)
                out = out.transpose(0, 2, 1, 3).reshape(seq_length, -1)
                return self.out_proj(out)

            attn_cls.__call__ = _sdpa_call
            attn_cls._fae_sdpa_patched = True

    code2wav = getattr(model, "code2wav", None)
    if code2wav is not None:
        from mlx_vlm.models.qwen3_omni_moe.code2wav import SnakeBeta

        if not getattr(SnakeBeta, "_fae_metal_patched", False):
            SnakeBeta.__call__ = lambda self, hidden_states: fused_snake_beta(hidden_states, self.alpha, self.beta)
            SnakeBeta._fae_metal_patched = True


def quantize_talker_inplace(model: Any, bits: int = 8, group_size: int = 64) -> int:
    """Step 4: Quantize Talker weights in-memory (8-bit or 4-bit), keeping Code2Wav in bf16."""
    if bits not in (4, 8):
        return 0
    talker = getattr(model, "talker", None)
    if talker is None:
        return 0

    quantized_count = 0

    def _predicate(path: str, module: Any) -> bool | dict[str, Any]:
        nonlocal quantized_count
        if not hasattr(module, "to_quantized"):
            return False
        if isinstance(module, nn.QuantizedLinear):
            return False
        if hasattr(module, "weight") and module.weight.shape[-1] % group_size != 0:
            return False
        if path.endswith("mlp.gate"):
            quantized_count += 1
            return {"group_size": group_size, "bits": 8}
        quantized_count += 1
        return {"group_size": group_size, "bits": bits}

    nn.quantize(talker, group_size=group_size, bits=bits, class_predicate=_predicate)
    mx.eval(talker.parameters())
    return quantized_count


def evaluate_talker_voice_quality_ab(
    ref_wav: np.ndarray,
    cand_wav: np.ndarray,
    *,
    sr: int = 24000,
    min_mel_cos: float = 0.90,
    max_lsd_db: float = 3.5,
) -> dict[str, Any]:
    """Step 4 objective voice-quality A/B check (SNR, Log-Spectral Distortion, Mel Cosine Similarity)."""
    ref = np.asarray(ref_wav, dtype=np.float32).reshape(-1)
    cand = np.asarray(cand_wav, dtype=np.float32).reshape(-1)
    n = min(len(ref), len(cand))
    if n < 512:
        return {"snr_db": 0.0, "lsd_db": 99.0, "mel_cosine_sim": 0.0, "rms_ratio": 0.0, "passes_gate": False}

    r = ref[:n]
    c = cand[:n]
    noise = r - c
    sig_pow = float(np.mean(r**2)) + 1e-12
    noise_pow = float(np.mean(noise**2)) + 1e-12
    snr_db = 10.0 * math.log10(sig_pow / noise_pow)

    # Short-time magnitude spectra with -60 dB floor relative to peak for Log-Spectral Distortion
    win = 512
    hop = 256
    hann = np.hanning(win).astype(np.float32)
    frames_r = [np.abs(np.fft.rfft(r[i : i + win] * hann)) for i in range(0, n - win + 1, hop)]
    frames_c = [np.abs(np.fft.rfft(c[i : i + win] * hann)) for i in range(0, n - win + 1, hop)]
    raw_r = np.stack(frames_r, axis=0)
    raw_c = np.stack(frames_c, axis=0)
    floor = max(float(np.max(raw_r)) * 1e-3, 1e-6)
    spec_r = np.maximum(raw_r, floor)
    spec_c = np.maximum(raw_c, floor)

    log_diff = 20.0 * (np.log10(spec_r) - np.log10(spec_c))
    lsd_db = float(np.mean(np.sqrt(np.mean(log_diff**2, axis=1))))

    vr = np.log1p(spec_r).reshape(-1)
    vc = np.log1p(spec_c).reshape(-1)
    mel_cos = float(np.dot(vr, vc) / ((np.linalg.norm(vr) * np.linalg.norm(vc)) + 1e-12))

    ltas_r = np.log1p(np.mean(spec_r, axis=0))
    ltas_c = np.log1p(np.mean(spec_c, axis=0))
    ltas_cos = float(np.dot(ltas_r, ltas_c) / ((np.linalg.norm(ltas_r) * np.linalg.norm(ltas_c)) + 1e-12))

    rms_r = float(np.sqrt(np.mean(r**2))) + 1e-9
    rms_c = float(np.sqrt(np.mean(c**2))) + 1e-9
    rms_ratio = rms_c / rms_r
    dur_ref = len(ref) / float(sr)
    dur_cand = len(cand) / float(sr)
    dur_ratio = dur_cand / max(dur_ref, 1e-4)
    passes = (
        mel_cos >= min_mel_cos
        and lsd_db <= max_lsd_db
        and 0.6 <= rms_ratio <= 1.6
        and 0.6 <= dur_ratio <= 1.6
        and rms_c > 0.01
    )

    return {
        "snr_db": round(snr_db, 2),
        "lsd_db": round(lsd_db, 3),
        "mel_cosine_sim": round(mel_cos, 4),
        "ltas_cosine_sim": round(ltas_cos, 4),
        "rms_ratio": round(rms_ratio, 3),
        "duration_ref_s": round(dur_ref, 2),
        "duration_cand_s": round(dur_cand, 2),
        "passes_gate": bool(passes),
    }


class StreamingAuTEncoder:
    """Step 6: Chunked streaming AuT encoder processing 1.0s (100 mel-frame) chunks during speech."""

    def __init__(self, feature_extractor: Any, audio_tower: Any, sample_rate: int = 16000) -> None:
        self.feature_extractor = feature_extractor
        self.audio_tower = audio_tower
        self.sample_rate = sample_rate
        self.chunk_samples = sample_rate  # 1.0s chunks -> 100 mel frames -> 13 audio tokens
        self._pcm_buffer: list[np.ndarray] = []
        self._buffered_samples = 0
        self._encoded_chunks: list[mx.array] = []
        self._total_audio_tokens = 0
        self.tail_encode_ms = 0.0

    def reset(self) -> None:
        self._pcm_buffer.clear()
        self._buffered_samples = 0
        self._encoded_chunks.clear()
        self._total_audio_tokens = 0
        self.tail_encode_ms = 0.0

    def _encode_pcm_segment(self, pcm: np.ndarray) -> mx.array:
        feats = self.feature_extractor([pcm], sampling_rate=self.sample_rate, return_tensors="np", padding=True)
        mel = mx.array(feats["input_features"])
        mask = feats["attention_mask"]
        mel_frames = mel.shape[-1]
        mel_lens = mask.sum(-1)
        if mask.shape[-1] > mel_frames:
            mel_lens = mel_lens // (mask.shape[-1] // mel_frames)
        # Transpose to (mel_bins, T)
        mel_2d = mel[0, :, : int(mel_lens[0])]
        out = self.audio_tower(mel_2d, feature_lens=mx.array([int(mel_lens[0])], dtype=mx.int32))
        mx.eval(out)
        return out

    def push_audio_chunk(self, pcm_frame: np.ndarray) -> int:
        """Buffer incoming user speech; eagerly encode completed 1.0s AuT chunks during speech."""
        arr = np.asarray(pcm_frame, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return 0
        self._pcm_buffer.append(arr)
        self._buffered_samples += len(arr)
        encoded_new = 0
        while self._buffered_samples >= self.chunk_samples:
            full = np.concatenate(self._pcm_buffer)
            seg = full[: self.chunk_samples]
            rem = full[self.chunk_samples :]
            self._pcm_buffer = [rem] if len(rem) > 0 else []
            self._buffered_samples = len(rem)
            feat = self._encode_pcm_segment(seg)
            self._encoded_chunks.append(feat)
            self._total_audio_tokens += int(feat.shape[0])
            encoded_new += 1
        return encoded_new

    def finalize_on_vad_eos(self) -> tuple[mx.array, float]:
        """Encode ONLY remaining <1s tail upon VAD end-of-speech prediction and return full audio embeds."""
        t0 = time.perf_counter()
        if self._buffered_samples > 0:
            tail = np.concatenate(self._pcm_buffer)
            self._pcm_buffer.clear()
            self._buffered_samples = 0
            tail_feat = self._encode_pcm_segment(tail)
            self._encoded_chunks.append(tail_feat)
            self._total_audio_tokens += int(tail_feat.shape[0])
        elif not self._encoded_chunks:
            # Edge case: empty audio
            empty_feat = self._encode_pcm_segment(np.zeros(1600, dtype=np.float32))
            self._encoded_chunks.append(empty_feat)
            self._total_audio_tokens += int(empty_feat.shape[0])

        full_feats = (
            self._encoded_chunks[0]
            if len(self._encoded_chunks) == 1
            else mx.concatenate(self._encoded_chunks, axis=0)
        )
        mx.eval(full_feats)
        self.tail_encode_ms = (time.perf_counter() - t0) * 1000.0
        return full_feats, self.tail_encode_ms


class IdleAckBank:
    """Step 7: Pre-rendered native-voice acknowledgements gated strictly to slow tool turns (>400 ms)."""

    def __init__(self, delay_ms: float = 400.0, sample_rate: int = 24000) -> None:
        self.delay_ms = delay_ms
        self.sample_rate = sample_rate
        self.clips: dict[str, np.ndarray] = {}

    def populate_from_synth(self, synth_fn: Callable[[str], np.ndarray], phrases: tuple[str, ...] = DEFAULT_ACK_PHRASES) -> None:
        for p in phrases:
            wav = np.asarray(synth_fn(p), dtype=np.float32).reshape(-1)
            if len(wav) > 0:
                self.clips[p] = wav

    def maybe_select_ack(
        self,
        *,
        is_tool_turn: bool,
        elapsed_since_eos_ms: float,
        enabled: bool = True,
    ) -> np.ndarray | None:
        """Strictly return an ack ONLY for slow tool-call turns (>delay_ms); NEVER for direct replies."""
        if not enabled or not is_tool_turn or not self.clips:
            return None
        if elapsed_since_eos_ms <= self.delay_ms:
            return None
        first_key = next(iter(self.clips))
        return self.clips[first_key]


class MlxOmniEngine:
    """Native MLX Qwen3-Omni runtime implementing composable Steps 1-7 optimizations."""

    def __init__(
        self,
        cfg: FaeConfig,
        executor: X0xToolExecutor | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        flags: MlxOptimizationFlags | None = None,
        playback: AudioPlaybackBuffer | None = None,
    ) -> None:
        self.cfg = cfg
        self.executor = executor
        self.flags = flags or MlxOptimizationFlags.for_step(cfg.mlx_step)
        if tools is None:
            default_tools = Path(__file__).resolve().parent.parent / "schemas" / "x0x_tools.json"
            tools = json.loads(default_tools.read_text(encoding="utf-8"))
        self.full_tools = tools
        self.active_tools = build_concise_tools(tools) if self.flags.concise_prompt else tools

        self.model: Any = None
        self.processor: Any = None
        self.prefix_cache = PromptKVCacheManager()
        self.barge_in = BargeInController(playback=playback)
        self.ack_bank = IdleAckBank(delay_ms=self.flags.idle_ack_delay_ms, sample_rate=cfg.sample_rate_out)
        self._stateful_code2wav: StatefulCausalCode2Wav | None = None
        self._mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fae-mlx")
        self._active_ack_cancel: Callable[[], None] | None = None
        self._loaded = False
        self.last_timings = TurnTimings()

    def close(self) -> None:
        self._mlx_executor.shutdown(wait=False)

    async def _run_mlx(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run synchronous MLX/Metal work on the dedicated single-thread executor so asyncio stays responsive."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._mlx_executor, lambda: fn(*args, **kwargs))

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        from mlx_vlm import load

        model_path = self.cfg.mlx_model_path or self.cfg.quantized_model_path or self.cfg.model
        self.model, self.processor = load(model_path)

        if self.flags.talker_quant_bits in (4, 8):
            quantize_talker_inplace(self.model, bits=self.flags.talker_quant_bits, group_size=64)

        if self.flags.fused_metal_kernels:
            patch_fused_metal_modules(self.model)

        if self.flags.stateful_code2wav and self.model.code2wav is not None:
            self._stateful_code2wav = StatefulCausalCode2Wav(
                self.model.code2wav,
                sliding_window=self.flags.code2wav_sliding_window,
                conv_context_frames=self.flags.code2wav_conv_context_frames,
                crossfade_samples=self.flags.code2wav_crossfade_samples,
                use_fused_metal=self.flags.fused_metal_kernels,
            )

        mx.eval(self.model.parameters())
        self._loaded = True

    def interrupt(self) -> int:
        if self._active_ack_cancel is not None:
            self._active_ack_cancel()
        return self.barge_in.trigger()

    def warmup(self, system_prompt: str) -> dict[str, Any]:
        """Step 1 & Step 7: Pre-warm system+tools KV cache and optionally pre-render native idle acks."""
        self.ensure_loaded()
        sys_txt = build_concise_system_prompt(system_prompt) if self.flags.concise_prompt else system_prompt
        info: dict[str, Any] = {"prefix_tokens": 0, "idle_acks_rendered": 0}

        if self.flags.prewarm_kv_cache:
            prefix_str = self.processor.apply_chat_template(
                [{"role": "system", "content": sys_txt}],
                tools=self.active_tools,
                add_generation_prompt=False,
                tokenize=False,
            )
            prefix_ids = mx.array([self.processor.tokenizer.encode(prefix_str, add_special_tokens=False)], dtype=mx.int32)
            info["prefix_tokens"] = self.prefix_cache.warm(self.model.thinker.language_model, prefix_ids)

        if self.flags.idle_ack_enabled and not self.ack_bank.clips:
            self.ack_bank.populate_from_synth(lambda phrase: self._render_phrase_native(phrase))
            info["idle_acks_rendered"] = len(self.ack_bank.clips)
        return info

    def _render_phrase_native(self, phrase: str) -> np.ndarray:
        """Render a short phrase with the frozen Talker + Code2Wav for Step 7 idle acknowledgement."""
        self.ensure_loaded()
        if self.model.talker is None or self.model.code2wav is None:
            return np.zeros(0, dtype=np.float32)

        tok = self.processor.tokenizer
        im_start = self.model.config.im_start_token_id
        im_end = self.model.config.im_end_token_id
        asst_tok = self.model.config.assistant_token_id
        nl_ids = tok.encode("\n", add_special_tokens=False)
        phrase_ids = tok.encode(phrase, add_special_tokens=False)
        seq = [im_start, asst_tok, *nl_ids, *phrase_ids, im_end]
        seq_arr = mx.array([seq], dtype=mx.int32)
        embeds = self.model.thinker.language_model.model.embed_tokens(seq_arr)
        speaker_id = self.model.config.talker_config.speaker_id.get(self.cfg.speaker.lower(), 2301)

        special = mx.array(
            [[self.model.config.tts_bos_token_id, self.model.config.tts_eos_token_id, self.model.config.tts_pad_token_id]],
            dtype=mx.int32,
        )
        sp_proj = self.model.talker.text_projection(self.model.thinker.language_model.model.embed_tokens(special))
        tts_bos, tts_eos, tts_pad = sp_proj[:, 0:1], sp_proj[:, 1:2], sp_proj[:, 2:3]

        talker_in_embeds, talker_in_ids, trailing = self.model._get_talker_assistant_parts(
            0, len(seq), speaker_id, embeds, tts_pad, tts_bos, tts_eos
        )
        res = self.model.talker.generate(
            inputs_embeds=talker_in_embeds,
            trailing_text_hidden=trailing,
            tts_pad_embed=tts_pad,
            talker_input_ids=talker_in_ids,
            max_new_tokens=96,
            temperature=0.0,
            top_p=1.0,
        )
        valid_codes = [h[-1] for h in res.hidden_states if h[-1] is not None]
        if not valid_codes:
            return np.zeros(0, dtype=np.float32)
        codes = mx.stack(valid_codes, axis=1).transpose(0, 2, 1)
        wav = self.model.code2wav(codes=codes)
        mx.eval(wav)
        return np.array(wav[0, 0].astype(mx.float32), dtype=np.float32)

    def _prepare_thinker_inputs(
        self,
        messages: list[dict[str, Any]],
        audio_arr: np.ndarray,
        *,
        precomputed_audio_features: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, dict[str, Any]]:
        prompt_text = self.processor.apply_chat_template(
            messages,
            tools=self.active_tools,
            add_generation_prompt=True,
            tokenize=False,
        )
        if precomputed_audio_features is not None:
            # Build text token IDs replacing <|audio_pad|> with N audio placeholder tokens
            n_audio = int(precomputed_audio_features.shape[0])
            audio_pad = self.processor.audio_token
            expanded = prompt_text.replace(audio_pad, audio_pad * n_audio, 1)
            input_ids = mx.array([self.processor.tokenizer.encode(expanded, add_special_tokens=False)], dtype=mx.int32)
            embeds = self.model.thinker.language_model.model.embed_tokens(input_ids)
            _, _, audio_mask = self.model.thinker.get_placeholder_mask(input_ids, inputs_embeds=embeds)
            from mlx_vlm.models.qwen3_omni_moe.thinker import masked_scatter

            embeds = masked_scatter(embeds, audio_mask, precomputed_audio_features.astype(embeds.dtype))
            pos_ids, _ = self.model.thinker.language_model.get_rope_index(input_ids, None, None, None)
            # Audio+text only (pos_ids[0] assumes identical 3-axis MRoPE coordinates; image/video would need full 3D MRoPE).
            if pos_ids.ndim == 3:
                pos_ids = pos_ids[0]
            return input_ids, embeds, pos_ids, {}

        inputs = self.processor(
            text=prompt_text,
            audio=[audio_arr],
            sampling_rate=self.cfg.sample_rate_in,
            return_tensors="np",
            padding=True,
        )
        mlx_in = {k: mx.array(v) for k, v in inputs.items()}
        t_enc0 = time.perf_counter()
        audio_features = None
        if mlx_in.get("input_features") is not None:
            audio_features = self.model.thinker.get_audio_features(
                mlx_in["input_features"],
                feature_attention_mask=mlx_in.get("feature_attention_mask"),
                audio_feature_lengths=mlx_in.get("audio_feature_lengths"),
            )
            mx.eval(audio_features)
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0
        if audio_features is not None:
            embeds = self.model.thinker.language_model.model.embed_tokens(mlx_in["input_ids"])
            _, _, audio_mask = self.model.thinker.get_placeholder_mask(mlx_in["input_ids"], inputs_embeds=embeds)
            from mlx_vlm.models.qwen3_omni_moe.thinker import masked_scatter

            embeds = masked_scatter(embeds, audio_mask, audio_features.astype(embeds.dtype))
            pos_ids, _ = self.model.thinker.language_model.get_rope_index(mlx_in["input_ids"], None, None, None)
            # Audio+text only (pos_ids[0] assumes identical 3-axis MRoPE coordinates; image/video would need full 3D MRoPE).
            if pos_ids.ndim == 3:
                pos_ids = pos_ids[0]
            return mlx_in["input_ids"], embeds, pos_ids, {"audio_encode_ms": enc_ms, "audio_features": audio_features}
        feat_out = self.model.thinker.get_input_embeddings(**mlx_in)
        mx.eval(feat_out.inputs_embeds)
        return mlx_in["input_ids"], feat_out.inputs_embeds, feat_out.position_ids, {"audio_encode_ms": enc_ms}

    def _run_thinker_prefill(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        position_ids: mx.array,
        *,
        capture_hidden: bool = True,
    ) -> tuple[mx.array, mx.array | None, list[Any], int]:
        lm = self.model.thinker.language_model
        target_layer_idx = self.model.config.talker_config.accept_hidden_layer
        full_ids_list = input_ids[0].tolist()
        matched, cloned_cache = (
            self.prefix_cache.match_and_clone(full_ids_list)
            if self.flags.prewarm_kv_cache
            else (0, None)
        )

        if cloned_cache is not None and matched > 0 and matched < len(full_ids_list):
            turn_cache = cloned_cache
            run_ids = input_ids[:, matched:]
            run_embeds = inputs_embeds[:, matched:, :]
            run_pos = position_ids[:, matched:] if position_ids.ndim == 2 else position_ids[:, :, matched:]
        else:
            turn_cache = _make_kv_cache(lm)
            run_ids = input_ids
            run_embeds = inputs_embeds
            run_pos = position_ids
            matched = 0

        outputs = lm(
            run_ids,
            inputs_embeds=run_embeds,
            cache=turn_cache,
            position_ids=run_pos,
            output_hidden_state_idx=(target_layer_idx + 1) if capture_hidden else None,
        )
        mx.eval(outputs.logits)
        return outputs.logits[:, -1, :], outputs.hidden_states, turn_cache, matched

    def _decode_step_thinker(self, token_arr: mx.array, turn_cache: list[Any], capture_hidden: bool) -> tuple[mx.array, mx.array | None]:
        lm = self.model.thinker.language_model
        target_layer_idx = self.model.config.talker_config.accept_hidden_layer
        out = lm(
            token_arr,
            cache=turn_cache,
            output_hidden_state_idx=(target_layer_idx + 1) if capture_hidden else None,
        )
        return out.logits[:, -1, :], out.hidden_states

    def _prepare_talker_user_segment(
        self,
        tail_ids: mx.array,
        tail_embeds: mx.array,
        tail_hidden: mx.array,
    ) -> mx.array:
        cfg = self.model.config
        im_starts = np.where(np.array(tail_ids[0] == cfg.im_start_token_id))[0].tolist()
        im_starts.append(int(tail_ids.shape[1]))
        mm_mask = (
            (tail_ids == cfg.thinker_config.audio_token_id)
            | (tail_ids == cfg.thinker_config.image_token_id)
            | (tail_ids == cfg.thinker_config.video_token_id)
        )
        parts: list[mx.array] = []
        for idx in range(len(im_starts) - 1):
            st, ed = im_starts[idx], im_starts[idx + 1]
            role = int(tail_ids[0, st + 1])
            if role == cfg.user_token_id:
                parts.append(self.model._get_talker_user_parts(st, ed, mm_mask, tail_hidden, tail_embeds))
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    def _talker_code_predictor_step(
        self,
        token: mx.array,
        past_hidden: mx.array,
        trailing_embed: mx.array,
        temperature: float = 0.0,
        top_p: float = 0.8,
    ) -> tuple[mx.array, mx.array]:
        """Run 16-codebook MTP step with optional compiled/fused RVQ reduction."""
        talker = self.model.talker
        last_id_hidden = talker.model.codec_embedding(token)
        cp_in = mx.concatenate([past_hidden, last_id_hidden], axis=1)
        cp_cache = [_new_kv_cache_item() for _ in range(len(talker.code_predictor.model.layers))]
        cp_logits, _, _ = talker.code_predictor(inputs_embeds=cp_in, past_key_values=cp_cache, use_cache=True)
        cp_tok = _sample_token(cp_logits[:, -1, :], top_p, temperature)

        codes = [token, cp_tok[:, None]]
        hiddens = [last_id_hidden]
        for cp_step in range(1, talker.config.num_code_groups - 1):
            cp_logits, _, cp_emb = talker.code_predictor(
                input_ids=cp_tok[:, None],
                past_key_values=cp_cache,
                use_cache=True,
                generation_steps=cp_step,
            )
            hiddens.append(cp_emb)
            cp_tok = _sample_token(cp_logits[:, -1, :], top_p, temperature)
            codes.append(cp_tok[:, None])

        hiddens.append(talker.code_predictor.model.codec_embedding[-1](cp_tok[:, None]))
        summed = mx.sum(mx.concatenate(hiddens, axis=1), axis=1, keepdims=True)
        next_embed = summed + trailing_embed
        residual_codes = mx.concatenate(codes, axis=1)
        return next_embed, residual_codes

    def _stream_talker_and_code2wav(
        self,
        *,
        user_talker_embed: mx.array,
        first_token_id: int,
        thinker_token_iter: Iterator[int],
        max_talker_frames: int = 400,
        temperature: float = 0.0,
        stop_event: threading.Event | None = None,
        on_first_audio: Callable[[], None] | None = None,
        stream_to_playback: bool = True,
    ) -> tuple[list[int], np.ndarray, float, float, int, float]:
        """Step 2+3+5: Stream Talker overlapped with Thinker token 1->N + chunked Code2Wav."""
        cfg = self.model.config
        talker = self.model.talker
        embed_fn = self.model.thinker.language_model.model.embed_tokens
        speaker_id = cfg.talker_config.speaker_id.get(self.cfg.speaker.lower(), 2301)

        special = mx.array([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]], dtype=mx.int32)
        sp_proj = talker.text_projection(embed_fn(special))
        tts_bos, tts_eos, tts_pad = sp_proj[:, 0:1], sp_proj[:, 1:2], sp_proj[:, 2:3]

        # Assistant header: <|im_start|>assistant\n + first generated token
        nl_ids = self.processor.tokenizer.encode("\n", add_special_tokens=False)
        header_ids = [cfg.im_start_token_id, cfg.assistant_token_id, *nl_ids, first_token_id]
        header_embeds = embed_fn(mx.array([header_ids], dtype=mx.int32))
        asst_in, _, _ = self.model._get_talker_assistant_parts(
            0, len(header_ids), speaker_id, header_embeds, tts_pad, tts_bos, tts_eos
        )
        talker_prompt_embeds = mx.concatenate([user_talker_embed, asst_in], axis=1)

        t_talker0 = time.perf_counter()
        talker_cache = [_new_kv_cache_item() for _ in range(talker.config.text_config.num_hidden_layers)]
        logits, hidden = talker(inputs_embeds=talker_prompt_embeds, past_key_values=talker_cache, use_cache=True)
        tok = _sample_token(logits[:, -1, :], 1.0, temperature)
        mx.eval(tok, hidden)
        past_hidden = hidden[:, -1:]

        generated_text_ids = [first_token_id]
        thinker_done = first_token_id == IM_END_ID
        trailing_queue: list[mx.array] = []

        def _is_stopped() -> bool:
            return self.barge_in.is_aborted or (stop_event is not None and stop_event.is_set())

        def _next_trailing() -> mx.array:
            nonlocal thinker_done
            if not trailing_queue and not thinker_done:
                try:
                    nxt = next(thinker_token_iter)
                    if nxt == IM_END_ID:
                        thinker_done = True
                        trailing_queue.append(tts_eos)
                    else:
                        generated_text_ids.append(nxt)
                        emb = embed_fn(mx.array([[nxt]], dtype=mx.int32))
                        trailing_queue.append(talker.text_projection(emb))
                except StopIteration:
                    thinker_done = True
                    trailing_queue.append(tts_eos)
            if trailing_queue:
                return trailing_queue.pop(0)
            return tts_pad

        first_chunk_n = self.flags.first_chunk_frames if self.flags.overlap_talker else 300
        next_chunk_n = self.flags.code2wav_chunk_frames if self.flags.stateful_code2wav else 300
        if self._stateful_code2wav is not None:
            self._stateful_code2wav.reset()

        pending_frames: list[mx.array] = []
        audio_chunks: list[np.ndarray] = []
        talker_first_chunk_ms = 0.0
        code2wav_first_chunk_ms = 0.0
        first_audio_abs_ts = 0.0
        first_audio_done = False
        frames_generated = 0
        enqueued_to_playback = False

        def _emit_chunk(wav_np: np.ndarray) -> None:
            nonlocal first_audio_done, first_audio_abs_ts, enqueued_to_playback
            if _is_stopped() or len(wav_np) == 0:
                return
            if not first_audio_done and on_first_audio is not None:
                on_first_audio()
            audio_chunks.append(wav_np)
            if stream_to_playback and self.barge_in._playback is not None:
                self.barge_in._playback.enqueue(wav_np)
                enqueued_to_playback = True

        for _frame_idx in range(max_talker_frames):
            if _is_stopped():
                break
            tok_scalar = int(tok.item())
            if tok_scalar == talker.config.codec_eos_token_id:
                break

            trail_emb = _next_trailing()
            if _is_stopped():
                break
            next_in, res_codes = self._talker_code_predictor_step(tok[:, None], past_hidden, trail_emb, temperature=temperature)
            logits, hidden = talker(inputs_embeds=next_in, past_key_values=talker_cache, use_cache=True)
            tok = _sample_token(logits[:, -1, :], 1.0, temperature)
            mx.eval(res_codes, tok, hidden)
            past_hidden = hidden[:, -1:]
            pending_frames.append(res_codes)
            frames_generated += 1

            target_n = first_chunk_n if not first_audio_done else next_chunk_n
            if len(pending_frames) >= target_n:
                if not first_audio_done:
                    talker_first_chunk_ms = (time.perf_counter() - t_talker0) * 1000.0
                t_c2w = time.perf_counter()
                codes_chunk = mx.stack(pending_frames, axis=1).transpose(0, 2, 1)
                pending_frames.clear()
                if self._stateful_code2wav is not None and self.flags.stateful_code2wav:
                    wav_np = self._stateful_code2wav.decode_chunk(codes_chunk, is_final=False)
                else:
                    wav_mx = self.model.code2wav(codes=codes_chunk)
                    mx.eval(wav_mx)
                    wav_np = np.array(wav_mx[0, 0].astype(mx.float32), dtype=np.float32)
                if not first_audio_done:
                    now_ts = time.perf_counter()
                    code2wav_first_chunk_ms = (now_ts - t_c2w) * 1000.0
                    first_audio_abs_ts = now_ts
                    _emit_chunk(wav_np)
                    first_audio_done = True
                else:
                    _emit_chunk(wav_np)

        # Drain any remaining Thinker text tokens if Talker finished early (never on barge-in or mid-stream tool)
        while not thinker_done and not _is_stopped():
            try:
                nxt = next(thinker_token_iter)
                if nxt == IM_END_ID:
                    thinker_done = True
                else:
                    generated_text_ids.append(nxt)
            except StopIteration:
                thinker_done = True

        if pending_frames and not _is_stopped():
            if not first_audio_done:
                talker_first_chunk_ms = (time.perf_counter() - t_talker0) * 1000.0
            t_c2w = time.perf_counter()
            codes_chunk = mx.stack(pending_frames, axis=1).transpose(0, 2, 1)
            if self._stateful_code2wav is not None and self.flags.stateful_code2wav:
                wav_np = self._stateful_code2wav.decode_chunk(codes_chunk, is_final=True)
            else:
                wav_mx = self.model.code2wav(codes=codes_chunk)
                mx.eval(wav_mx)
                wav_np = np.array(wav_mx[0, 0].astype(mx.float32), dtype=np.float32)
            if not first_audio_done:
                now_ts = time.perf_counter()
                code2wav_first_chunk_ms = (now_ts - t_c2w) * 1000.0
                first_audio_abs_ts = now_ts
                _emit_chunk(wav_np)
                first_audio_done = True
            else:
                _emit_chunk(wav_np)
        elif self._stateful_code2wav is not None and self.flags.stateful_code2wav and not _is_stopped():
            tail = self._stateful_code2wav.decode_chunk(mx.zeros((1, 16, 0), dtype=mx.int32), is_final=True)
            _emit_chunk(tail)

        # If aborted mid-stream due to late <tool_call> detection, drop unplayed audio without touching barge_in
        if stop_event is not None and stop_event.is_set() and enqueued_to_playback and self.barge_in._playback is not None:
            self.barge_in._playback.interrupt()

        full_wav = np.concatenate(audio_chunks) if audio_chunks else np.zeros(0, dtype=np.float32)
        if not first_audio_done:
            first_audio_abs_ts = time.perf_counter()
        return generated_text_ids, full_wav, talker_first_chunk_ms, code2wav_first_chunk_ms, frames_generated, first_audio_abs_ts

    def _ensure_warm_sync(self, system_prompt: str) -> None:
        self.ensure_loaded()
        if not self.prefix_cache.is_warm and self.flags.prewarm_kv_cache:
            self.warmup(system_prompt)

    def _make_thinker_iter(self, first_tok: int, cache_ref: list[Any], max_toks: int = 160) -> Iterator[int]:
        cur = first_tok
        for _ in range(max_toks - 1):
            if self.barge_in.is_aborted or cur == IM_END_ID:
                return
            nxt_logits, _ = self._decode_step_thinker(mx.array([[cur]], dtype=mx.int32), cache_ref, False)
            nxt = int(mx.argmax(nxt_logits, axis=-1).item())
            mx.eval(nxt_logits)
            yield nxt
            cur = nxt

    def _prefill_and_gate_sync(
        self,
        messages: list[dict[str, Any]],
        audio_arr: np.ndarray,
        cached_audio_features: mx.array | None,
    ) -> dict[str, Any]:
        input_ids, inputs_embeds, pos_ids, prep_meta = self._prepare_thinker_inputs(
            messages,
            audio_arr,
            precomputed_audio_features=cached_audio_features,
        )
        t_pf = time.perf_counter()
        logits, tail_hidden, turn_cache, matched = self._run_thinker_prefill(
            input_ids, inputs_embeds, pos_ids, capture_hidden=True
        )
        tok1 = int(mx.argmax(logits, axis=-1).item())
        ttft_ms = (time.perf_counter() - t_pf) * 1000.0

        gate = ToolCallStreamGate()
        prefix_tokens = [tok1]
        gate_state = gate.feed(tok1, self.processor.tokenizer.decode([tok1]))
        # Resolve 'hold' (e.g., leading '<') before releasing audio to Talker
        while (
            gate_state == "hold"
            and not self.barge_in.is_aborted
            and prefix_tokens[-1] != IM_END_ID
            and len(prefix_tokens) < 160
        ):
            nxt_logits, _ = self._decode_step_thinker(
                mx.array([[prefix_tokens[-1]]], dtype=mx.int32), turn_cache, False
            )
            nxt = int(mx.argmax(nxt_logits, axis=-1).item())
            mx.eval(nxt_logits)
            prefix_tokens.append(nxt)
            if nxt == IM_END_ID:
                break
            gate_state = gate.feed(nxt, self.processor.tokenizer.decode([nxt]))

        if gate_state == "hold":
            gate_state = "stream"

        return {
            "input_ids": input_ids,
            "inputs_embeds": inputs_embeds,
            "prep_meta": prep_meta,
            "tail_hidden": tail_hidden,
            "turn_cache": turn_cache,
            "matched": matched,
            "ttft_ms": ttft_ms,
            "gate": gate,
            "gate_state": gate_state,
            "prefix_tokens": prefix_tokens,
        }

    def _decode_remaining_thinker_sync(
        self,
        seed_tokens: list[int],
        turn_cache: list[Any],
        max_toks: int = 160,
    ) -> list[int]:
        gen_tokens = list(seed_tokens)
        if not gen_tokens or gen_tokens[-1] == IM_END_ID:
            return gen_tokens
        remaining = max(1, max_toks - len(gen_tokens) + 1)
        for nxt in self._make_thinker_iter(gen_tokens[-1], turn_cache, max_toks=remaining):
            gen_tokens.append(nxt)
            if nxt == IM_END_ID:
                break
        return gen_tokens

    def _synthesize_fallback_sync(self, spoken: str) -> np.ndarray:
        if self.model is not None and self.model.talker is not None and self.model.code2wav is not None:
            wav = self._render_phrase_native(spoken)
            if len(wav) > 0 and self.barge_in._playback is not None and not self.barge_in.is_aborted:
                self.barge_in._playback.enqueue(wav)
            return wav
        return np.zeros(0, dtype=np.float32)

    @staticmethod
    def _clean_malformed_tool_fallback(think_text: str) -> str:
        cleaned = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", think_text, flags=re.DOTALL)
        cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", cleaned, flags=re.DOTALL)
        cleaned = strip_tool_calls(cleaned).strip()
        return cleaned or "Sorry, I couldn't parse that tool request."

    def _run_overlapped_or_replay_talker_sync(
        self,
        *,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        tail_hidden: mx.array,
        matched: int,
        first_token_id: int,
        token_iter: Iterator[int],
        stop_event: threading.Event | None = None,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[list[int], np.ndarray, float, float, int, float]:
        tail_ids = input_ids[:, matched:]
        tail_embeds = inputs_embeds[:, matched:, :]
        user_talker_embed = self._prepare_talker_user_segment(tail_ids, tail_embeds, tail_hidden)
        return self._stream_talker_and_code2wav(
            user_talker_embed=user_talker_embed,
            first_token_id=first_token_id,
            thinker_token_iter=token_iter,
            stop_event=stop_event,
            on_first_audio=on_first_audio,
        )

    async def process_audio_turn(
        self,
        audio_arr: np.ndarray,
        *,
        system_prompt: str,
        node_context: str | None = None,
        hint_text: str | None = None,
        confirmed: bool = False,
        history: list[dict[str, Any]] | None = None,
        precomputed_audio_features: mx.array | None = None,
        audio_encode_ms_override: float | None = None,
        tool_response_override: list[str | dict[str, Any]] | None = None,
    ) -> Any:
        """Execute a full Thinker -> (<tool_call> gate) -> Talker -> Code2Wav turn with telemetry."""
        from bridge.omni_engine import TurnResult

        self.barge_in.reset()
        timings = TurnTimings()
        t_turn0 = time.perf_counter()

        await self._run_mlx(self._ensure_warm_sync, system_prompt)

        sys_txt = build_concise_system_prompt(system_prompt) if self.flags.concise_prompt else system_prompt
        messages: list[dict[str, Any]] = list(history or [{"role": "system", "content": sys_txt}])
        user_content: list[dict[str, Any]] = [{"type": "audio", "audio": "in_memory"}]
        text_parts = [p for p in (node_context, hint_text) if p]
        user_content.append({"type": "text", "text": "\n\n".join(text_parts)})
        messages.append({"role": "user", "content": user_content})

        all_calls: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        cached_audio_features = precomputed_audio_features

        ack_lock = threading.Lock()
        ack_cancelled = threading.Event()
        ack_timer: threading.Timer | None = None

        def _cancel_ack_timer() -> None:
            ack_cancelled.set()
            with ack_lock:
                if ack_timer is not None:
                    ack_timer.cancel()

        def _fire_ack() -> None:
            with ack_lock:
                if ack_cancelled.is_set() or self.barge_in.is_aborted or timings.ack_triggered:
                    return
                now_elapsed_ms = (time.perf_counter() - t_turn0) * 1000.0
                ack_wav = self.ack_bank.maybe_select_ack(
                    is_tool_turn=True,
                    elapsed_since_eos_ms=max(now_elapsed_ms, self.flags.idle_ack_delay_ms + 0.01),
                    enabled=True,
                )
                if ack_wav is not None:
                    timings.ack_triggered = True
                    timings.ack_latency_ms = round(now_elapsed_ms, 2)
                    if self.barge_in._playback is not None:
                        self.barge_in._playback.enqueue(ack_wav)
                        timings.ack_played = True

        def _start_ack_timer() -> None:
            nonlocal ack_timer
            if not self.flags.idle_ack_enabled or not self.ack_bank.clips:
                return
            with ack_lock:
                if ack_cancelled.is_set() or self.barge_in.is_aborted or ack_timer is not None or timings.ack_triggered:
                    return
                elapsed_ms = (time.perf_counter() - t_turn0) * 1000.0
                delay_s = max(0.0, (self.flags.idle_ack_delay_ms - elapsed_ms) / 1000.0)
                ack_timer = threading.Timer(delay_s, _fire_ack)
                ack_timer.daemon = True
                ack_timer.start()

        self._active_ack_cancel = _cancel_ack_timer

        def _finalize_audio_timings(
            wav_np: np.ndarray, t_first_ms: float, c2w_first_ms: float, n_frames: int, first_audio_ts: float
        ) -> None:
            extra_enc_ms = audio_encode_ms_override or 0.0
            timings.talker_first_chunk_ms = t_first_ms
            timings.code2wav_first_chunk_ms = c2w_first_ms
            timings.first_audio_ms = (first_audio_ts - t_turn0) * 1000.0 + extra_enc_ms
            timings.total_audio_ms = (time.perf_counter() - t_turn0) * 1000.0 + extra_enc_ms
            timings.audio_duration_s = len(wav_np) / float(self.cfg.sample_rate_out)
            timings.rtf = (timings.total_audio_ms / 1000.0) / max(timings.audio_duration_s, 1e-4)
            timings.talker_frames = n_frames

        try:
            for step_idx in range(4):
                if self.barge_in.is_aborted:
                    break

                pf = await self._run_mlx(
                    self._prefill_and_gate_sync,
                    messages,
                    audio_arr,
                    cached_audio_features,
                )
                prep_meta = pf["prep_meta"]
                if cached_audio_features is None and prep_meta.get("audio_features") is not None:
                    cached_audio_features = prep_meta["audio_features"]
                if step_idx == 0:
                    timings.audio_encode_ms = (
                        audio_encode_ms_override
                        if audio_encode_ms_override is not None
                        else float(prep_meta.get("audio_encode_ms", 0.0))
                    )
                    timings.thinker_ttft_ms = pf["ttft_ms"]
                    timings.prompt_prefix_cached_tokens = pf["matched"]
                    timings.prompt_tail_tokens = int(pf["input_ids"].shape[1]) - pf["matched"]

                gate: ToolCallStreamGate = pf["gate"]
                gate_state: str = pf["gate_state"]
                prefix_tokens: list[int] = pf["prefix_tokens"]
                turn_cache: list[Any] = pf["turn_cache"]

                if gate_state == "tool" or not self.flags.overlap_talker or self.model.talker is None:
                    if gate_state == "tool":
                        _start_ack_timer()
                    gen_tokens = await self._run_mlx(self._decode_remaining_thinker_sync, prefix_tokens, turn_cache)
                    if self.barge_in.is_aborted:
                        break
                    think_text = self.processor.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                    calls = extract_tool_calls(think_text)

                    if calls:
                        _start_ack_timer()
                        all_calls.extend(calls)
                        t_tool0 = time.perf_counter()
                        if tool_response_override is not None:
                            results = [
                                {"name": c["name"], "response": tool_response_override[min(i, len(tool_response_override) - 1)]}
                                for i, c in enumerate(calls)
                            ]
                        elif self.executor is not None:
                            results = await self.executor.execute_all(calls, confirmed=confirmed)
                        else:
                            results = [{"name": c["name"], "response": {"ok": True}} for c in calls]
                        timings.tool_exec_ms += (time.perf_counter() - t_tool0) * 1000.0
                        all_results.extend(results)

                        messages.append({"role": "assistant", "content": think_text})
                        for r in results:
                            resp_val = r["response"] if isinstance(r["response"], str) else json.dumps(r["response"])
                            messages.append({"role": "tool", "content": f"<tool_response>\n{resp_val}\n</tool_response>"})
                        continue

                    if gate.tool_mode:
                        # Malformed tool call JSON: never feed raw <tool_call> tokens to Talker
                        _cancel_ack_timer()
                        spoken = self._clean_malformed_tool_fallback(think_text)
                        wav_np = await self._run_mlx(self._synthesize_fallback_sync, spoken)
                        self.last_timings = timings
                        return TurnResult(hint_text or "", all_calls, all_results, spoken, wav_np, self.cfg.sample_rate_out)

                    # No tool calls -> synthesize spoken reply (non-overlapped Step 1 path or talker=None)
                    _cancel_ack_timer()
                    spoken = strip_tool_calls(think_text) or "Done."
                    if self.model.talker is None or self.model.code2wav is None:
                        self.last_timings = timings
                        return TurnResult(
                            hint_text or "",
                            all_calls,
                            all_results,
                            spoken,
                            np.zeros(0, dtype=np.float32),
                            self.cfg.sample_rate_out,
                        )
                    _, wav_np, t_first_ms, c2w_first_ms, n_frames, first_audio_ts = await self._run_mlx(
                        self._run_overlapped_or_replay_talker_sync,
                        input_ids=pf["input_ids"],
                        inputs_embeds=pf["inputs_embeds"],
                        tail_hidden=pf["tail_hidden"],
                        matched=pf["matched"],
                        first_token_id=gen_tokens[0],
                        token_iter=iter(gen_tokens[1:]),
                        on_first_audio=_cancel_ack_timer,
                    )
                    _finalize_audio_timings(wav_np, t_first_ms, c2w_first_ms, n_frames, first_audio_ts)
                    self.last_timings = timings
                    return TurnResult(hint_text or "", all_calls, all_results, spoken, wav_np, self.cfg.sample_rate_out)

                # Overlapped Step 2+ path: Thinker resolved to 'stream' -> Talker starts immediately
                tool_detected = threading.Event()
                captured_tokens = list(prefix_tokens)

                def _guarded_iter() -> Iterator[int]:
                    for tok_p in prefix_tokens[1:]:
                        if tok_p == IM_END_ID:
                            return
                        yield tok_p
                    for nxt in self._make_thinker_iter(prefix_tokens[-1], turn_cache):
                        captured_tokens.append(nxt)
                        nxt_txt = self.processor.tokenizer.decode([nxt])
                        st = gate.feed(nxt, nxt_txt)
                        if st == "tool":
                            tool_detected.set()
                            _start_ack_timer()
                            return
                        yield nxt

                gen_ids, wav_np, t_first_ms, c2w_first_ms, n_frames, first_audio_ts = await self._run_mlx(
                    self._run_overlapped_or_replay_talker_sync,
                    input_ids=pf["input_ids"],
                    inputs_embeds=pf["inputs_embeds"],
                    tail_hidden=pf["tail_hidden"],
                    matched=pf["matched"],
                    first_token_id=prefix_tokens[0],
                    token_iter=_guarded_iter(),
                    stop_event=tool_detected,
                    on_first_audio=_cancel_ack_timer,
                )

                if tool_detected.is_set() and not self.barge_in.is_aborted:
                    full_tokens = await self._run_mlx(self._decode_remaining_thinker_sync, captured_tokens, turn_cache)
                    if self.barge_in.is_aborted:
                        break
                    think_text = self.processor.tokenizer.decode(full_tokens, skip_special_tokens=True)
                    calls = extract_tool_calls(think_text)
                    if calls:
                        all_calls.extend(calls)
                        t_tool0 = time.perf_counter()
                        if tool_response_override is not None:
                            results = [
                                {"name": c["name"], "response": tool_response_override[min(i, len(tool_response_override) - 1)]}
                                for i, c in enumerate(calls)
                            ]
                        elif self.executor is not None:
                            results = await self.executor.execute_all(calls, confirmed=confirmed)
                        else:
                            results = [{"name": c["name"], "response": {"ok": True}} for c in calls]
                        timings.tool_exec_ms += (time.perf_counter() - t_tool0) * 1000.0
                        all_results.extend(results)
                        messages.append({"role": "assistant", "content": think_text})
                        for r in results:
                            resp_val = r["response"] if isinstance(r["response"], str) else json.dumps(r["response"])
                            messages.append({"role": "tool", "content": f"<tool_response>\n{resp_val}\n</tool_response>"})
                        continue

                    _cancel_ack_timer()
                    spoken = self._clean_malformed_tool_fallback(think_text)
                    wav_np = await self._run_mlx(self._synthesize_fallback_sync, spoken)
                    self.last_timings = timings
                    return TurnResult(hint_text or "", all_calls, all_results, spoken, wav_np, self.cfg.sample_rate_out)

                if self.barge_in.is_aborted:
                    _cancel_ack_timer()
                    self.last_timings = timings
                    return TurnResult(hint_text or "", all_calls, all_results, "Aborted.", wav_np, self.cfg.sample_rate_out)

                _cancel_ack_timer()
                spoken = strip_tool_calls(self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)) or "Done."
                _finalize_audio_timings(wav_np, t_first_ms, c2w_first_ms, n_frames, first_audio_ts)
                self.last_timings = timings
                return TurnResult(hint_text or "", all_calls, all_results, spoken, wav_np, self.cfg.sample_rate_out)

            _cancel_ack_timer()
            self.last_timings = timings
            final_text = "Aborted." if self.barge_in.is_aborted else "Done."
            return TurnResult(hint_text or "", all_calls, all_results, final_text, np.zeros(0, dtype=np.float32), self.cfg.sample_rate_out)
        finally:
            _cancel_ack_timer()
            self._active_ack_cancel = None
