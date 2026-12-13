"""Deterministic unit tests for MLX Qwen3-Omni Steps 1-7 without 25 GB weights."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from bridge.audio_io import AudioPlaybackBuffer, synthesize_mock_tone
from bridge.config import FaeConfig
from bridge.mlx_omni_engine import (
    TOOL_CALL_OPEN_ID,
    BargeInController,
    IdleAckBank,
    MlxOmniEngine,
    MlxOptimizationFlags,
    PromptKVCacheManager,
    StatefulCausalCode2Wav,
    StreamingAuTEncoder,
    ToolCallStreamGate,
    build_concise_tools,
    evaluate_talker_voice_quality_ab,
    fused_rvq_embed_gather_reduce,
    fused_snake_beta,
    normalize_qwen3_omni_config,
)
from bridge.omni_engine import OmniEngine
from bridge.tool_executor import X0xToolExecutor


class _TinyAttention(nn.Module):
    def __init__(self, hidden: int = 16, n_heads: int = 2, head_dim: int = 8) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()


class _TinyCode2WavLayer(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.self_attn = _TinyAttention(hidden=hidden, n_heads=2, head_dim=8)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * 2, bias=False), nn.SiLU(), nn.Linear(hidden * 2, hidden, bias=False))
        self.input_layernorm = nn.RMSNorm(hidden)
        self.post_attention_layernorm = nn.RMSNorm(hidden)
        self.self_attn_layer_scale = lambda x: x * 0.5
        self.mlp_layer_scale = lambda x: x * 0.5


class _TinyRoPE:
    def __call__(self, x: mx.array, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        B, L = position_ids.shape
        head_dim = 8
        freqs = position_ids.astype(mx.float32)[..., None] * 0.01
        emb = mx.broadcast_to(freqs, (B, L, head_dim))
        return mx.cos(emb).astype(x.dtype), mx.sin(emb).astype(x.dtype)


class _TinyPreTransformer(nn.Module):
    def __init__(self, hidden: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = [_TinyCode2WavLayer(hidden=hidden) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(hidden)
        self.rotary_emb = _TinyRoPE()


class _TinyUpsampleConv(nn.Module):
    def __init__(self, channels: int = 16, factor: int = 4) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, kernel_size=factor, stride=factor)

    def __call__(self, x: mx.array) -> mx.array:
        # (B, C, L) -> (B, L, C) -> ConvTranspose1d -> (B, C, L * factor)
        y = self.conv(x.transpose(0, 2, 1))
        return y.transpose(0, 2, 1)


class _TinyOutProj(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(channels, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        # (B, C, L) -> (B, 1, L)
        return self.proj(x.transpose(0, 2, 1)).transpose(0, 2, 1)


class _TinyCode2Wav(nn.Module):
    def __init__(self, num_quantizers: int = 4, codebook_size: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_quantizers=num_quantizers,
            codebook_size=codebook_size,
            upsampling_ratios=[2],
            upsample_rates=[2],
            sliding_window=8,
        )
        self.code_embedding = nn.Embedding(num_quantizers * codebook_size, hidden)
        self.pre_transformer = _TinyPreTransformer(hidden=hidden, n_layers=2)
        self.upsample = [[_TinyUpsampleConv(hidden, 4)]]
        self.decoder = [_TinyOutProj(hidden)]
        self.code_offset = np.arange(num_quantizers).reshape(1, -1, 1) * codebook_size


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = [SimpleNamespace(idx=i) for i in range(n_layers)]
        self.model = SimpleNamespace(embed_tokens=nn.Embedding(vocab_size, hidden))
        self.prefill_lengths: list[int] = []

    def __call__(
        self,
        input_ids: mx.array,
        *,
        inputs_embeds: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
    ) -> SimpleNamespace:
        seq_len = int(input_ids.shape[1])
        self.prefill_lengths.append(seq_len)
        B = int(input_ids.shape[0])
        base = inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
        for c in cache or []:
            k = mx.broadcast_to(base[:, None, :, :8], (B, 2, seq_len, 8))
            v = mx.broadcast_to(base[:, None, :, 8:16], (B, 2, seq_len, 8))
            c.update_and_fetch(k, v)
        return SimpleNamespace(logits=mx.zeros((B, seq_len, 128)))


def test_step1_prompt_kv_prewarm_and_clone():
    lm = _TinyLM()
    mgr = PromptKVCacheManager()
    prefix = mx.array([list(range(1, 65))], dtype=mx.int32)
    warmed_len = mgr.warm(lm, prefix)
    assert warmed_len == 64
    assert mgr.is_warm

    # Full prompt shares the 64-token system+tools prefix + 10 new user tokens
    full_ids = list(range(1, 65)) + [90, 91, 92, 93, 94, 95, 96, 97, 98, 99]
    matched, cloned = mgr.match_and_clone(full_ids)
    assert matched == 64
    assert cloned is not None and len(cloned) == 2
    assert cloned[0].offset == 64

    # Appending tail to cloned cache must NOT mutate the warmed prefix cache
    tail_ids = mx.array([full_ids[64:]], dtype=mx.int32)
    lm(tail_ids, cache=cloned)
    assert cloned[0].offset == 74
    assert mgr.offset == 64
    assert mgr.layer_states[0][0].shape[2] == 64


def test_step1_concise_tools_preserves_all_tools_and_enums():
    tools_path = Path(__file__).resolve().parent.parent / "schemas" / "x0x_tools.json"
    full_tools = json.loads(tools_path.read_text(encoding="utf-8"))
    compact = build_concise_tools(full_tools)
    assert len(compact) == len(full_tools) == 26
    for orig, comp in zip(full_tools, compact):
        assert orig["function"]["name"] == comp["function"]["name"]
        orig_props = orig["function"]["parameters"]["properties"]
        comp_props = comp["function"]["parameters"]["properties"]
        assert set(orig_props.keys()) == set(comp_props.keys())
        if "action" in orig_props and "enum" in orig_props["action"]:
            assert orig_props["action"]["enum"] == comp_props["action"]["enum"]
    assert len(json.dumps(compact)) < len(json.dumps(full_tools))


def test_step2_tool_call_interception_before_talker_audio():
    gate_tool = ToolCallStreamGate()
    assert gate_tool.feed(TOOL_CALL_OPEN_ID, "<tool_call>") == "tool"
    assert gate_tool.tool_mode is True
    assert gate_tool.confirmed_speech is False

    # Text-split tag fallback (e.g. '<' then 'tool_call>') holds before allowing audio
    gate_split = ToolCallStreamGate()
    assert gate_split.feed(27, "<") == "hold"
    assert gate_split.feed(999, "tool_call>") == "tool"
    assert gate_split.confirmed_speech is False

    # Direct conversational reply allows immediate streaming at token 1
    gate_direct = ToolCallStreamGate()
    assert gate_direct.feed(42, "Your") == "stream"
    assert gate_direct.confirmed_speech is True


def test_step3_stateful_causal_code2wav_chunk_equivalence_and_continuity():
    mx.random.seed(7)
    tiny = _TinyCode2Wav(num_quantizers=4, codebook_size=32, hidden=16)
    mx.eval(tiny.parameters())

    codes = mx.random.randint(0, 32, shape=(1, 4, 24), dtype=mx.int32)
    # Full single-pass decode through StatefulCausalCode2Wav
    full_decoder = StatefulCausalCode2Wav(
        tiny, sliding_window=72, conv_context_frames=0, crossfade_samples=0, use_fused_metal=False
    )
    wav_full = full_decoder.decode_chunk(codes, is_final=True)

    # Chunked streaming decode (6 + 6 + 6 + 6 frames) with crossfade & conv context
    stream_decoder = StatefulCausalCode2Wav(
        tiny, sliding_window=72, conv_context_frames=2, crossfade_samples=4, use_fused_metal=False
    )
    chunks = [
        stream_decoder.decode_chunk(codes[:, :, 0:6], is_final=False),
        stream_decoder.decode_chunk(codes[:, :, 6:12], is_final=False),
        stream_decoder.decode_chunk(codes[:, :, 12:18], is_final=False),
        stream_decoder.decode_chunk(codes[:, :, 18:24], is_final=True),
    ]
    wav_stream = np.concatenate(chunks)

    assert len(wav_full) == 24 * 4 == 96
    assert len(wav_stream) == 96
    # Verify high correlation and absence of large discontinuities at chunk boundaries
    cos_sim = float(np.dot(wav_full, wav_stream) / ((np.linalg.norm(wav_full) * np.linalg.norm(wav_stream)) + 1e-12))
    assert cos_sim > 0.90
    boundary_jumps = [abs(float(wav_stream[b] - wav_stream[b - 1])) for b in (24, 48, 72)]
    assert max(boundary_jumps) < 1.0


def test_step3_barge_in_aborts_under_200ms():
    playback = AudioPlaybackBuffer(sample_rate=24000)
    playback.enqueue(synthesize_mock_tone(1.5, sample_rate=24000))
    ctrl = BargeInController(playback=playback)

    frames_generated = 0
    started = threading.Event()

    def _worker() -> None:
        nonlocal frames_generated
        started.set()
        for _ in range(200):
            if ctrl.is_aborted:
                break
            frames_generated += 1
            time.sleep(0.01)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    started.wait(timeout=1.0)
    time.sleep(0.025)

    t0 = time.perf_counter()
    dropped = ctrl.trigger()
    t.join(timeout=0.5)
    abort_ms = (time.perf_counter() - t0) * 1000.0

    assert dropped > 0
    assert playback.is_speaking is False
    assert ctrl.is_aborted is True
    assert frames_generated < 30
    assert abort_ms < 200.0
    assert (ctrl.elapsed_ms() or 0.0) < 200.0


def test_step4_and_step5_quant_ab_and_fused_ops():
    t = np.linspace(0, 0.25, 6000, dtype=np.float32)
    ref = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    good = ref + 0.005 * np.sin(2.0 * np.pi * 880.0 * t)
    bad = np.zeros_like(ref)

    res_good = evaluate_talker_voice_quality_ab(ref, good)
    assert res_good["passes_gate"] is True
    assert res_good["mel_cosine_sim"] >= 0.95

    res_bad = evaluate_talker_voice_quality_ab(ref, bad)
    assert res_bad["passes_gate"] is False

    x = mx.array([[[0.5, -0.5, 1.0]]], dtype=mx.float32)
    alpha = mx.zeros((1,), dtype=mx.float32)
    beta = mx.zeros((1,), dtype=mx.float32)
    y = fused_snake_beta(x, alpha, beta)
    expected = x + mx.square(mx.sin(x))
    assert float(mx.max(mx.abs(y - expected))) < 1e-5

    table = mx.arange(16 * 4, dtype=mx.float32).reshape(16, 4)
    codes = mx.array([[[0, 1], [2, 3]]], dtype=mx.int32)
    rvq = fused_rvq_embed_gather_reduce(table, codes, average=True)
    assert rvq.shape == (1, 2, 4)
    assert float(mx.max(mx.abs(rvq[0, 0] - 0.5 * (table[0] + table[2])))) < 1e-5


def test_step6_streaming_aut_incremental_and_tail_only():
    class _FakeExtractor:
        def __call__(self, audios, sampling_rate=16000, return_tensors="np", padding=True):
            n_frames = max(10, int(round(len(audios[0]) / 160.0)))
            return {
                "input_features": np.ones((1, 8, n_frames), dtype=np.float32),
                "attention_mask": np.ones((1, len(audios[0])), dtype=np.int32),
            }

    calls: list[int] = []

    def _fake_audio_tower(mel_2d: mx.array, feature_lens: mx.array) -> mx.array:
        n_mel = int(feature_lens[0].item())
        calls.append(n_mel)
        n_tok = max(1, (n_mel + 7) // 8)
        return mx.ones((n_tok, 16), dtype=mx.float32)

    enc = StreamingAuTEncoder(_FakeExtractor(), _fake_audio_tower, sample_rate=16000)
    # Stream 2.4s in 400ms chunks -> 2 full 1.0s chunks encoded during speech, 0.4s tail on EOS
    for _ in range(6):
        enc.push_audio_chunk(np.zeros(6400, dtype=np.float32))
    assert len(calls) == 2
    assert calls == [100, 100]

    feats, tail_ms = enc.finalize_on_vad_eos()
    assert len(calls) == 3
    assert calls[-1] == 40
    assert feats.shape[1] == 16
    assert tail_ms >= 0.0


def test_step7_idle_ack_gated_strictly_to_slow_tool_turns():
    bank = IdleAckBank(delay_ms=400.0, sample_rate=24000)
    bank.populate_from_synth(lambda _phrase: synthesize_mock_tone(0.1, sample_rate=24000))

    # Direct conversational reply: NEVER triggers ack, even if slow (>400 ms)
    assert bank.maybe_select_ack(is_tool_turn=False, elapsed_since_eos_ms=900.0, enabled=True) is None
    # Fast tool turn (<=400 ms): NEVER triggers ack
    assert bank.maybe_select_ack(is_tool_turn=True, elapsed_since_eos_ms=250.0, enabled=True) is None
    # Disabled flag: NEVER triggers ack
    assert bank.maybe_select_ack(is_tool_turn=True, elapsed_since_eos_ms=650.0, enabled=False) is None
    # Slow tool turn (>400 ms): triggers pre-rendered native ack
    ack = bank.maybe_select_ack(is_tool_turn=True, elapsed_since_eos_ms=450.0, enabled=True)
    assert ack is not None and len(ack) == 2400


@pytest.mark.asyncio
async def test_omni_engine_mlx_backend_wiring_and_flags():
    cfg = FaeConfig(backend="mlx", mlx_step=7)
    flags = MlxOptimizationFlags.for_step(7)
    assert flags.prewarm_kv_cache is True
    assert flags.overlap_talker is True
    assert flags.stateful_code2wav is True
    assert flags.talker_quant_bits == 8
    assert flags.fused_metal_kernels is True
    assert flags.streaming_aut is True
    assert flags.idle_ack_enabled is True

    norm = normalize_qwen3_omni_config(
        {
            "thinker_config": {"text_config": {"rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}}},
            "talker_config": {
                "text_config": {"num_local_experts": 128, "rope_parameters": {"rope_theta": 1000000}},
                "code_predictor_config": {"rope_parameters": {"rope_theta": 1000000}},
            },
            "code2wav_config": {"rope_parameters": {"rope_theta": 10000}},
        }
    )
    assert norm["thinker_config"]["text_config"]["rope_theta"] == 1000000
    assert norm["talker_config"]["text_config"]["num_experts"] == 128

    eng = OmniEngine(cfg, X0xToolExecutor.__new__(X0xToolExecutor))
    mlx_eng = MlxOmniEngine(cfg, None, flags=flags)
    eng._mlx_engine = mlx_eng
    assert eng.interrupt() == 0
    assert mlx_eng.barge_in.is_aborted is True
