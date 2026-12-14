"""Deterministic unit tests for MLX Qwen3-Omni Steps 1-7 without 25 GB weights."""

from __future__ import annotations

import asyncio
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
    IM_END_ID,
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

    def __call__(self, codes: mx.array) -> mx.array:
        B, _, L = codes.shape
        return mx.zeros((B, 1, L * 4), dtype=mx.float32)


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


class _FakeTokenizer:
    def __init__(self, extra_vocab: dict[str, int] | None = None) -> None:
        self.id_to_tok: dict[int, str] = {
            0: "<pad>",
            1: "<|im_start|>",
            2: "system",
            3: "user",
            4: "assistant",
            5: "tool",
            6: "\n",
            7: "<|audio_pad|>",
            TOOL_CALL_OPEN_ID: "<tool_call>",
            IM_END_ID: "<|im_end|>",
        }
        nxt = 100
        for tok in (
            "Sure",
            " ",
            "Done",
            "Hello",
            "world",
            "<",
            "b>",
            "hi",
            "</tool_call>",
            "not_json",
            '{"name":"x0x_node_status","arguments":{"action":"status"}}',
        ):
            self.id_to_tok[nxt] = tok
            nxt += 1
        if extra_vocab:
            for k, v in extra_vocab.items():
                self.id_to_tok[v] = k
        self.tok_to_id = {v: k for k, v in self.id_to_tok.items()}
        self.vocab_size = max(self.id_to_tok) + 16

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        # Longest-match greedy tokenization over known special/word tokens, fallback to char byte IDs (20..99)
        keys = sorted(self.tok_to_id.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for k in keys:
                if k and text.startswith(k, i):
                    out.append(self.tok_to_id[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                out.append(20 + (ord(text[i]) % 70))
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1, IM_END_ID):
                continue
            parts.append(self.id_to_tok.get(int(tid), f"t{tid}"))
        return "".join(parts)


class _FakeProcessor:
    def __init__(self, tokenizer: _FakeTokenizer) -> None:
        self.tokenizer = tokenizer
        self.audio_token = "<|audio_pad|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
    ) -> str:
        chunks: list[str] = []
        for idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                txt = "".join(
                    self.audio_token if c.get("type") == "audio" else str(c.get("text", ""))
                    for c in content
                )
            else:
                txt = str(content)
            chunks.append(f"<|im_start|>{role}\n{txt}")
            if idx == 0 and role == "system" and tools:
                chunks.append(f"\n#Tools:{len(tools)}")
            chunks.append("<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        return "".join(chunks)

    def __call__(
        self,
        *,
        text: str,
        audio: list[np.ndarray],
        sampling_rate: int = 16000,
        return_tensors: str = "np",
        padding: bool = True,
    ) -> dict[str, np.ndarray]:
        ids = np.asarray([self.tokenizer.encode(text, add_special_tokens=False)], dtype=np.int32)
        return {"input_ids": ids}


class _ScriptedThinkerLM(nn.Module):
    def __init__(self, vocab_size: int, scripts: list[list[int]], hidden: int = 16, decode_delay_s: float = 0.0) -> None:
        super().__init__()
        self.layers = [SimpleNamespace(idx=0), SimpleNamespace(idx=1)]
        self.model = SimpleNamespace(embed_tokens=nn.Embedding(vocab_size, hidden))
        self.scripts = list(scripts)
        self.decode_delay_s = decode_delay_s
        self.pass_idx = -1
        self.step_idx = 0
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.prefill_lengths: list[int] = []

    def get_rope_index(self, input_ids: mx.array, *args: Any) -> tuple[mx.array, None]:
        seq = int(input_ids.shape[1])
        pos = mx.broadcast_to(mx.arange(seq, dtype=mx.int32).reshape(1, -1), (3, 1, seq))
        return pos, None

    def __call__(
        self,
        input_ids: mx.array,
        *,
        inputs_embeds: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
        output_hidden_state_idx: int | None = None,
    ) -> SimpleNamespace:
        B, L = int(input_ids.shape[0]), int(input_ids.shape[1])
        base = inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
        for c in cache or []:
            k = mx.broadcast_to(base[:, None, :, :8], (B, 2, L, 8))
            v = mx.broadcast_to(base[:, None, :, 8:16], (B, 2, L, 8))
            c.update_and_fetch(k, v)

        # Warmup call has output_hidden_state_idx=None and cache != None
        if position_ids is not None and output_hidden_state_idx is not None:
            # Prefill for a turn pass
            self.prefill_lengths.append(L)
            self.pass_idx += 1
            self.step_idx = 0
            tok = self.scripts[min(self.pass_idx, len(self.scripts) - 1)][0]
        elif position_ids is not None:
            # Warmup prefill
            tok = 0
        else:
            if self.decode_delay_s > 0:
                time.sleep(self.decode_delay_s)
            self.step_idx += 1
            seq = self.scripts[min(self.pass_idx, len(self.scripts) - 1)]
            tok = seq[self.step_idx] if self.step_idx < len(seq) else IM_END_ID

        logits_np = np.full((B, L, self.vocab_size), -10.0, dtype=np.float32)
        logits_np[:, -1, tok] = 10.0
        hidden = mx.zeros((B, L, self.hidden), dtype=mx.float32)
        return SimpleNamespace(logits=mx.array(logits_np), hidden_states=hidden)


class _FakeCodePredictor(nn.Module):
    def __init__(self, hidden: int = 16, vocab: int = 32, n_groups: int = 4) -> None:
        super().__init__()
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(idx=0)],
            codec_embedding=[nn.Embedding(vocab, hidden) for _ in range(n_groups - 1)],
        )
        self.vocab = vocab

    def __call__(
        self,
        *,
        inputs_embeds: mx.array | None = None,
        input_ids: mx.array | None = None,
        past_key_values: list[Any] | None = None,
        use_cache: bool = True,
        generation_steps: int = 0,
    ) -> tuple[mx.array, None, mx.array]:
        emb = inputs_embeds[:, -1:, :] if inputs_embeds is not None else self.model.codec_embedding[0](input_ids)
        logits = mx.zeros((1, 1, self.vocab), dtype=mx.float32)
        return logits, None, emb


class _FakeTalker(nn.Module):
    def __init__(self, hidden: int = 16, frames_per_turn: int = 12, step_delay_s: float = 0.0) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=1),
            codec_eos_token_id=31,
            num_code_groups=4,
        )
        self.model = SimpleNamespace(codec_embedding=nn.Embedding(32, hidden))
        self.code_predictor = _FakeCodePredictor(hidden=hidden, vocab=32, n_groups=4)
        self.frames_per_turn = frames_per_turn
        self.step_delay_s = step_delay_s
        self.calls_in_utterance = 0
        self.saw_tokens: list[mx.array] = []

    def text_projection(self, x: mx.array) -> mx.array:
        return x

    def __call__(
        self,
        *,
        inputs_embeds: mx.array,
        past_key_values: list[Any] | None = None,
        use_cache: bool = True,
    ) -> tuple[mx.array, mx.array]:
        if inputs_embeds.shape[1] > 1:
            self.calls_in_utterance = 0
        else:
            if self.step_delay_s > 0:
                time.sleep(self.step_delay_s)
            self.calls_in_utterance += 1
        logits_np = np.full((1, 1, 32), -10.0, dtype=np.float32)
        next_tok = 31 if self.calls_in_utterance >= self.frames_per_turn else 1
        logits_np[0, 0, next_tok] = 10.0
        hidden = mx.zeros((1, inputs_embeds.shape[1], 16), dtype=mx.float32)
        return mx.array(logits_np), hidden

    def generate(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(hidden_states=[(None, mx.zeros((1, 4), dtype=mx.int32)) for _ in range(6)])


class _FakeOmniModel:
    def __init__(self, tokenizer: _FakeTokenizer, scripts: list[list[int]], *, talker_frames: int = 12, talker_delay_s: float = 0.0, thinker_delay_s: float = 0.0) -> None:
        tok = tokenizer
        self.config = SimpleNamespace(
            im_start_token_id=tok.tok_to_id["<|im_start|>"],
            im_end_token_id=IM_END_ID,
            assistant_token_id=tok.tok_to_id["assistant"],
            user_token_id=tok.tok_to_id["user"],
            tts_bos_token_id=10,
            tts_eos_token_id=11,
            tts_pad_token_id=12,
            thinker_config=SimpleNamespace(audio_token_id=tok.tok_to_id["<|audio_pad|>"], image_token_id=98, video_token_id=99),
            talker_config=SimpleNamespace(accept_hidden_layer=0, speaker_id={"chelsie": 2301}),
        )
        lm = _ScriptedThinkerLM(tok.vocab_size, scripts, decode_delay_s=thinker_delay_s)
        self.thinker = SimpleNamespace(
            language_model=lm,
            get_input_embeddings=lambda **kw: SimpleNamespace(
                inputs_embeds=lm.model.embed_tokens(mx.array(kw["input_ids"])),
                position_ids=lm.get_rope_index(mx.array(kw["input_ids"]))[0],
            ),
        )
        self.talker = _FakeTalker(frames_per_turn=talker_frames, step_delay_s=talker_delay_s)
        self.code2wav = _TinyCode2Wav(num_quantizers=4, codebook_size=32, hidden=16)
        self._parameters: dict[str, Any] = {}

    def parameters(self) -> dict[str, Any]:
        return self._parameters

    def _get_talker_user_parts(self, st: int, ed: int, mm_mask: Any, tail_hidden: mx.array, tail_embeds: mx.array) -> mx.array:
        return tail_embeds[:, st:ed, :]

    def _get_talker_assistant_parts(self, st: int, ed: int, speaker_id: int, embeds: mx.array, *args: Any) -> tuple[mx.array, mx.array, mx.array]:
        return embeds, mx.zeros((1, embeds.shape[1]), dtype=mx.int32), embeds[:, -1:, :]


def _make_fake_mlx_engine(
    scripts_text: list[list[str]],
    *,
    step: int = 7,
    playback: AudioPlaybackBuffer | None = None,
    executor: Any = None,
    talker_frames: int = 12,
    talker_delay_s: float = 0.0,
    thinker_delay_s: float = 0.0,
    idle_ack_delay_ms: float = 400.0,
) -> tuple[MlxOmniEngine, _FakeTokenizer]:
    tok = _FakeTokenizer()
    proc = _FakeProcessor(tok)
    scripts = [[tok.tok_to_id[t] for t in seq] for seq in scripts_text]
    model = _FakeOmniModel(
        tok,
        scripts,
        talker_frames=talker_frames,
        talker_delay_s=talker_delay_s,
        thinker_delay_s=thinker_delay_s,
    )
    mx.eval(
        model.thinker.language_model.parameters(),
        model.thinker.language_model.model.embed_tokens.parameters(),
        model.talker.parameters(),
        model.talker.model.codec_embedding.parameters(),
        *[ce.parameters() for ce in model.talker.code_predictor.model.codec_embedding],
        model.code2wav.parameters(),
    )
    flags = MlxOptimizationFlags.for_step(step)
    flags.talker_quant_bits = 0
    flags.fused_metal_kernels = False
    flags.streaming_aut = False
    flags.idle_ack_delay_ms = idle_ack_delay_ms

    cfg = FaeConfig(backend="mlx", mlx_step=step, mlx_talker_bits=0, mlx_idle_ack_delay_ms=idle_ack_delay_ms)
    eng = MlxOmniEngine(cfg, executor, flags=flags, playback=playback)
    eng.model = model
    eng.processor = proc
    eng._stateful_code2wav = StatefulCausalCode2Wav(
        model.code2wav, sliding_window=72, conv_context_frames=2, crossfade_samples=4, use_fused_metal=False
    )
    eng._loaded = True
    return eng, tok


@pytest.mark.asyncio
async def test_process_audio_turn_midstream_tool_call_executes_without_barge_in():
    playback = AudioPlaybackBuffer(sample_rate=24000)
    calls_seen: list[list[dict[str, Any]]] = []

    class _FakeExec:
        async def execute_all(self, calls: list[dict[str, Any]], confirmed: bool = False) -> list[dict[str, Any]]:
            calls_seen.append(calls)
            return [{"name": calls[0]["name"], "response": {"ok": True, "healthy": True}}]

    # Pass 0 starts with speech ("Sure", " ") then emits <tool_call>...; Pass 1 replies "Done"
    eng, _ = _make_fake_mlx_engine(
        [
            ["Sure", " ", "<tool_call>", '{"name":"x0x_node_status","arguments":{"action":"status"}}', "</tool_call>", "<|im_end|>"],
            ["Done", "<|im_end|>"],
        ],
        playback=playback,
        executor=_FakeExec(),
        talker_frames=12,
    )
    res = await eng.process_audio_turn(np.zeros(1600, dtype=np.float32), system_prompt="Be Fae.", hint_text="check status")
    assert eng.barge_in.is_aborted is False
    assert len(calls_seen) == 1
    assert calls_seen[0][0]["name"] == "x0x_node_status"
    assert len(res.tool_calls) == 1
    assert res.spoken_text == "Done"
    assert len(res.audio_out) > 0
    eng.close()


@pytest.mark.asyncio
async def test_daemon_barge_in_aborts_active_mlx_turn_over_ipc(tmp_path: Path):
    from bridge.daemon import FaeDaemon

    cfg = FaeConfig(
        backend="mlx",
        mlx_step=7,
        mlx_talker_bits=0,
        socket_path=str(tmp_path / "fae.sock"),
        pid_path=str(tmp_path / "fae.pid"),
    )
    daemon = FaeDaemon(cfg)

    async def _fake_req(method: str, path: str) -> list[Any]:
        return []

    daemon.executor.client.request = _fake_req  # type: ignore[method-assign]
    eng, _ = _make_fake_mlx_engine(
        [["Hello", " ", "world", "<|im_end|>"]],
        playback=daemon.playback,
        executor=daemon.executor,
        talker_frames=80,
        talker_delay_s=0.015,
    )
    daemon.engine._mlx_engine = eng
    await eng._run_mlx(eng.warmup, "Be Fae.")

    wav_file = tmp_path / "utt.wav"
    from bridge.audio_io import pcm16_to_wav_bytes

    wav_file.write_bytes(pcm16_to_wav_bytes(synthesize_mock_tone(0.1, sample_rate=16000), 16000))

    turn_task = asyncio.create_task(daemon._on_ipc({"cmd": "inject_wav", "path": str(wav_file), "hint_text": "say hello"}))
    # Wait until Talker is actively streaming chunks, then send barge_in on the same event loop
    for _ in range(100):
        if eng.model.talker.calls_in_utterance >= 2:
            break
        await asyncio.sleep(0.01)
    assert eng.model.talker.calls_in_utterance >= 2
    t0 = time.perf_counter()
    barge_res = await daemon._on_ipc({"cmd": "barge_in"})
    turn_res = await asyncio.wait_for(turn_task, timeout=2.0)
    abort_ms = (time.perf_counter() - t0) * 1000.0

    assert barge_res["ok"] is True
    assert abort_ms < 200.0
    assert eng.barge_in.is_aborted is True
    assert daemon.playback.is_speaking is False
    assert turn_res["spoken_text"] == "Aborted."
    eng.close()


@pytest.mark.asyncio
async def test_step7_idle_ack_plays_during_slow_tool_turn_only():
    playback = AudioPlaybackBuffer(sample_rate=24000)

    class _SlowExec:
        async def execute_all(self, calls: list[dict[str, Any]], confirmed: bool = False) -> list[dict[str, Any]]:
            await asyncio.sleep(0.08)
            return [{"name": calls[0]["name"], "response": {"ok": True}}]

    eng, _ = _make_fake_mlx_engine(
        [
            ["<tool_call>", '{"name":"x0x_node_status","arguments":{"action":"status"}}', "</tool_call>", "<|im_end|>"],
            ["Done", "<|im_end|>"],
        ],
        playback=playback,
        executor=_SlowExec(),
        idle_ack_delay_ms=25.0,
    )
    eng.ack_bank.populate_from_synth(lambda _p: synthesize_mock_tone(0.05, sample_rate=24000))

    await eng.process_audio_turn(np.zeros(1600, dtype=np.float32), system_prompt="Be Fae.")
    assert eng.last_timings.ack_triggered is True
    assert eng.last_timings.ack_played is True
    assert playback.is_speaking is True

    # Direct reply >25 ms must NEVER trigger or play Step 7 ack
    playback2 = AudioPlaybackBuffer(sample_rate=24000)
    eng2, _ = _make_fake_mlx_engine(
        [["Hello", " ", "world", "<|im_end|>"]],
        playback=playback2,
        thinker_delay_s=0.05,
        idle_ack_delay_ms=25.0,
    )
    eng2.ack_bank.populate_from_synth(lambda _p: synthesize_mock_tone(0.05, sample_rate=24000))
    await eng2.process_audio_turn(np.zeros(1600, dtype=np.float32), system_prompt="Be Fae.")
    assert eng2.last_timings.ack_triggered is False
    assert eng2.last_timings.ack_played is False
    eng.close()
    eng2.close()


@pytest.mark.asyncio
async def test_omni_engine_mlx_prefix_cache_hits_despite_changing_node_context():
    cfg = FaeConfig(backend="mlx", mlx_step=7, mlx_talker_bits=0)
    exec_obj = X0xToolExecutor.__new__(X0xToolExecutor)

    class _DummyClient:
        async def request(self, method: str, path: str) -> list[Any]:
            return []

    exec_obj.client = _DummyClient()
    omni = OmniEngine(cfg, exec_obj)
    eng, _ = _make_fake_mlx_engine(
        [["Done", "<|im_end|>"], ["Done", "<|im_end|>"]],
        executor=exec_obj,
    )
    omni._mlx_engine = eng

    await omni.process_audio_turn(np.zeros(1600, dtype=np.float32), hint_text="turn 1")
    cached1 = eng.last_timings.prompt_prefix_cached_tokens
    await asyncio.sleep(1.05)  # Force Reference UTC time in node_context to change
    await omni.process_audio_turn(np.zeros(1600, dtype=np.float32), hint_text="turn 2")
    cached2 = eng.last_timings.prompt_prefix_cached_tokens

    assert cached1 >= 32
    assert cached2 == cached1
    eng.close()


@pytest.mark.asyncio
async def test_gate_hold_and_malformed_tool_fallback_never_voices_raw_json():
    # 1) 'hold' on leading '<' followed by 'b>', 'hi' resolves cleanly to spoken audio
    eng_hold, _ = _make_fake_mlx_engine([["<", "b>", "hi", "<|im_end|>"]])
    res_hold = await eng_hold.process_audio_turn(np.zeros(1600, dtype=np.float32), system_prompt="Be Fae.")
    assert res_hold.spoken_text == "<b>hi"
    assert len(res_hold.audio_out) > 0
    eng_hold.close()

    # 2) Malformed <tool_call> JSON must NOT feed raw JSON tokens to Talker
    eng_bad, _ = _make_fake_mlx_engine([["<tool_call>", "not_json", "</tool_call>", "<|im_end|>"]])
    res_bad = await eng_bad.process_audio_turn(np.zeros(1600, dtype=np.float32), system_prompt="Be Fae.")
    assert res_bad.tool_calls == []
    assert "not_json" not in res_bad.spoken_text
    assert "<tool_call>" not in res_bad.spoken_text
    assert res_bad.spoken_text == "Sorry, I couldn't parse that tool request."
    eng_bad.close()
