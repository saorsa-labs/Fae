"""Qwen3-Omni-30B-A3B-Instruct runtime with Thinker-before-Talker tool interception."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from bridge.audio_io import AudioPlaybackBuffer, synthesize_mock_tone, wav_bytes_to_float32
from bridge.config import FaeConfig
from bridge.tool_executor import X0xToolExecutor, extract_tool_calls, strip_tool_calls


FAE_SYSTEM_PROMPT = (
    "You are Fae, the user's personal local voice spirit bound to their x0x node. "
    "When linked with other x0x-Fae helpers across the gossip network, you act together as 'the Fae' circle. "
    "Rules: "
    "1. Use the provided x0x and Fae tools to inspect state, configure settings, manage Fae diary entries, coordinate with the Fae circle, initiate calls, and send messages. "
    "2. Never fabricate IDs, balances, or tool outputs. x0x has no native wallet/payments endpoint; state that honestly and suggest trusted introductions, ShareGrants, or signed attestations instead. "
    "3. Keep spoken responses concise (1-2 natural spoken sentences), warm, and clear, with zero raw JSON, markdown tables, or long hex strings unless asked."
)


@dataclass
class TurnResult:
    transcript: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    spoken_text: str
    audio_out: np.ndarray
    sample_rate_out: int


class OmniEngine:
    """Runs Thinker -> tool interception -> Talker+Code2Wav across backends."""

    def __init__(
        self,
        cfg: FaeConfig,
        executor: X0xToolExecutor,
        tools_path: Path | None = None,
        playback: AudioPlaybackBuffer | None = None,
    ) -> None:
        self.cfg = cfg
        self.executor = executor
        self.playback = playback
        default_tools = Path(__file__).resolve().parent.parent / "schemas" / "x0x_tools.json"
        self.tools = json.loads((tools_path or default_tools).read_text(encoding="utf-8"))
        self._model = None
        self._processor = None
        self._mlx_engine = None

    def interrupt(self) -> int:
        """Signal immediate barge-in cancellation to active streaming inference."""
        if self._mlx_engine is not None:
            return self._mlx_engine.interrupt()
        return 0

    async def _build_node_context_suffix(self) -> str:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        contacts_line = "none"
        groups_line = "none"
        try:
            c_resp = await self.executor.client.request("GET", "/contacts")
            contacts = c_resp if isinstance(c_resp, list) else c_resp.get("contacts", [])
            if contacts:
                contacts_line = "; ".join(
                    f"{c.get('label', 'peer')}: agent_id={c.get('agent_id', '')}"
                    for c in contacts[:12]
                    if isinstance(c, dict)
                )
        except Exception:
            pass
        try:
            g_resp = await self.executor.client.request("GET", "/groups")
            groups = g_resp if isinstance(g_resp, list) else g_resp.get("groups", [])
            if groups:
                groups_line = "; ".join(
                    f"{g.get('name', 'group')}: group_id={g.get('group_id') or g.get('id', '')}"
                    for g in groups[:12]
                    if isinstance(g, dict)
                )
        except Exception:
            pass
        return (
            "Node Context:\n"
            f"- Reference UTC time: {now_utc}\n"
            f"- Contacts: {contacts_line}\n"
            f"- Groups: {groups_line}"
        )

    async def _build_node_context_prompt(self) -> str:
        ctx = await self._build_node_context_suffix()
        return f"{FAE_SYSTEM_PROMPT}\n\n{ctx}"

    def _ensure_transformers_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        dtype = torch.bfloat16 if torch.cuda.is_available() or torch.backends.mps.is_available() else torch.float32
        self._processor = Qwen3OmniMoeProcessor.from_pretrained(self.cfg.model)
        base_model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            self.cfg.quantized_model_path or self.cfg.model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if torch.backends.mps.is_available() and not torch.cuda.is_available():
            base_model = base_model.to("mps")
        if self.cfg.adapter_path:
            base_model.thinker = PeftModel.from_pretrained(base_model.thinker, self.cfg.adapter_path)
        self._model = base_model
        self._model.eval()

    async def process_audio_turn(
        self,
        audio: np.ndarray | bytes,
        *,
        hint_text: str | None = None,
        confirmed: bool = False,
        history: list[dict[str, Any]] | None = None,
    ) -> TurnResult:
        if isinstance(audio, bytes):
            if not audio:
                audio_arr = np.zeros(0, dtype=np.float32)
            else:
                audio_arr, _ = wav_bytes_to_float32(audio, target_sr=self.cfg.sample_rate_in)
        else:
            audio_arr = np.asarray(audio, dtype=np.float32).reshape(-1)

        if self.cfg.backend == "mock":
            return await self._run_mock_turn(audio_arr, hint_text=hint_text, confirmed=confirmed)
        if self.cfg.backend == "vllm":
            return await self._run_vllm_turn(audio_arr, hint_text=hint_text, confirmed=confirmed, history=history)
        if self.cfg.backend == "mlx":
            return await self._run_mlx_turn(audio_arr, hint_text=hint_text, confirmed=confirmed, history=history)
        return await self._run_transformers_turn(audio_arr, hint_text=hint_text, confirmed=confirmed, history=history)

    async def _run_mlx_turn(
        self,
        audio_arr: np.ndarray,
        *,
        hint_text: str | None,
        confirmed: bool,
        history: list[dict[str, Any]] | None,
    ) -> TurnResult:
        from bridge.mlx_omni_engine import MlxOmniEngine, MlxOptimizationFlags

        if self._mlx_engine is None:
            flags = MlxOptimizationFlags.for_step(self.cfg.mlx_step)
            flags.talker_quant_bits = self.cfg.mlx_talker_bits
            flags.first_chunk_frames = self.cfg.mlx_first_chunk_frames
            flags.code2wav_sliding_window = self.cfg.mlx_code2wav_sliding_window
            flags.idle_ack_enabled = self.cfg.mlx_idle_ack_enabled
            flags.idle_ack_delay_ms = self.cfg.mlx_idle_ack_delay_ms
            flags.concise_prompt = self.cfg.mlx_concise_prompt
            flags.prewarm_kv_cache = self.cfg.mlx_prewarm_kv_cache
            flags.streaming_aut = self.cfg.mlx_streaming_aut
            self._mlx_engine = MlxOmniEngine(
                self.cfg,
                self.executor,
                tools=self.tools,
                flags=flags,
                playback=self.playback,
            )
        elif self.playback is not None and self._mlx_engine.barge_in._playback is None:
            self._mlx_engine.barge_in._playback = self.playback
        # Keep system+tools prefix invariant so Step 1 KV cache hits on every turn; pass volatile context in user turn.
        node_ctx = await self._build_node_context_suffix()
        return await self._mlx_engine.process_audio_turn(
            audio_arr,
            system_prompt=FAE_SYSTEM_PROMPT,
            node_context=node_ctx,
            hint_text=hint_text,
            confirmed=confirmed,
            history=history,
        )

    async def _run_mock_turn(self, audio_arr: np.ndarray, *, hint_text: str | None, confirmed: bool) -> TurnResult:
        prompt = (hint_text or "").strip().lower()
        calls: list[dict[str, Any]] = []
        spoken = "Your Fae is listening and ready."

        if "circle" in prompt or "the fae" in prompt:
            calls = [{"name": "fae_circle", "arguments": {"action": "circle_status"}}]
        elif "health" in prompt or "status" in prompt:
            calls = [{"name": "x0x_node_status", "arguments": {"action": "status"}}]
        elif "diary" in prompt or "schedule" in prompt or "meeting" in prompt:
            if "list" in prompt or "check" in prompt or "what" in prompt:
                calls = [{"name": "fae_diary", "arguments": {"action": "list_events"}}]
            else:
                calls = [{"name": "fae_diary", "arguments": {"action": "add_event", "title": "Fae Circle Sync", "start_iso": "2026-12-14T15:00:00Z"}}]
        elif "video call" in prompt or "call " in prompt:
            target = "00" * 32
            m = re.search(r"([0-9a-f]{64})", prompt)
            if m:
                target = m.group(1)
            calls = [{"name": "x0x_calls", "arguments": {"action": "create", "agent_id": target, "video": "video" in prompt}}]
        elif "message" in prompt or "send" in prompt or "dm" in prompt:
            m = re.search(r"([0-9a-f]{64})", prompt)
            target = m.group(1) if m else "00" * 32
            calls = [{"name": "x0x_direct_messaging", "arguments": {"action": "send", "agent_id": target, "payload": hint_text or "Hello from Fae"}}]
        elif "config" in prompt:
            calls = [{"name": "x0x_config", "arguments": {"action": "get_section", "file": "config.toml", "section": "network"}}]
        elif "wallet" in prompt or "pay" in prompt:
            spoken = "x0x does not have a native wallet or payment ledger yet, though I can help with a trusted introduction or a ShareGrant."

        results = await self.executor.execute_all(calls, confirmed=confirmed) if calls else []
        if calls:
            first_res = results[0]["response"]
            if isinstance(first_res, dict) and first_res.get("error"):
                spoken = f"That ran into an issue: {first_res['error']}"
            elif calls[0]["name"] == "fae_diary":
                spoken = "Done — your Fae diary has been updated in your CRDT store."
            elif calls[0]["name"] == "x0x_calls":
                spoken = "Call signaling has started; open the x0x GUI for media."
            elif calls[0]["name"] == "x0x_direct_messaging":
                spoken = "Direct message dispatched over x0x."
            elif calls[0]["name"] == "x0x_config":
                spoken = "Checked your x0x network configuration."
            elif calls[0]["name"] == "fae_circle":
                spoken = "Checked the Fae circle status across your node."
            else:
                spoken = "Your x0x node is healthy and running."

        return TurnResult(
            transcript=hint_text or f"<audio:{len(audio_arr)} samples>",
            tool_calls=calls,
            tool_results=results,
            spoken_text=spoken,
            audio_out=synthesize_mock_tone(0.25, 520.0, self.cfg.sample_rate_out),
            sample_rate_out=self.cfg.sample_rate_out,
        )

    async def _run_vllm_turn(
        self,
        audio_arr: np.ndarray,
        *,
        hint_text: str | None,
        confirmed: bool,
        history: list[dict[str, Any]] | None,
    ) -> TurnResult:
        import base64
        from bridge.audio_io import pcm16_to_wav_bytes

        wav_b64 = base64.b64encode(pcm16_to_wav_bytes(audio_arr, self.cfg.sample_rate_in)).decode("ascii")
        messages = list(history or [{"role": "system", "content": FAE_SYSTEM_PROMPT}])
        content: list[dict[str, Any]] = [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]
        if hint_text:
            content.append({"type": "text", "text": hint_text})
        messages.append({"role": "user", "content": content})

        all_calls: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        async with httpx.AsyncClient(base_url=self.cfg.vllm_base_url, timeout=60.0, trust_env=False) as client:
            for _ in range(4):
                resp = await client.post("/chat/completions", json={
                    "model": self.cfg.model,
                    "messages": messages,
                    "tools": self.tools,
                    "temperature": 0.2,
                })
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                text = msg.get("content") or ""
                calls = extract_tool_calls(text)
                for tc in msg.get("tool_calls", []):
                    fn = tc.get("function", tc)
                    raw_args = fn.get("arguments", {})
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    calls.append({"name": fn["name"], "arguments": args})
                if not calls:
                    spoken = strip_tool_calls(text)
                    return TurnResult(hint_text or "", all_calls, all_results, spoken, synthesize_mock_tone(0.15), self.cfg.sample_rate_out)
                all_calls.extend(calls)
                results = await self.executor.execute_all(calls, confirmed=confirmed)
                all_results.extend(results)
                messages.append({"role": "assistant", "content": text})
                for r in results:
                    messages.append({"role": "tool", "content": json.dumps(r["response"])})
        return TurnResult(hint_text or "", all_calls, all_results, "Completed your x0x request.", synthesize_mock_tone(0.15), self.cfg.sample_rate_out)

    async def _run_transformers_turn(
        self,
        audio_arr: np.ndarray,
        *,
        hint_text: str | None,
        confirmed: bool,
        history: list[dict[str, Any]] | None,
    ) -> TurnResult:
        import torch

        self._ensure_transformers_loaded()
        assert self._model is not None and self._processor is not None

        sys_prompt = await self._build_node_context_prompt()
        messages: list[dict[str, Any]] = list(history or [{"role": "system", "content": sys_prompt}])
        user_content: list[dict[str, Any]] = [{"type": "audio", "audio": audio_arr}]
        if hint_text:
            user_content.append({"type": "text", "text": hint_text})
        messages.append({"role": "user", "content": user_content})

        all_calls: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []

        for step in range(4):
            # Generate text-only during Thinker tool planning so <tool_call> never feeds Talker
            text_prompt = self._processor.apply_chat_template(
                messages,
                tools=self.tools,
                add_generation_prompt=True,
                tokenize=False,
            )
            inputs = self._processor(
                text=text_prompt,
                audio=[audio_arr] if step == 0 else None,
                sampling_rate=self.cfg.sample_rate_in,
                return_tensors="pt",
                padding=True,
            ).to(self._model.device)

            eos_id = self._processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
            pad_id = self._processor.tokenizer.pad_token_id or eos_id
            with torch.no_grad():
                think_ids = self._model.thinker.generate(
                    **inputs,
                    max_new_tokens=384,
                    do_sample=False,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
            prompt_len = inputs["input_ids"].shape[1]
            reply_text = self._processor.batch_decode(think_ids[:, prompt_len:], skip_special_tokens=True)[0]
            calls = extract_tool_calls(reply_text)
            if not calls:
                # Now run Talker + Code2Wav on final clean spoken response
                spoken = strip_tool_calls(reply_text) or "Done."
                audio_out = self._synthesize_with_talker(messages, audio_arr, spoken)
                return TurnResult(hint_text or "", all_calls, all_results, spoken, audio_out, self.cfg.sample_rate_out)

            all_calls.extend(calls)
            results = await self.executor.execute_all(calls, confirmed=confirmed)
            all_results.extend(results)
            messages.append({"role": "assistant", "content": reply_text})
            for r in results:
                messages.append({"role": "tool", "content": f"<tool_response>\n{json.dumps(r['response'])}\n</tool_response>"})

        return TurnResult(hint_text or "", all_calls, all_results, "Done.", synthesize_mock_tone(0.15), self.cfg.sample_rate_out)

    def _synthesize_with_talker(self, messages: list[dict[str, Any]], audio_arr: np.ndarray, spoken_text: str) -> np.ndarray:
        import torch

        text_prompt = self._processor.apply_chat_template(messages, tools=self.tools, add_generation_prompt=True, tokenize=False)
        inputs = self._processor(text=text_prompt, audio=[audio_arr], sampling_rate=self.cfg.sample_rate_in, return_tensors="pt", padding=True).to(self._model.device)
        with torch.no_grad():
            _, audio_tensor = self._model.generate(**inputs, speaker=self.cfg.speaker, thinker_max_new_tokens=256, return_audio=True)
        if audio_tensor is None:
            return synthesize_mock_tone(0.15, 440.0, self.cfg.sample_rate_out)
        return audio_tensor.reshape(-1).detach().cpu().float().numpy()
