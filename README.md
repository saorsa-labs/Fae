# x0x-Fae — *Your Node's Spirit; Together, **the Fae***

> *Running alone on your machine, it is **your Fae** — a quiet, attentive spirit bound to your `x0x` node.*
> *When your Fae meets other Fae across the `x0x` gossip network, they gather into **the Fae**: a cooperative circle of helpers coordinating schedules, task lists, files, calls, and peer presence.*

`x0x-Fae` is a standalone, local-first Speech-to-Speech assistant for [`saorsa-labs/x0x`](https://github.com/saorsa-labs/x0x), powered by **`Qwen/Qwen3-Omni-30B-A3B-Instruct`** with a fine-tuned **Thinker + Audio Adapter (AuT)** LoRA trained across the entire `x0x` v0.62.1 surface (all 249 REST endpoints, 6 gateway/card routes, 23 daemonless CLI commands, 19 `config.toml` / ACL sections, CRDT Fae Diary, and multi-node "the Fae" circle workflows) while keeping **Talker** and **Code2Wav** completely frozen so streaming speech fidelity and latency stay intact.

---

## Architecture

```
Microphone (16 kHz PCM)
   │  Push-to-Talk / Wake-Word ("Hey Fae") + VAD Barge-In
   ▼
[ Qwen3-Omni-30B-A3B-Instruct (Thinker LoRA + AuT) ]
   │
   ├─► Intercepts <tool_call>...</tool_call> BEFORE Talker
   │        │
   │        ▼
   │   [ x0x-Fae Tool Executor ] ──► Loopback x0xd REST/WS + config.toml + x0x CLI
   │        │                        ├─ Fae Diary (CRDT KV Store `fae.diary` + TaskLists)
   │        │                        ├─ Calls & GUI (`POST /calls`, `POST /gui/show`)
   │        │                        ├─ Direct Messages, Groups, Files, Grants, Names
   │        │                        └─ "the Fae" Circle (Named Group + Presence + Tasks)
   │        ▼
   └─◄ Injects <tool_response> ──► [ Frozen Talker + Code2Wav ] ──► 24 kHz Spoken Audio
```

## Quickstart via `x0x` Plugin Installer

```bash
# Install the Fae plugin alongside x0x (isolated uv venv, zero bloat in x0x/x0xd)
x0x plugin install fae

# Start hands-free voice control (push-to-talk by default per ADR-A13)
x0x voice start

# Inspect daemon & Fae circle status
x0x voice status

# Stop the Fae voice sidecar
x0x voice stop
```

`x0x fae start|stop|status` is an alias for `x0x voice`, and `personal-helper` / `[plugins.personal_helper]` are accepted as compatibility aliases.

## Repository Layout

- `schemas/`:
  - `x0x_capability_manifest.json` — Complete machine-readable audit of `x0x` (249 canonical endpoints across 25 categories, 6 extra routes, 23 daemonless CLI commands, 6 MCP tools, WebSocket protocol, 19 config/ACL sections).
  - `x0x_tools.json` — Concise, 100%-coverage OpenAI/ChatML tool definitions used during training and live inference.
  - `x0x_tools_full.json` — Per-endpoint OpenAI tool definitions for full catalog reference.
- `bridge/`: Low-latency audio I/O + barge-in, `<tool_call>` interceptor, `x0xd` async client, Unix domain socket IPC server (`~/.x0x/plugins/fae/fae.sock`), Fae Diary, and "the Fae" circle coordinator.
- `dataset/`: Synthetic multi-turn ChatML trajectory generator (`generate_x0x_voice_dataset.py`) + 16 kHz Kokoro/neural TTS audio synthesizer (`synthesize_audio.py`).
- `training/`: Thinker+AuT LoRA trainer (`train_thinker_lora.py`), held-out tool accuracy evaluator (`eval_tool_accuracy.py`), verified frozen-Talker merge & export (`merge_and_export.py`), and Google Colab CUDA fallback (`colab_train_thinker_lora.ipynb`).
- `configs/`: Default `fae.toml`, systemd/launchd service files, vLLM-Omni & MLX serving configs, and quantization export script.
- `BENCHMARKS.md`: Measured training loss, held-out tool-call accuracy across all `x0x` categories, and audio-to-audio latency numbers.

## Truthful Capability Notes

- **Fae Diary & Scheduling**: `x0x` does not expose a dedicated `/diary` endpoint, so `x0x-Fae` stores personal and shared Fae circle schedules natively inside an `x0x` CRDT KV store (`fae.diary` via `/stores`) and `x0x` Task Lists (`/task-lists`).
- **Voice & Video Calls**: `x0x` handles encrypted call signaling (`POST /calls` with `video: true|false`) and opens the embedded GUI (`POST /gui/show`) where call media plays.
- **Wallets & Payments**: `x0x` v0.62.1 does not include a native wallet or payment ledger (`GET /introduction` only advertises a placeholder hint). Fae reports this honestly and offers real `x0x` alternatives such as trusted introductions, ShareGrants, or signed attestations.
