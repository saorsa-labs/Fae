# x0x-Fae Benchmarks & Evaluation

All metrics below were measured directly on `studio1.local` (**Apple M3 Ultra**, 80-core Metal 4 GPU, 512 GB unified memory) against the synthesized 4,200-sample `Kokoro-82M` 16 kHz mono dataset (`3,500` train / `350` val / `350` held-out test across all 33 `x0x` & Fae categories).

---

## 1. Training Configuration & Parameter Audit

- **Base Model:** `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`Qwen3OmniMoeThinkerForConditionalGeneration`, `bfloat16`)
- **Frozen Submodules:** `Talker` and `Code2Wav` completely excluded during training (`visual` frozen); **0 trainable parameters** outside Thinker + AuT.
- **LoRA Config:** `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, **386** Thinker text-attention + AuT audio-encoder linear projections
- **Trainable Parameters:** `25,260,032` (`0.08%` of `31,744,465,520` total Thinker parameters)
- **Optimization:** `steps = 45`, `grad_accum = 4` (`180` stratified training trajectories), cosine LR (`2.0e-4` -> `0.0`), gradient checkpointing enabled, duration `5453.1s` (`90m 53s`)

### Training & Validation Loss Curve

| Step | Train Loss | Val Loss (33 samples) | Elapsed (s) |
|---:|---:|---:|---:|
| 1 | 0.5339 | — | 126.3 |
| 2 | 0.2969 | — | 254.2 |
| 3 | 0.4525 | — | 380.2 |
| 4 | 0.2844 | — | 506.5 |
| 5 | 0.3451 | — | 617.9 |
| 10 | 0.7928 | — | 1155.7 |
| 15 | 0.3860 | 0.2806 | 1698.1 |
| 20 | 0.3048 | — | 2362.3 |
| 25 | 0.2119 | — | 2911.8 |
| 30 | 0.2831 | 0.2214 | 3454.4 |
| 35 | 0.1569 | — | 4117.9 |
| 40 | 0.0910 | — | 4657.6 |
| 45 | 0.0874 | 0.2124 | 5202.5 |

---

## 2. Held-Out Test Split Evaluation (`350` Unseen Spoken Audio Turns)

| Metric | Score | Count |
|---|---:|---:|
| **Tool Name Sequence Accuracy** (`tool_name_match_pct`) | **97.71%** | 342 / 350 |
| **Structured Call Accuracy** (`structured_call_match_pct`) | **80.86%** | 283 / 350 |
| **Strict Literal JSON Match** (`strict_literal_match_pct`) | **74.57%** | 261 / 350 |
| **JSON Parse Failures** | **0** | 0 / 350 |
| **Mean Thinker Inference Latency** | **5228.2 ms** | — |

> **Metric Definitions:**
> - `tool_name_match_pct`: Exact match on predicted tool call sequence names.
> - `structured_call_match_pct`: Exact match on tool name, `action` enum, all IDs (`agent_id`, `group_id`, `list_id`, `store_id`, `event_id`, etc.), booleans, and numbers, with normalization only on free-text prose (`body`, `payload`, `title`, `task_title`, `message`, `words`) and unstated optional defaults (`limit`, `timeout_ms`, `description`).
> - `strict_literal_match_pct`: Character-for-character JSON argument equality.

### Per-Category Breakdown (All 33 Categories)

| Category | Samples | Tool Name | Structured | Strict Literal |
|---|---:|---:|---:|---:|
| `acl` | 6 | 100.00% | 100.00% | 100.00% |
| `ai_gateway` | 3 | 100.00% | 100.00% | 100.00% |
| `calls` | 19 | 100.00% | 57.89% | 57.89% |
| `clarification` | 3 | 100.00% | 100.00% | 100.00% |
| `connect` | 15 | 100.00% | 93.33% | 93.33% |
| `contacts` | 6 | 100.00% | 66.67% | 66.67% |
| `destructive_confirm` | 5 | 100.00% | 100.00% | 100.00% |
| `direct` | 20 | 100.00% | 100.00% | 100.00% |
| `discovery` | 17 | 100.00% | 76.47% | 76.47% |
| `exec` | 7 | 100.00% | 71.43% | 71.43% |
| `fae_circle` | 11 | 100.00% | 63.64% | 54.55% |
| `fae_diary` | 11 | 100.00% | 36.36% | 36.36% |
| `files` | 9 | 100.00% | 100.00% | 100.00% |
| `grants` | 14 | 100.00% | 50.00% | 50.00% |
| `groups` | 5 | 100.00% | 100.00% | 100.00% |
| `gui` | 8 | 100.00% | 100.00% | 100.00% |
| `harness` | 3 | 100.00% | 100.00% | 100.00% |
| `history` | 14 | 100.00% | 100.00% | 57.14% |
| `identity` | 19 | 94.74% | 84.21% | 84.21% |
| `machines` | 13 | 100.00% | 100.00% | 84.62% |
| `messaging` | 7 | 100.00% | 57.14% | 57.14% |
| `named-groups` | 12 | 100.00% | 100.00% | 91.67% |
| `names` | 15 | 100.00% | 80.00% | 80.00% |
| `network` | 12 | 100.00% | 100.00% | 66.67% |
| `presence` | 9 | 100.00% | 11.11% | 11.11% |
| `status` | 12 | 50.00% | 50.00% | 25.00% |
| `stores` | 11 | 100.00% | 100.00% | 100.00% |
| `tasks` | 13 | 100.00% | 76.92% | 76.92% |
| `trust` | 12 | 100.00% | 100.00% | 100.00% |
| `upgrade` | 13 | 100.00% | 100.00% | 100.00% |
| `wallet_refusal` | 3 | 100.00% | 100.00% | 100.00% |
| `websocket` | 7 | 100.00% | 100.00% | 100.00% |
| `x0x_config` | 16 | 93.75% | 62.50% | 31.25% |

---

## 3. Frozen Talker/Code2Wav Verification, Quantization & Audio-to-Audio Latency

- **Merged Checkpoint:** `artifacts/x0x-fae-qwen3-omni-merged` (`70.52 GB` bf16)
- **Frozen Talker SHA-256 (unchanged):** `6c103d4648647ad0dd2885f408de28595663d592db7992d25591de85bf6b8aea`
- **Frozen Code2Wav SHA-256 (unchanged):** `66b5f607a64c16b52a9bea038163c47bae90a78e230d65b694ea3673d9a6b1a4`
- **4-Bit Runtime Artifact:** `artifacts/x0x-fae-qwen3-omni-4bit` (`18,957` Thinker 2D weights quantized to 4-bit group-64; Talker & Code2Wav preserved in bf16) — **`25.05 GB`** (`2.81x` reduction from `70.52 GB`)

### End-to-End Audio-In -> Tool-Call -> Audio-Out Sample (`test_00078`)

- **Input Speech (16 kHz WAV):** *"open the settings view in the x0x GUI."*
- **Intercepted `<tool_call>`:** `{"name": "x0x_gui", "arguments": {"action": "show", "view": "settings"}}`
- **Thinker Latency:** `4,446.7 ms`
- **Frozen Talker + Code2Wav Synthesis (`speaker="Chelsie"`):** `8,307.2 ms`
- **Total Turn Latency:** `12,753.9 ms`
- **Output Spoken Reply:** *"Opened the settings view in your x0x GUI."* (`99,285` samples at `24 kHz`, `4.14 s`, RMS `0.09751`)

---

## 4. Live `x0xd` Integration Test Results

- `pytest -v` (`tests/test_e2e_x0xd.py` + unit suites): **10 / 10 PASSED** (`3.29s`) against a live isolated `x0xd` node exercising `x0x_node_status`, `fae_diary` (backed by real `x0xd` CRDT KV store `/stores`), `x0x_calls` (`POST /calls` with `video: true`), `fae_circle`, and `x0x_config`.
