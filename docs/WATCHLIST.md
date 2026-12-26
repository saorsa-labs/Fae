# Watchlist

Technologies we are watching. They are not dependencies, and none has been adopted.

## NVlabs/Skill2Env

- Repository: <https://github.com/NVlabs/Skill2Env> (Apache-2.0)
- Paper: [arXiv:2612.31936](https://arxiv.org/pdf/2612.31936)
- What it does: turns `SKILL.md` folders into Dockerized Harbor eval/RL environments, using a Plan → Build → Gate pipeline.
- Datasets: 7,496 full tasks, plus 1,508 `skill2env-lite` tasks filtered for smaller models.
- Why we keep it: once Fae's butler skills are ported, it can generate locked pass/fail eval environments for them. An optional later use is small-model RL on MiniCPM5-2B over Fae's x0x-only tool surface.
- Requires: a Linux Docker host and Codex CLI auth.

## llama.blood (formerly blood.cpp)

- Repository: <https://github.com/Heman10x-NGU/llama.blood> (MIT)
- What it is: a native Blood 0.0.22 LLM engine with Apple Metal and CUDA, compile-time zero-network (no `.Net` capability), and shared-prefix multi-agent KV reads.
- As of v1.0.0 (26 Dec 2026): Q4_K / Q4_K_M, Qwen3, sampling, and an OpenAI/Anthropic-compatible HTTP server.
- Still missing for Fae: MiniCPM5 architecture support and a CPU fallback.

## Google LiteRT-LM Apple Core AI (ANE)

- Announcement: <https://developers.googleblog.com/run-gemma-4-faster-on-desktop-with-new-litert-accelerators/>
- What it does: runs Gemma 4 E2B on the Apple Neural Engine, on macOS 27.2+.
- Reported: about 7.1–7.3k tok/s prefill, 1.19 GB inference RAM, and about 12% CPU.
- Caveats: about 126 s cold load on the current nightly; `.litertlm` Core AI builds only.
- Why we watch it: a possible future macOS ANE backend, once startup caching and broader model support land. MiniCPM5-2B Q4_K_M stays the default butler model.
