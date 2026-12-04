# Known Limitations (1.6.4)

I.S.A.A.C. 1.6.4 is a local-first autonomous agent **framework** (base for the 2.0 roadmap tracked in GitHub issues `#71` and `#72`). This file states plainly what that does — and does not — mean, so capability claims in the README and docs can be read with the right calibration.

The packaged desktop build targets 64-bit Windows 10 and Windows 11 and needs Microsoft Edge WebView2 Runtime. It does not claim compatibility with 32-bit Windows, Windows 8.1 or older, macOS, or Linux. Endpoint security must permit the signed-or-unsigned single-file application to expand its bundled runtime in the user's temporary directory.

## What "stable" means here

- The CLI commands and the public Python API (`AgentLoop`, `Orchestrator`, the tool registry, the memory manager) are frozen for the 1.x series.
- The unit/integration suite targets Python 3.12 and 3.13; lint, format, and the configured mypy check are enforced in CI.
- The safety boundary (path confinement + credential deny-list, constitutional shell gating, risk-gated tool approval, sandboxed code execution) is covered by dedicated tests.

## What is **not** yet proven

- **The public-benchmark number is a floor, not a competitive score.**
  ARC-AGI-1 public evaluation set: 2/400 (0.5%) with the LLM-free symbolic solver, single attempt (2026-07-03 — see the README). Published LLM systems score 8–21% on the identical task set, so comparative claims ("SOTA") remain firmly off the table per the roadmap gate. The value of the number is that it is public, reproducible on any machine with no model configured, and regression-gated in nightly CI. The internal golden suite additionally has a recorded live-model result (31/33 with `qwen3-coder:480b-cloud`, 2026-06-10). GAIA L1 has a clean, fully local measurement — 8/53 (15.1%) with `nemotron-3-nano:4b` on a 6 GB laptop GPU (2026-07-05) — which beats the GAIA paper's 2023 GPT-4-class baselines on the same split but sits far below 2025's top agents (92–98%). It is a single run of a small model: treat it as a capability-per-watt data point, not a leaderboard entry. The `qwen3-coder:480b-cloud` GAIA result (≥4/53, 2026-07-04) remains a quota-truncated lower bound.
- **Tests mock the LLM.** The test suite validates the machinery (loops, routing, memory, safety gates), not end-to-end task success against a live model. Real-world quality depends heavily on the model you configure.
- **Local-model ceiling & default model weight.** In v1.6.4, the configured default model is `qwen3.6`, which exceeds 6 GB VRAM on the reference RTX 3050 6 GB laptop GPU and runs mostly on CPU (#100; Engineering Lead decision recorded to switch the default to `nemotron-3-nano:4b`). Even with a 4B-class local model, hard multi-step tasks fail more often than with a frontier cloud model; configure a larger local model or an explicit opt-in cloud provider for harder work.
- **Constrained decoding fixes call *shape*, not tool *choice*.** 1.4.0 makes `gemma3:1b` — a model Ollama rejects every tools-bearing request for — usable as an agent: 0/20 requests accepted natively becomes 20/20 accepted with 20/20 well-formed calls under the grammar. But it picks the **right** tool only 8 times in 20 (40%). A grammar cannot make a 1B model reason, so the `minimal` rung needs supervision on multi-step tasks and is there to run on hardware that cannot hold anything larger — not to match the rungs above. On models that *do* advertise the `tools` capability the measured malformed rate is already 0.0%, so the repair and Reflexion layers are a safety net that never fired in testing rather than a visible upgrade (`docs/MODELS.md`).
- **Self-improvement gain is not yet demonstrated.** The recorded 1.5.0 ablation (`evals/results/ablation_1.5.0.json`, cloud model) was flat (`p = 0.53`), and in `evals/results/skill_gate.json` 6 of 8 skill promotions rested on structural `import` evidence rather than independent behavioral verification (tracked in T05 / #78 and T19 / #92).

## Operational caveats

- **Run traces omit content by default.** The SQLite trace store retains run timing, status, and limited event metadata, but omits task text, tool arguments, model text, and output. Opening an older trace database scrubs previously stored content. Runs older than 30 days are removed on the next run. Applications that explicitly enable full-content traces are responsible for access control of that local database.
- **No graph checkpointer / time-travel replay yet.** `src/isaac/core/graph.py` calls `graph.compile()` without a checkpointer (#103; durable checkpoints tracked in T11 / #84).
- **Host-reach tools are powerful.** `shell` and `fs_*` operate on your real machine. Credential stores are hard-denied and `allowed_paths` confines access, but you should still scope `ISAAC_ALLOWED_PATHS` to the directories you actually want organised, and leave `ISAAC_SHELL_UNRESTRICTED` off.
- **Prompt injection is mitigated, not solved.** The Guard node and the constitution catch known patterns, web/search/email tool output is provenance-tagged as untrusted, and secrets are redacted from tool outputs — but adversarial content can still steer the model. Keep high-risk tools behind approval (the default).
- **Remote services in optional features.** `edge-tts` calls a remote Microsoft service; use `--engine pyttsx3` for offline TTS. ChromaDB's default embedding model downloads ~83 MB on first use (#102). Egress allowlisting and a network traffic ledger are tracked in T08 (#81).
- **Feature parity is not model parity.** The native app implements the same essential computer-use protocol shape as a frontier agent: live screenshots, model-proposed action batches, visible cursor feedback, post-action screenshots, cancellation, persistent chats, and scoped human approvals. This is not a claim that a selected model matches ChatGPT, Codex, or Hermes in reasoning quality, reliability, training, context, or private infrastructure.
- **Computer use is fallible.** It depends on the current pixels and may be affected by display scaling, transient UI state, virtual desktops, protected windows, or multi-monitor layouts. The OpenAI path requires a compatible model/API account and can incur API charges. Local and other providers use the generic bounded tool loop and may be materially less capable.
- **No unattended high-risk autonomy.** Mouse/keyboard batches require human approval for each actionable batch. The PyAutoGUI top-left failsafe remains available as an emergency stop.
- **Self-improvement needs data.** Skill curation and prompt evolution only act after enough telemetry accumulates; a fresh install has nothing to improve from.
- **Docker is required for sandboxed code.** Without a running Docker engine the `code` tool and learned-skill promotion are unavailable by default (run `isaac doctor` to check). Host verification is an explicit development-only opt-out, not an automatic fallback.

## Known baseline defects (v1.6.4 audit)

The T00 baseline audit (#73) confirmed the following defects on `main` @ `v1.6.4` (each tracked as an open issue):

- **Windows sandbox image CRLF (#94):** Building `sandbox_image/` or `sandbox_image_ui/` from a Windows checkout fails at container startup because the shell entrypoints carry CRLF line endings.
- **`isaac kanban` CLI crash & dispatcher (#95):** `isaac kanban` raises a circular `ImportError` on startup, and nothing starts the kanban dispatcher automatically.
- **MCP client unwired (#96):** `load_mcp_servers_from_config` is never invoked by the agent runtime, so external MCP servers are not loaded.
- **Voice extra & STT on Windows (#97, #104):** `isaac[voice]` fails to build `webrtcvad` without a C++ compiler on Windows, and fresh-install `faster-whisper` / `av` versions fail during `isaac transcribe`.
- **`isaac doctor` install hints (#98):** Hints suggest `pip install 'isaac[...]'`, which points to an unrelated PyPI package.
- **Missing Ollama model UX (#99):** Running with no Ollama models pulled surfaces a raw 404 instead of an actionable `ollama pull` command.
- **Test suite side effects (#101) & `ISAAC_HOME` leaks (#106):** Some tests touch user data / network, and REPL history plus the `.ics` calendar connector hardcode `~/.isaac` instead of `ISAAC_HOME`.
- **Timed-out runs keep the local model busy (#107):** Cancelling or timing out an agent run leaves the blocking `llm.invoke` thread running in Ollama without an output-length cap, blocking subsequent local requests.
- **Web search frequently returns empty results (#110):** Packaging still depends on legacy `duckduckgo-search` (renamed `ddgs`), and empty results are reported as successes without retry.
