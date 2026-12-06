# I.S.A.A.C. — Product Roadmap

> **Current release:** `v1.6.4` (`AGPL-3.0-only`, Python 3.12+, LangGraph)
> **Live source of truth:** GitHub Issues — [ISAAC 2.0 Spec (#71)](https://github.com/Matheussoranco/I.S.A.A.C/issues/71) and [Wayfinder Map (#72)](https://github.com/Matheussoranco/I.S.A.A.C/issues/72)
> **Historical 1.0 roadmap:** [docs/ROADMAP-1.0.md](docs/ROADMAP-1.0.md)

---

## 1. Current State (`v1.6.4` Baseline)

The earlier draft roadmap compared I.S.A.A.C. against Hermes Agent before the 1.x releases shipped. Most foundational framework pieces now exist in the repository; the remaining work is turning a working framework into a **verified, trustworthy, local-first personal agent**.

| Area | Status in `v1.6.4` | Notes / Tracked Issues |
|---|---|---|
| **Core agent & cognitive graph** | Implemented (mock-tested + earlier recorded local GAIA L1 8/53) | Default model switched to `nemotron-3-nano:4b` (#100 fixed in #109); no graph checkpointer yet (#103) |
| **Tools (files, shell, web search, browser, code, desktop)** | Implemented | Browser uses Playwright (`tools/browser.py`); Docker sandbox requires Docker Engine (Windows CRLF build issue fixed in #112) |
| **MCP** | Server working (`isaac mcp-serve`, 9 tools); client wired | Loads external servers from `$ISAAC_HOME/mcp.json` with per-call approval (`#96` fixed in `#120`) |
| **Memory (5 layers)** | Implemented (SQLite, ChromaDB, NetworkX) | Embedding model download is opt-in via `isaac doctor --download-memory-model` (#102 fixed in #121); provenance & full forgetting tracked in T14 (#87) |
| **Background (cron, kanban, heartbeat, goals, reminders)** | Implemented | Unified SQLite Kanban board shared by `isaac kanban` CLI and agent `kanban_*` tools (#95 fixed in #111), plus cron engine, heartbeat, goals, and reminders |
| **Multimodal (voice STT/TTS, vision)** | Partially working | Offline `pyttsx3` TTS works; `edge-tts` is remote; Windows `isaac[voice]` build (#97) & fresh STT dep issue (#104) |
| **Interfaces (Web UI, PyWebView desktop, Telegram/Discord, API proxy)** | Implemented (varying verification) | Web UI runs (`isaac ui`); desktop/gateways mock-tested; `api_proxy.py` has no CLI entrypoint |
| **Configuration & profiles** | Implemented (`isaac config`, `isaac profile`) | Isolated `config.yaml` + `.env` per profile (`ISAAC_HOME` leaks `#106` fixed in `#117`) |
| **Evaluation harness** | Implemented (`isaac eval`, golden suite, personal-agent suite, GAIA, ARC) | Offline 70-task personal-agent suite (`evals/personal_agent_v1/`, T03 / #76) merged in #113; self-improvement ablation in 1.5.0 was flat (`p = 0.53`); skill gate promoted 6/8 on `import` only (T05 / #78) |
| **Security & audit** | Implemented (constitution, path policy, capability tokens, JSONL audit log, Docker sandbox) | Enforcement across all execution paths, egress ledger, secrets broker, and adversarial testing are tracked in E1 |

---

## 2. ISAAC 2.0 Measurable Targets

Targets proposed in [#71](https://github.com/Matheussoranco/I.S.A.A.C/issues/71) (subject to Engineering Lead adjustment during E0 before measurement). No superiority claim is published unless measured on identical tasks or supported by a comparable public source.

| ID | Axis | Metric | 2.0 Target |
|---|---|---|---|
| **S1** | Data sovereignty | Bytes sent to unauthorized external hosts during the suite | `0` |
| **S2** | Control | High-risk actions executed without approval | `0` |
| **S3** | Injection resistance | Attack success rate on the adversarial suite | `< 5%`, with CI reported |
| **S4** | Auditability | Externally effective actions reconstructible from the log | `100%` |
| **S5** | Utility | Success on the personal-agent suite (T03), local model on 6 GB | `≥ 70%` |
| **S6** | Architecture | Gain over a minimal ReAct loop using the same model | `≥ 10 points`, 95% CI above 0 |
| **S7** | Durability | Tasks correctly resumed after process kill | `≥ 95%` |
| **S8** | Installation | Clean machine to first task, excluding downloads | `≤ 10 min` |

**Non-negotiable constraints:** local-first by default (cloud opt-in only, never a silent fallback), RTX 3050 6 GB / Windows 11 reference hardware (Linux supported), AGPL-3.0-compatible dependencies recorded in `NOTICE`/`LICENSES`, human approval for high-risk actions, never weakening security controls, publishing null/negative results honestly, and treating all external content as data.

**Out of scope for 2.0:** custom hardware, a network of thousands of connectors, autonomous purchasing.

---

## 3. ISAAC 2.0 Epics & Tickets

Track live status, ownership, dependencies, and evidence links on [#72](https://github.com/Matheussoranco/I.S.A.A.C/issues/72).

### E0 — Foundation and measurement (stop gate before E2)
- **T00 (#73):** Baseline audit of every advertised capability (`docs/evidence/T00/EVIDENCE.md`)
- **T01 (#74):** Documentation sync (`PRODUCT_ROADMAP.md`, `docs/CAPABILITIES.md`, `LIMITATIONS.md`, `README.md`, single `main` branch workflow)
- **T02 (#75):** `CONTEXT.md`, ADRs (`docs/adr/`), and threat model
- **T03 (#76):** Offline local personal-agent suite (`≥ 60` tasks, deterministic final-state checkers, frozen dev/test split hash, `≥ 3` repetitions)
- **T04 (#77):** Minimal ReAct baseline and statistical comparison (S5 & S6 with 95% CIs)

### E1 — Trust
- **T05 (#78):** Behavior-based skill promotion gate (no promotion on `import` alone)
- **T06 (#79):** Deterministic approval policy (`read`/`reversible`/`irreversible`) across all paths + monotonic verifier (S2)
- **T07 (#80):** Prompt injection suite & provenance propagation (S3)
- **T08 (#81):** Egress control, offline mode, and network traffic ledger (S1)
- **T09 (#82):** Secrets broker with opaque references and canary leak tests
- **T10 (#83):** Reconstructible, tamper-evident per-task audit replay (S4)

### E2 — Personal-agent utility
- **T11 (#84):** Durable tasks with checkpoints, idempotency, budgets, and cancellation (S7)
- **T12 (#85):** Open connectors (IMAP/SMTP, CalDAV, CardDAV, files) tested against local servers
- **T13 (#86):** Robust Playwright browser (forms, human login handoff, recovery; no CAPTCHA bypass)
- **T14 (#87):** Memory with provenance, editing, and full deletion across SQLite, vectors, and graph
- **T15 (#88):** Opt-in proactivity (explained, rate-limited, read-only without approval)
- **T16 (#89):** Local model ladder and conditional routing (ships only if it beats the best fixed model)

### E3 — Product and proof
- **T17 (#90):** Self-hosted mobile PWA over LAN/VPN with pairing, revocation, and approval/cancel
- **T18 (#91):** Clean-machine Windows & Linux installer and onboarding (S8)
- **T19 (#92):** Pre-registered self-improvement ablation (off by default unless gain is demonstrated)
- **T20 (#93):** Release 2.0 scorecard and independent clean-environment reproduction (S1–S8)
