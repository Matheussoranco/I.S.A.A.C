# T00: Baseline audit

Issue #73. Audited commit: `cb01d5e` (v1.6.4), 2026-12-04.

The tool layer, approvals, memory and sandbox isolation mostly work. Two things do not work on the reference platform after following the README: the code sandbox (#94) and the kanban command (#95). **No language model was run in this audit**, because Ollama had no models installed. Every language-model result below is an earlier recorded one.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| Every row points to a test or command | Baseline table below | Read the table | Each row has a test, command, issue or source | PASS |
| Failures become issues | #94 to #104 and #106, plus two private advisories | `gh issue list --search "Found by the baseline audit"` | 12 issues | PASS |

## Environment

- RTX 3050 6 GB laptop GPU, Windows 11, Python 3.13.5, Ollama 0.40.21 with no models, Docker 29.9.2.
- Commands ran with an empty `ISAAC_HOME`, an empty user home, no `.env` and no API keys.
- Optional features ran in a separate clean environment with the extras installed.

## Baseline

| Status | Meaning |
|---|---|
| REAL MODEL | Run with a real model |
| RUN | Run for real in this audit; needs no model |
| MOCKS | Covered by tests that fake the model or the external service |
| EXISTS | Code is present; no test or run covers it |
| BROKEN | Does not do what is advertised |

### Agent and models

| Capability | Status | Evidence |
|---|---|---|
| Autonomous agent (`isaac agent`) | REAL MODEL, recorded earlier | GAIA L1 8/53 with `nemotron-3-nano:4b`, `CHANGELOG.md` 1.3.2; `tests/test_agents` |
| Tool-call reliability | REAL MODEL, recorded earlier | `docs/MODELS.md`: 0% malformed on two local models |
| Golden suite | REAL MODEL, recorded earlier | `README.md`: 31/33 with `qwen3-coder:480b-cloud`. A cloud model, so it says nothing about S5 |
| Default model on 6 GB | BROKEN | `qwen3.6` runs mostly on the CPU at 5–7 tokens/s (#100) |
| Error when the model is missing | BROKEN | `isaac agent "Say hi"` (#99) |
| Cognitive graph (plan, synthesise, reflect) | MOCKS | `tests/test_graph.py`, `tests/test_nodes` |
| Explorer node | EXISTS | `src/isaac/nodes/explorer.py` |
| Replay and time travel | BROKEN | `graph.compile()` has no checkpointer (#103) |
| Specialist team | MOCKS | `tests/test_specialists`; `isaac specialists` |
| Provider selection, never automatic for text | MOCKS | `tests/test_llm/test_local_default.py` |
| Model presets | RUN | `isaac models recommend` picks `nemotron-3-nano:4b` |
| Routing by modality and complexity | EXISTS | `src/isaac/llm/multimodal_router.py`; `tests/test_llm/test_router.py` covers the older router |
| ARC solver | RUN | `isaac eval <arc-agi-1/evaluation> --format arc`: 2/400 in 192 s, same as published |

### Tools

| Capability | Status | Evidence |
|---|---|---|
| Files, shell, web search | RUN | Called each tool directly; `tests/test_host_tools.py` |
| Browser | RUN | Opened a public page in Chromium. `docs/CAPABILITIES.md` says it uses CDP; it uses Playwright |
| Email, CalDAV | MOCKS | `tests/test_tools/test_email.py`, `tests/test_tools/test_calendar.py` |
| Desktop control | MOCKS | `tests/test_tools/test_desktop.py`, `tests/test_agents/test_computer_agent.py` |
| MCP server | RUN | `isaac mcp-serve` lists 9 tools |
| MCP client | BROKEN | The client connects, but nothing loads it (#96) |
| Z3 prover | RUN | `isaac prove '["x > 2", "x < 4"]' --vars '{"x":"Int"}'` |
| PDF text extraction | RUN | `isaac extract <file>.pdf` |

### Voice and vision

| Capability | Status | Evidence |
|---|---|---|
| Speech to text | BROKEN | `isaac transcribe <file>.wav` fails on a fresh install (#104). With `av` 16.1.0, Whisper `base` transcribed a Portuguese sentence exactly |
| Text to speech, offline | RUN | `isaac speak "..." --engine pyttsx3 --out <file>.wav` |
| Text to speech, Edge | MOCKS | `tests/test_multimodal/test_tts.py`. A remote service |
| Voice extra on Windows | BROKEN | `pip install webrtcvad` (#97) |
| Voice conversation | EXISTS | `src/isaac/interfaces/voice_repl.py` |
| Image questions | MOCKS | `tests/test_multimodal/test_vision.py` |
| Speech and images stay local | BROKEN | Reported privately to the Engineering Lead |

### Memory and background work

| Capability | Status | Evidence |
|---|---|---|
| Memory layers | RUN | `tests/test_memory`, `tests/test_long_term_memory.py`, on real SQLite and ChromaDB |
| Memory without internet on first use | BROKEN | Downloads an 83 MB model (#102) |
| Goals, reminders | RUN | `isaac goal set --text x`, `isaac remind add "x @ in 2h"` |
| Cron | MOCKS | `tests/test_cron_engine.py`; `isaac cron list` |
| Kanban command | BROKEN | `isaac kanban list` (#95) |
| Kanban tools for the agent | RUN | Created a task; `tests/test_background/test_kanban.py` |
| Kanban dispatcher | BROKEN | Nothing starts it (#95) |
| Skill promotion gate | REAL MODEL, recorded earlier | `evals/results/skill_gate.json`: 6 of 8 promotions rest on `import`. No test covers the gate (T05, #78) |
| Self-improvement | REAL MODEL, recorded earlier | `evals/results/ablation_1.5.0.json`: flat, p = 0.53, with a cloud model |

### Safety

| Capability | Status | Evidence |
|---|---|---|
| Sandbox built on Windows | BROKEN | `tests/test_sandbox/test_live_isolation.py` fails on the README image (#94) |
| Sandbox isolation, once it starts | RUN | The same test passes with LF line endings. A 60 s task was killed at 30 s |
| Approval of high-risk tools in the agent loop | MOCKS | `tests/test_agents/test_agent_loop.py`. Other execution paths belong to T06 (#79) |
| File access limits | RUN | Reads outside the workspace were refused |
| Blocking destructive shell commands | MOCKS | `tests/test_host_tools.py`, `tests/test_security/test_constitution.py` |
| Prompt-injection guard | MOCKS | `tests/test_nodes/test_guard.py`. Real attack success rate belongs to T07 (#80) |
| Audit log | BROKEN | `isaac audit --verify` detects an edited entry. One gap reported privately |
| Capability tokens | RUN | `isaac tokens issue --tool github`; `tests/test_security/test_capabilities.py` |

### Interfaces and installation

| Capability | Status | Evidence |
|---|---|---|
| Web UI | RUN | `isaac ui --no-open` answers `/` and `/api/status` |
| Windows desktop app | MOCKS | `tests/test_interfaces/test_desktop_app.py`, `tests/test_windows_packaging.py` |
| Telegram, Discord | MOCKS | `tests/test_interfaces/test_gateway_base.py` |
| OpenAI-compatible API proxy | MOCKS | `tests/test_interfaces/test_api_proxy.py`. No command starts it |
| Personas, profiles | RUN | `isaac persona examples`, `isaac profile list` |
| Data directory setting | BROKEN | REPL history and the calendar file ignore `ISAAC_HOME` (#106) |
| Core install | RUN | `pip install .` in a clean environment took 613 s, downloads included |
| `isaac doctor` install hints | BROKEN | They name another project's package (#98) |

## Gates

| Command | Output | Status |
|---|---|---|
| `ruff check`, `ruff format --check` with CI's paths | Clean | PASS |
| `mypy src/isaac scripts/doctor_smoke.py scripts/validate_release_tag.py --ignore-missing-imports` | No issues in 224 files | PASS |
| `pytest tests/` before this branch's new test | 1303 passed, 6 skipped | PASS |
| The four tests skipped for missing packages, with extras installed | All passed | PASS |
| Test suite leaves user data alone and runs offline | Writes to `ISAAC_HOME` and downloads models (#101) | FAIL |

## NOT_RUN

| What | Why |
|---|---|
| Any language or vision model | Ollama had none installed |
| UI sandbox image | Not built; its entrypoint has the same line-ending problem (#94) |
| Real desktop control and screen capture | Would act on and record the user's desktop |
| Real email, calendar, Telegram, Discord, GitHub | The spec forbids real accounts in tests |
| Linux | No Linux machine in this audit; CI runs the suite on Ubuntu |
