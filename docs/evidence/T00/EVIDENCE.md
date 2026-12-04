# T00: Baseline audit

Issue #73. Audited commit: `cb01d5e` (v1.6.4), 2026-12-04.

The tool layer, approvals, memory and sandbox isolation mostly work. Two things do not work on the reference platform after following the README: the code sandbox (#94) and the kanban command (#95). With a 4B model running fully on the 6 GB GPU, the agent passes 27 of 33 golden tasks.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| Every row points to a test or command | Baseline table below | Read the table | Each row has a test, a command or a recorded result | PASS |
| Failures become issues | #94 to #104, #106, #107 and #110, plus two private advisories | `gh issue list --search "Found by the baseline audit"` | 14 issues | PASS |

## Environment

- RTX 3050 6 GB laptop GPU, Windows 11, Python 3.13.5, Ollama 0.40.21, Docker 29.9.2.
- Language model: `nemotron-3-nano:4b`, Q4_K_M, NVIDIA Open Model License. Token counts were not recorded.
- Commands ran with an empty `ISAAC_HOME`, an empty user home, no `.env` and no API keys.
- Model runs used the branch of #109 at `ef2c87b`. At `cb01d5e`, ISAAC inherits Ollama's context size, which on this machine puts the model mostly on the CPU.
- `live_checks.py` below means `python docs/evidence/T00/live_checks.py`.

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
| Autonomous agent | REAL MODEL | `isaac agent "What is 17 * 23? Answer with the number only."` answers 391 |
| Golden suite | REAL MODEL | `isaac eval evals/golden_v1.jsonl`: 27/33. See "Model results" |
| Tool-call reliability | REAL MODEL | `isaac eval-toolcalls --model nemotron-3-nano:4b`: 20/20 correct, median 2.0 s |
| GAIA Level 1 | REAL MODEL, recorded earlier | `grep -n "8/53" CHANGELOG.md` |
| Default model on 6 GB | BROKEN | `qwen3.6` runs mostly on the CPU at 5–7 tokens/s: `grep -n "tok/s" CHANGELOG.md` (#100) |
| Error when the model is missing | BROKEN | `isaac agent "Say hi"` with no models installed (#99) |
| Stopping a run that takes too long | BROKEN | `isaac eval evals/golden_v1.jsonl --task code-004` (#107) |
| Cognitive graph | MOCKS | `tests/test_graph.py`, `tests/test_nodes` |
| Explorer node | EXISTS | `git grep -lE "nodes.explorer" -- tests` finds nothing |
| Replay and time travel | BROKEN | `git grep -n "\.compile()" -- src/isaac/core/graph.py` shows no checkpointer (#103) |
| Specialist team | REAL MODEL | `isaac eval evals/golden_v1.jsonl --task team-002` passes |
| Provider selection, never automatic for text | MOCKS | `tests/test_llm/test_local_default.py` |
| Model presets | RUN | `isaac models recommend` picks `nemotron-3-nano:4b` |
| Routing by modality and complexity | EXISTS | `git grep -l "multimodal_router" -- tests` finds nothing |
| ARC solver | RUN | `isaac eval <arc-agi-1/evaluation> --format arc`: 2/400 in 192 s, same as published |

### Tools

| Capability | Status | Evidence |
|---|---|---|
| Files and shell | RUN | `live_checks.py`; `tests/test_host_tools.py` |
| Web search | BROKEN | `live_checks.py`: results for 6 of 10 queries. Two earlier runs of the same queries: 4 of 10 each (#110) |
| Browser | RUN | `live_checks.py`; `tests/test_tools/test_browser.py` |
| Email, CalDAV | MOCKS | `tests/test_tools/test_email.py`, `tests/test_tools/test_calendar.py` |
| Desktop control | MOCKS | `tests/test_tools/test_desktop.py`, `tests/test_agents/test_computer_agent.py` |
| MCP server | RUN | `live_checks.py` lists 9 tools from `isaac mcp-serve` |
| MCP client | BROKEN | It connects (`live_checks.py`), but `git grep -n load_mcp_servers_from_config -- src` finds no caller (#96) |
| Connectors | RUN | `isaac connectors`; `tests/test_connectors.py` |
| Z3 prover | RUN | `isaac prove '["x > 2", "x < 4"]' --vars '{"x":"Int"}'` |
| PDF text extraction | RUN | `isaac extract <file>.pdf` |

### Voice and vision

| Capability | Status | Evidence |
|---|---|---|
| Speech to text | BROKEN | `isaac transcribe <file>.wav` fails on a fresh install (#104). With `av` 16.1.0, Whisper `base` transcribed a Portuguese sentence exactly |
| Text to speech, offline | RUN | `isaac speak "..." --engine pyttsx3 --out <file>.wav` |
| Text to speech, Edge | MOCKS | `tests/test_multimodal/test_tts.py`. A remote service |
| Voice extra on Windows | BROKEN | `pip install webrtcvad` (#97) |
| Voice conversation | EXISTS | `git grep -l "voice_repl" -- tests` finds nothing |
| Image questions | MOCKS | `tests/test_multimodal/test_vision.py` |
| Speech and images stay local | BROKEN | Reported privately to the Engineering Lead |

### Memory and background work

| Capability | Status | Evidence |
|---|---|---|
| Memory layers | RUN | `tests/test_memory`, `tests/test_long_term_memory.py`, on real SQLite and ChromaDB |
| Memory without internet on first use | BROKEN | `tests/test_mcp.py` downloads an 83 MB model on a clean machine (#102) |
| Goals, reminders | RUN | `isaac goal set --text x`, `isaac remind add "x @ in 2h"` |
| Cron | MOCKS | `tests/test_cron_engine.py` |
| Heartbeat scheduler | MOCKS | `tests/test_memory/test_product_memory.py` |
| Run traces | RUN | `isaac trace`; `tests/test_agents/test_trace.py` |
| Kanban command | BROKEN | `isaac kanban list` (#95) |
| Kanban tools for the agent | RUN | `live_checks.py`; `tests/test_background/test_kanban.py` |
| Kanban dispatcher | BROKEN | `git grep -nE "start_dispatcher\(" -- src`: only the kanban dashboard starts it, in the package that cannot be imported (#95) |
| Skill promotion gate | REAL MODEL, recorded earlier | `evals/results/skill_gate.json`: 6 of 8 promotions rest on `import`. `git grep -l promotion_gate -- tests` finds nothing (T05, #78) |
| Self-improvement | REAL MODEL, recorded earlier | `evals/results/ablation_1.5.0.json`: flat, p = 0.53, with a cloud model |

### Safety

| Capability | Status | Evidence |
|---|---|---|
| Sandbox built on Windows | BROKEN | `tests/test_sandbox/test_live_isolation.py` fails on the README image (#94) |
| Sandbox isolation, once it starts | RUN | `tests/test_sandbox/test_live_isolation.py` passes with LF line endings |
| Approval of high-risk tools in the agent loop | MOCKS | `tests/test_agents/test_agent_loop.py`. Other execution paths belong to T06 (#79) |
| File access limits | RUN | `live_checks.py` is refused existing files outside the allowed folders and a key file inside them; `tests/test_tools/test_file.py`, `tests/test_host_tools.py` |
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
| Personas, profiles, configuration | RUN | `isaac persona examples`, `isaac profile list`, `isaac config show` |
| Data directory setting | BROKEN | `git grep -nE "home\(\)|~/.isaac/history" -- src/isaac/interfaces/repl.py src/isaac/skills/connectors/calendar.py` (#106) |
| Core install | RUN | `pip install .` in a clean environment took 613 s, downloads included |
| `isaac doctor` install hints | BROKEN | `isaac doctor` names another project's package (#98) |

## Model results

| Failed golden task | Reason |
|---|---|
| `write-002`, `org-001`, `org-002` | The model asked to overwrite files, which needs human approval. An unattended run cannot give it |
| `code-003` | Edits an existing file, which also needs approval |
| `code-004` | Generated more than 39,000 tokens without finishing (#107) |
| `team-001` | Ran past the 300 s limit |

`code-004` blocked the model for the seven tasks after it. I stopped that run and ran those seven again one by one. The score counts their second result.

Approvals were not turned off, because the spec forbids weakening controls for a benchmark.

## Gates

| Command | Commit | Output | Status |
|---|---|---|---|
| `ruff check`, `ruff format --check` with CI's paths | `4d0dae4` | Clean | PASS |
| `mypy src/isaac scripts/doctor_smoke.py scripts/validate_release_tag.py --ignore-missing-imports` | `4d0dae4` | No issues in 224 files | PASS |
| `pytest tests/`, with Docker and a working sandbox image | `4d0dae4` | 1306 passed, 6 skipped. The 3 live sandbox tests ran | PASS |
| `pytest tests/` in CI | Each push | No sandbox image there, so the 3 live sandbox tests are skipped | PASS except live sandbox: NOT_RUN |
| The four tests skipped for missing packages, with extras installed | `cb01d5e` | All passed | PASS |
| Test suite leaves user data alone and runs offline | `cb01d5e` | Writes to `ISAAC_HOME` and downloads models (#101) | FAIL |

The commits after `4d0dae4` on this branch change only `docs/evidence/T00`.

## NOT_RUN

| What | Why |
|---|---|
| Vision model | None installed |
| UI sandbox image | Not built; its entrypoint has the same line-ending problem (#94) |
| Real desktop control and screen capture | Would act on and record the user's desktop |
| Real email, calendar, Telegram, Discord, GitHub | The spec forbids real accounts in tests |
| Linux | No Linux machine in this audit; CI runs the suite on Ubuntu |
