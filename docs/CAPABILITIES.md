# Core Capabilities

I.S.A.A.C. is designed as a modular, local-first framework where capabilities are decoupled from the specific LLM driving the loop. For the full per-capability verification status (working, mock-tested, or currently broken), see `docs/evidence/T00/EVIDENCE.md` and [LIMITATIONS.md](../LIMITATIONS.md).

## 1. Multi-modal (Vision / Voice)
- **Voice**: Speech-to-text via `faster-whisper` (`isaac transcribe`) and selectable TTS backends (`pyttsx3` offline, `edge-tts` remote service, OpenAI, ElevenLabs, Kokoro, Piper). Hands-free voice REPL code exists in `src/isaac/interfaces/voice_repl.py`. Note: `isaac[voice]` currently fails to build `webrtcvad` on Windows without a C++ compiler (#97), and fresh-install STT has a PyAV/faster-whisper compatibility issue (#104).
- **Vision**: VLM integration via Ollama (e.g., `llava:7b`) and optional cloud providers (`isaac vision`), plus desktop screen capture tools (`computer_view`, `computer_describe`, `computer_control`) with human approval on vision disclosure and input actions.

## 2. Model Context Protocol (MCP)
- **MCP Server**: `isaac mcp-serve` exposes 9 I.S.A.A.C. tools over JSON-RPC 2.0 stdio transport (protocol `2024-11-05`) for external MCP clients such as Claude Code.
- **MCP Client**: Client and config-loading modules exist in `src/isaac/mcp/client.py` and `src/isaac/mcp/integration.py`, but they are not yet wired into the agent startup loop (#96). There is no third-party Plugin SDK yet.

## 3. Kanban / Cron Background Engine
- **Kanban Store & Agent Tools**: SQLite-backed task board and agent tools (`kanban_show`, `kanban_create`, `kanban_complete`, `kanban_block`, `kanban_heartbeat`, `kanban_comment`, `kanban_link`). Known baseline defect: the `isaac kanban` CLI command currently fails with a circular import, and nothing starts the dispatcher automatically (#95).
- **Cron & Heartbeat Scheduler**: Cron engine (`src/isaac/background/cron_engine.py`, `isaac cron`) with approval-required unattended tasks, plus a heartbeat scheduler (`src/isaac/scheduler/heartbeat.py`) and standing goals/reminders (`isaac goal`, `isaac remind`).

## 4. Browser Automation (Playwright)
Using **Playwright** (`src/isaac/tools/browser.py`, supporting Chromium, Firefox, and WebKit), I.S.A.A.C. drives a real browser with:
- **Interaction & Extraction**: `navigate`, `click`, `type`, `extract`, `screenshot`, and `pdf` actions.
- **Isolation & Safety**: Ephemeral per-session browser profiles, blocked service workers and WebSockets, disabled downloads, and SSRF protection blocking private/loopback IP addresses.

## 5. OpenAI-Compatible Provider & API Proxy Module
- **LLM Provider (`openai_compat`)**: `src/isaac/llm/` includes an `openai_compat` provider that connects I.S.A.A.C. to any server implementing the OpenAI Chat Completions API (such as vLLM, LM Studio, or LiteLLM) alongside `ollama`, `llamacpp`, `openai`, and `anthropic`.
- **API Proxy Server Module**: `src/isaac/interfaces/api_proxy.py` implements a FastAPI OpenAI-compatible proxy app, covered by unit tests, but no CLI command currently starts it.

## 6. Profile-based Configuration
Configuration is managed through isolated profiles under `~/.isaac/profiles/<name>/` (or `$ISAAC_HOME/profiles/<name>/`) via `isaac profile` and `isaac config`. Settings live in `config.yaml` and credentials stay separated in `.env` / OS keyring. Note: some legacy paths still ignore `ISAAC_HOME` (#106).
