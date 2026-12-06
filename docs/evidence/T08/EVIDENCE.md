# T08: Egress control and network ledger

Issue #81. Branch `feat/T08-egress-control-ledger`, base `main` @ `e7ba879`, 2026-12-06.

Environment: Fedora Linux (kernel 7.3.6), Python 3.13.18, pytest 8.4.2, no API keys, no GPU/Ollama calls.

## Deliverables

- `src/isaac/security/egress.py`:
  - `EgressPolicy`: `offline_mode`, `default_deny`, `allowlist` (exact host, `*.domain` wildcard, IP/CIDR), loopback allowance, `str` + `bytes` host normalization (e.g. `b"localhost"`).
  - `NetworkLedger`: append-only JSONL under `ISAAC_HOME / "network_ledger.jsonl"` (override via `ISAAC_EGRESS_LEDGER_PATH` / `egress_ledger_path`) with surface/decision filtering and aggregate byte accounting (`total_bytes_sent`, `unauthorized_bytes_sent`).
  - `EgressGuard`: process-wide socket/DNS/asyncio runtime enforcement blocking unauthorized TCP, UDP, DNS, and asyncio transports before any bytes leave the host.
  - `EgressProxyServer`: live loopback HTTP and HTTPS `CONNECT` proxy enforcing `EgressPolicy` for child subprocesses, returning `403 Forbidden` (0 upstream bytes) on blocked destinations and recording exact forwarded bytes on allowed destinations.
  - `prepare_subprocess_egress()` / `managed_subprocess_egress()`: cross-platform subprocess hardening (proxy env stripping/routing, `sitecustomize.py` runtime socket guard for Python children, optional Linux `unshare -rn` network namespace when host kernel permits).
- Settings (`src/isaac/config/settings.py`): `egress_offline_mode`, `egress_default_deny`, `egress_allowlist`, `egress_ledger_path`.
- Surface wiring:
  - Browser (`src/isaac/tools/browser.py`): navigation + Playwright route guard + blocked WebSocket logging.
  - MCP (`src/isaac/mcp/client.py`): SSE URL egress check + stdio subprocess egress hardening.
  - TTS (`src/isaac/multimodal/voice/tts.py`): `EdgeTTSProvider` (`speech.platform.bing.com`), `OpenAIProvider`, and `ElevenLabsProvider` egress checks and byte accounting.
  - Web fetch / search (`src/isaac/skills/connectors/web_fetch.py`, `src/isaac/tools/search.py`): egress check and ledger logging.
  - Cron subprocesses (`src/isaac/background/cron_engine.py`): `managed_subprocess_egress` around `_run_script`.
- User-visible CLI (`src/isaac/cli/network.py`, registered in `src/isaac/cli/legacy.py`): `isaac network status` and `isaac network ledger`.
- Threat model (`docs/THREAT_MODEL.md`): moved `T-14` (and merged T05's `T-13`) to `Mitigated`.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| Allowlist, offline mode, and bytes-host matching | `EgressPolicy` in `src/isaac/security/egress.py` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k test_policy -v` | `1 passed` | PASS |
| S1 verified at system/network level (real TCP, UDP, asyncio sockets) | `EgressGuard` against real listening `_CountingTCPServer` / `_CountingUDPServer` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k test_s1_real_tcp_udp -v` | `1 passed` — `0` connections and `0` bytes received on unauthorized real sockets; allowlisted connection succeeds and records exact `bytes_sent` | PASS |
| S1 verified for real child subprocesses & loopback HTTP/CONNECT proxy | `managed_subprocess_egress` + `EgressProxyServer` + `sitecustomize.py` against real `_CountingHTTPServer` / `_CountingTCPServer` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k "real_subprocess or real_egress_proxy" -v` | `3 passed` — `0` requests / `0` bytes reached real servers when blocked (`403 Forbidden` / `EgressBlockedError`); allowlisted proxy & CONNECT tunnel succeed and log exact bytes | PASS |
| Browser, MCP, TTS (`edge-tts` + cloud), and web fetch/search covered | Wired in `browser.py`, `mcp/client.py`, `tts.py`, `web_fetch.py`, `search.py` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k "browser or tts or mcp or web_fetch" -v` | `4 passed` | PASS |
| User-visible network traffic ledger | `isaac network status` and `isaac network ledger` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k test_cli_network -v` | `1 passed` | PASS |
| Linux `unshare -rn` network namespace wrapper | `supports_linux_netns_isolation()` in `egress.py` | `unshare -rn true` | `ENOSYS` inside sandboxed container environment; falls back cleanly to proxy + `sitecustomize` enforcement | NOT_RUN |

## Quality gates

Run on final commit of `feat/T08-egress-control-ledger` (see PR description and handoff comment on #81 for full gate outputs).
