# T08: Egress control and network ledger

Issue #81. Branch `feat/T08-egress-control-ledger`, merged `main` @ `2e6c8fb`, 2026-12-06.

Environment: Fedora Linux (kernel 7.3.6), Python 3.13.18, pytest 8.4.2, no API keys, no GPU/Ollama calls.

## Deliverables

- `src/isaac/security/egress.py`:
  - `EgressPolicy`: `offline_mode`, `default_deny`, `allowlist` (exact host, `*.domain` wildcard, IP/CIDR), exact loopback allowance (`localhost` or literal loopback IP only — `*.localhost` is rejected), strict ASCII `bytes` host decoding (invalid encodings fail closed with `invalid_host_encoding`).
  - `NetworkLedger`: append-only JSONL under `ISAAC_HOME / "network_ledger.jsonl"` (override via `ISAAC_EGRESS_LEDGER_PATH` / `egress_ledger_path`) with surface/decision filtering and explicit byte accounting (`byte_accounting`: `measured` for socket/proxy transfers, `estimated` for preflight payload estimates, `none` for decision-only entries; summary exposes `measured_bytes_sent`, `estimated_bytes_sent`, and `accounting_note`).
  - `EgressGuard` + `activate_runtime_egress_guard()`: process-wide socket/DNS/asyncio runtime enforcement activated at CLI (`__main__.py`, `cli/legacy.py`), web (`interfaces/web_app.py`), desktop (`interfaces/desktop_app.py`), Telegram gateway (`interfaces/telegram_gateway.py`), MCP server (`mcp/server.py`), cron daemon (`background/cron_engine.py`), and agent loop (`agents/agent_loop.py`) entry points whenever the policy restricts egress — blocking unwired clients (`smtplib`, `imaplib`, cloud SDKs, raw sockets) before any bytes leave the host.
  - `EgressProxyServer`: live loopback HTTP (with full `Content-Length` body forwarding) and HTTPS `CONNECT` proxy enforcing `EgressPolicy` for child subprocesses, returning `403 Forbidden` (0 upstream bytes) on blocked destinations and recording wire-measured forwarded bytes on allowed destinations.
  - `prepare_subprocess_egress()` / `managed_subprocess_egress()` / `subprocess_isolation_status()`: wraps offline subprocesses in Linux `unshare -rn` whenever the host kernel permits (regardless of `allow_loopback`), and otherwise honestly reports `cooperative:` isolation (proxy env stripping/routing + fail-closed `sitecustomize.py` with stdlib-only socket/DNS fallback when `isaac` is not importable).
- Settings (`src/isaac/config/settings.py`): `egress_offline_mode`, `egress_default_deny`, `egress_allowlist`, `egress_ledger_path`.
- Surface wiring:
  - Browser (`src/isaac/tools/browser.py`): navigation + Playwright route guard + blocked WebSocket logging.
  - MCP (`src/isaac/mcp/client.py`): SSE URL egress check + stdio subprocess egress hardening.
  - TTS (`src/isaac/multimodal/voice/tts.py`): `EdgeTTSProvider` (`speech.platform.bing.com`), `OpenAIProvider`, and `ElevenLabsProvider` egress checks and estimated payload logging.
  - Web fetch / search (`src/isaac/skills/connectors/web_fetch.py`, `src/isaac/tools/search.py`): egress check and ledger logging.
  - Cron subprocesses (`src/isaac/background/cron_engine.py`): `managed_subprocess_egress` around `_run_script` executing the wrapped `cmd` with `shell=False`.
- User-visible CLI (`src/isaac/cli/network.py`, registered in `src/isaac/cli/legacy.py`): `isaac network status` (including `subprocess_isolation` status and `measured` vs `estimated` bytes) and `isaac network ledger`.
- Threat model (`docs/THREAT_MODEL.md`): `T-14` stays `Partial` until OS-level subprocess egress isolation exists on Windows and hosts without Linux user namespaces (tracked in `#134`).

## Acceptance criteria

S1 (`0` unauthorized outbound bytes in offline/allowlisted mode) is verified directly against real listening OS TCP/UDP/HTTP servers and real process entry points — not by reading ledger byte counters.

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| Allowlist, offline mode, strict bytes decoding, and exact loopback matching | `EgressPolicy`, `normalize_host`, `is_loopback_host` in `src/isaac/security/egress.py` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k "test_policy or test_normalize_host" -v` | `2 passed` — invalid bytes (`b"loc\xffalhost"`) fail closed; `evil.localhost` is not loopback | PASS |
| S1 verified at system/network level (real TCP, UDP, asyncio sockets) | `EgressGuard` against real listening `_CountingTCPServer` / `_CountingUDPServer` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k test_s1_real_tcp_udp -v` | `1 passed` — `0` connections and `0` bytes received on unauthorized real sockets; allowlisted connection succeeds and logs `byte_accounting="measured"` | PASS |
| Process-wide runtime activation blocks unwired clients (e.g. `smtplib`) | `activate_runtime_egress_guard()` wired in CLI/web/desktop/gateway/MCP/cron/agent entry points | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k test_runtime_entry_point_blocks_unwired_smtp_client_in_offline_mode -v` | `1 passed` — CLI entry point installs guard automatically; unwired `smtplib.SMTP` raises `EgressBlockedError` with `0` connections and `0` bytes on real TCP server | PASS |
| S1 verified for real child subprocesses, full-body HTTP/CONNECT proxy, fail-closed `sitecustomize`, `unshare -rn` wrapping, and `cron_engine._run_script` | `managed_subprocess_egress`, `EgressProxyServer`, `_SITECUSTOMIZE_BODY`, `cron_engine._run_script` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k "real_subprocess or real_egress_proxy or sitecustomize or netns_wrapping" -v` | `6 passed` — `0` requests / `0` bytes reached real servers when blocked (`403 Forbidden` / `EgressBlockedError` / `PermissionError` without `isaac` on `PYTHONPATH`); 64 KiB POST forwarded byte-for-byte with `measured_bytes_sent >= 65536`; `unshare -rn` wraps offline even with `allow_loopback=True`; `_run_script` uses `shell=False` | PASS |
| Browser, MCP, TTS (`edge-tts` + cloud), and web fetch/search covered | Wired in `browser.py`, `mcp/client.py`, `tts.py`, `web_fetch.py`, `search.py` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k "browser or tts or mcp or web_fetch" -v` | `4 passed` | PASS |
| User-visible network traffic ledger & subprocess isolation status | `isaac network status` and `isaac network ledger` | `PYTHONPATH=src pytest tests/test_security/test_egress_control.py -k test_cli_network -v` | `1 passed` — reports `subprocess_isolation`, `measured_bytes_sent`, `estimated_bytes_sent`, `accounting_note` | PASS |
| Live Linux `unshare -rn` kernel execution & Windows OS-level subprocess isolation | `supports_linux_netns_isolation()` in `egress.py`; follow-up `#134` | `unshare -rn true` | `ENOSYS` inside sandboxed container environment; wrapping logic unit-tested via monkeypatch; Windows/non-netns hosts honestly report `cooperative` isolation (`#134`) | NOT_RUN |

## Quality gates

Run on final commit of `feat/T08-egress-control-ledger` (see PR #132 comment for exact outputs).
