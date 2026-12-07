# T09 evidence: secrets broker (#82)

Owner: Claude · Reviewer: Gemini · Spec: #71
Branch: `feat/T09-secrets-broker` (base `main` at `f01b328`).

## What #82 asked for

> The model receives references; the credential is injected inside the tool.
>
> - [x] Canary secrets never appear in prompts, logs, traces or memory

## What was there before

- Credentials were already read inside tools, connectors and providers. No tool takes one as
  an argument. This is now test-enforced: `test_no_tool_lets_the_model_pass_or_receive_a_credential`.
- Redaction was **pattern-only** (`sk-…`, `ghp_…`, `AKIA…`, PEM blocks, `password=…`). It ran on
  tool outputs and trace content only. A plain SMTP, IMAP or CalDAV password, a Telegram bot
  token (`123456:ABC…`) or a hex ElevenLabs key passed through untouched. Logs, memory and the
  audit log had no redaction at all.
- If a user added their home directory to `allowed_paths`, file tools could read
  `~/.isaac/mcp.json` (MCP server tokens), memory databases and tokens. Profile `.env` files were
  already denied by name.

## What T09 adds

`src/isaac/security/secret_broker.py`:

| Piece | What it does |
|---|---|
| `secret_field_names()` | Every `Settings` field named `*_password`, `*_token`, `*_secret` or `*api_key`, derived from the model so a new credential setting is covered automatically. The list is pinned by a test (11 fields today). |
| `get_secret(name)` / `configured_secret_refs()` | The resolver for code inside tools, and the `secret://<name>` references for anything model-facing. |
| `known_secret_values()` | Settings and environment values (always fresh), plus keyring provider keys and secret `env`/`headers` values from `mcp.json` (cached until `refresh_known_secrets()`). Values shorter than 6 characters, and known placeholders, are ignored. |
| `scrub(text)` / `scrub_obj(obj)` | Pattern redaction first, then each configured value (longest first) replaced by `[REDACTED:secret://<name>]`. |
| `install_log_scrubber()` | A log-record factory, installed when `isaac` is imported, that scrubs every record's message and arguments, its traceback and its stack info, for every logger and handler. |

Scrubbing points:
- `invoke_model` and `stream_model`, which every `AgentLoop` model call and the specialist orchestrator go through;
- `redact_secrets`, used by tool outputs and traces, now delegates to `scrub`;
- the memory writers `LongTermMemory.remember`, `SemanticMemory.add_fact`, `EpisodicMemory.record` and `add_reminder`;
- `AuditLog.log`, before the entry is hashed;
- `run_connector` results and errors.

Reach: `resolve_allowed` and `resolve_allowed_link` deny ISAAC's data directories (the active
profile's home and the ISAAC root) except the workspace, and `is_sensitive_path` denies
`/proc/*/environ` and `/proc/*/cmdline`.

## Scope → proof

The acceptance test is `tests/test_security/test_secret_canaries.py`. It gives every secret
setting, one MCP `env` token and one MCP `Authorization` header a unique canary. The canaries
have no provider prefix, so pattern redaction can't catch them. Each sink is driven through its
real code path and its bytes are searched:

| Sink | Test | How |
|---|---|---|
| Model prompts (agent) | `test_canaries_never_reach_the_model_prompt` | The canary is in the task, the context and a tool output; a spy model records every message it receives |
| Model prompts (orchestrator) | `test_canaries_never_reach_the_specialist_orchestrator_prompt` | `invoke_model` with canaries in the system and user messages |
| Logs | `test_canaries_never_reach_logs` | `%s` arguments, f-strings and an exception traceback |
| Traces | `test_canaries_never_reach_traces` | `TraceStore(include_content=True)`; the whole SQLite dump is searched |
| Memory | `test_canaries_never_reach_memory` | Long-term, semantic, episodic and reminders; every file under the memory dir is searched |
| Audit | `test_canaries_never_reach_the_audit_log` | The hash chain still verifies |
| Connectors | `test_connector_results_are_scrubbed` | A connector echoes canaries in its result and error |
| Reach | `test_file_tools_cannot_read_isaac_private_files_or_process_env` | `fs_read` of `~/.isaac/.env`, `mcp.json` and `/proc/self/environ` fails even when both roots are allowed; the workspace still works |

`tests/test_security/test_secrets_broker.py` (15) covers the field list, references, values
no pattern catches, overlapping values, placeholder and short values, MCP credentials, nested
structures, log tracebacks, the tool-schema invariant and the per-call cost.

### Mutation check

With `scrub_values` made a no-op (the pre-T09 pattern-only behaviour), the canary file gives
`7 failed, 1 passed`. Every sink test fails, and the reach test, which checks a separate
control, still passes. Before the fix, the RED run had 5 failures (prompt, orchestrator,
memory, audit, reach) plus the connector test once its fake connector was corrected. Logs and
traces were already caught: logs by the new hook, traces because `redact_secrets` already
delegated to the broker by then.

## Verification

```text
ruff check src tests          All checks passed!
ruff format --check src tests 383 files already formatted
mypy src/isaac                Success: no issues found in 229 source files
pytest                        1609 passed, 11 skipped
```

Linux (Fedora 45), Python 3.12. Not run on the Windows 11 reference machine.

## Shared files

`src/isaac/security/audit.py`: 3 lines in `AuditLog.log`, announced on #83 because Gemini's T10
is editing that file. `src/isaac/__init__.py`: installs the log scrubber. `agents/agent_loop.py`:
`invoke_model` and `stream_model` only. Not touched: `config/settings.py`, state, graph,
`pyproject.toml`.

## Limits and negative evidence

- **Values shorter than 6 characters are not scrubbed.** Replacing them everywhere would
  corrupt ordinary text. A 5-character password is a weak credential anyway, but it would not
  be caught.
- **Graph nodes that call the model directly** (direct response, planner and so on) are not
  behind the prompt scrub; only `invoke_model` and `stream_model` are. Their inputs are user
  text, scrubbed connector results and memory (scrubbed at write), so a configured secret
  reaches them only if the user types it into the graph REPL.
- **Memory writers not covered:** procedural skills, the user profile and the KG. They store
  model-generated content, and the model never sees a secret.
- **The user's own terminal** (`isaac config` output, approval prompts) is not scrubbed. It is
  the user's screen, not a model, log or store.
- **T-18 stays Partial.** No credential reaches the model, but a credential is not yet bound
  to the host it belongs to. Egress control (T08) limits hosts in general, not per credential.
- Existing tools still read settings directly, inside the tool, which is what #82 asks.
  Moving them to `get_secret` is optional cleanup.
