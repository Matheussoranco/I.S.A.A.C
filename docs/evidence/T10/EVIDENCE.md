# T10: Reconstructible audit

Issue #83. Branch `feat/T10-reconstructible-audit`, base `main` @ `f01b328`, 2026-12-06.

Environment: Fedora Linux, Python 3.13.18, pytest 8.4.2, no API keys, no GPU/Ollama calls.

## Deliverables

- `src/isaac/security/audit.py`:
  - Structured action audit schema (`action_v1`) via `AuditLog.record_action()` and `record_action()`: records `task_id`, `run_id`, `path`, `tool`, `effect`, `risk`, full secret-redacted `arguments`, canonical SHA-256 `approval_digest`, `approval` (`required`, `granted`, `actor`, `reason`), `outcome` (`success | error | denied | blocked`), `result_summary`, `result_sha256`, and `duration_ms`.
  - Context propagation (`audit_task_context`, `current_audit_task_id`) so nested runs (cron -> connector / agent, parent agent -> specialist) group cleanly under one `task_id`.
  - Tail-truncation and log-wipe detection (`AuditLog.verify_integrity()` + `AuditLog.verify_chain()`): maintains atomic monotonic `checkpoint.json` (`entry_count`, `last_hash`), legacy `prev_hash` sidecar, and optional external `ISAAC_AUDIT_ANCHOR_PATH`. Refuses to append to a truncated or corrupt log.
  - Per-task reconstruction and human-readable replay: `reconstruct_actions()`, `list_tasks()`, `replay_task()`, and `format_task_replay()`.
  - Profile/home-aware `get_audit_log()` singleton (re-scopes automatically when `ISAAC_HOME` or `ISAAC_AUDIT_DIR` changes).
- Execution path wiring (S4 = 100% of externally effective actions reconstructible):
  - `src/isaac/agents/agent_loop.py`: `AgentLoop._exec_tool()` records every denied, blocked, errored, and succeeded tool call with T06's `effect` and `ActionRequest.digest`; `_arun_turn()` binds `audit_task_context(run_id)` and sets `AgentRunResult.run_id`.
  - `src/isaac/agents/computer_agent.py`: `ComputerAgentRunner.run()` binds `audit_task_context` and records approved/denied/executed `computer_batch` calls.
  - `src/isaac/nodes/computer_use.py`: `computer_use_node()` records denied and executed side-effecting `UIAction` calls bound to `state["session_id"]`.
  - `src/isaac/background/cron_engine.py`: `_execute_task()` binds `audit_task_context(f"cron:{task.id}")` and records `cron:pre_run_script`, unapproved blocks, and constitution blocks; connector and agent jobs inherit the same `cron:<id>` task ID.
  - `src/isaac/skills/connectors/registry.py`: `run_connector()` records full untruncated secret-redacted arguments, token actor, and outcomes in `AuditLog` (while preserving legacy `connector_audit.log`).
- CLI (`src/isaac/cli/legacy.py`): `isaac audit --verify`, `isaac audit --tasks`, `isaac audit --task <id>` (human-readable replay), and `--json`.
- Threat model (`docs/THREAT_MODEL.md`): moved `T-21` and `T-22` to `Mitigated`.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| S4 met: 100% of externally effective actions reconstructible across AgentLoop, cron, computer use, and connectors (with secret redaction) | `record_action` + `audit_task_context` wired across all paths | `PYTHONPATH=src pytest tests/test_security/test_reconstructible_audit.py -k "test_s4_" -v` | `3 passed` — 100% of externally effective actions across AgentLoop (human/token/denied/blocked), cron (pre-run script + connector + blocked), ComputerAgentRunner, and `computer_use_node` reconstructed with exact args, approver, digest, and outcome; 0 secrets in plaintext | PASS |
| Tampering detected (in-place edit, middle delete, reorder, incomplete tail, tail truncation, log wipe) | `AuditLog.verify_integrity()` + `checkpoint.json` + `prev_hash` + `ISAAC_AUDIT_ANCHOR_PATH` | `PYTHONPATH=src pytest tests/test_security/test_reconstructible_audit.py tests/test_security/test_audit.py -k "verify or tamper or truncat or incomplete" -v` | `7 passed` — edits, deletions, reorders, incomplete tails, tail truncation, and wipes all fail verification and block further appends | PASS |
| Human-readable per-task replay | `AuditLog.replay_task()`, `format_task_replay()`, `isaac audit --task <id>` | `PYTHONPATH=src pytest tests/test_security/test_reconstructible_audit.py -k test_cli_audit -v` | `1 passed` — CLI verifies valid chain, lists tasks, renders full human-readable timeline, and exits 1 with `BROKEN` / `TAMPERED` after tail truncation | PASS |
| Threat model links & counts valid | `docs/THREAT_MODEL.md` (`T-21`, `T-22` -> `Mitigated`) | `PYTHONPATH=src pytest tests/test_threat_model.py -v` | `66 passed` | PASS |
| Windows reference machine verification | N/A | N/A | Linux CI/local verified; Windows wheel check runs in GitHub Actions | NOT_RUN |

## Honest limits & security boundaries

- **Local same-privilege attacker on local disk:** `checkpoint.json` and `prev_hash` detect naive truncation or wiping of `audit.jsonl` (and catch accidental or partial edits). An attacker who has write permission to both `audit.jsonl` *and* the audit directory can rewrite both files unless `ISAAC_AUDIT_ANCHOR_PATH` is pointed at separate/remote/append-only storage.
- **Read-only vs externally effective:** `AgentLoop` audits read calls as well (for full task timeline visibility), while `TaskReplay.externally_effective_count` tracks every `reversible` and `irreversible` action specifically for S4.

## Quality gates

Run on final commit of `feat/T10-reconstructible-audit` (see PR description for full outputs).
