# T10: Reconstructible audit

Issue #83. Branch `feat/T10-reconstructible-audit`, merged `main` @ `2e567d3`, 2026-12-06.

Environment: Fedora Linux, Python 3.13.18, pytest 8.4.2, no API keys, no GPU/Ollama calls.

## Deliverables

- `src/isaac/security/audit.py`:
  - Structured action audit schema (`action_v1`) via `AuditLog.record_action()`, `record_action_intent()` (fail-closed pre-execution intent), and `record_action()` (post-execution outcome / read calls): records `task_id`, `run_id`, `path`, `tool`, `effect`, `risk`, full secret-redacted `arguments`, canonical SHA-256 `approval_digest`, `approval` (`required`, `granted`, `actor`, `reason`), `outcome` (`intent | success | error | denied | blocked`), `result_summary`, `result_sha256`, and `duration_ms`.
  - Context propagation (`audit_task_context`, `current_audit_task_id`) so nested runs (cron -> connector / agent, parent agent -> specialist) group cleanly under one `task_id`.
  - Crash-safe tail-truncation and log-wipe detection (`AuditLog.verify_integrity()` + `AuditLog.verify_chain()`): maintains atomic monotonic `checkpoint.json` (`entry_count`, `last_hash`), legacy `prev_hash` sidecar (fallback only when no checkpoint exists), and optional external `ISAAC_AUDIT_ANCHOR_PATH`. Recovers and re-anchors cleanly when a crash occurs after `audit.jsonl` fsync and before anchor updates, while flagging any real tail truncation, anchor mismatch, or wipe and refusing further appends.
  - Per-task reconstruction and human-readable replay: `reconstruct_actions()`, `list_tasks()`, `replay_task()`, and `format_task_replay()`.
  - Profile/home-aware `get_audit_log()` singleton (re-scopes automatically when `ISAAC_HOME` or `ISAAC_AUDIT_DIR` changes).
- Fail-closed execution-path wiring (S4 = 100% of externally effective actions reconstructible):
  - `src/isaac/agents/agent_loop.py`: writes fail-closed `record_action_intent()` before executing any `REVERSIBLE` / `IRREVERSIBLE` tool (blocks execution if audit fails), plus post-execution/denied/blocked records.
  - `src/isaac/agents/computer_agent.py`: fail-closed `record_action_intent()` before executing any actionable `computer_batch`.
  - `src/isaac/nodes/computer_use.py`: fail-closed `record_action_intent()` before executing any side-effecting `UIAction`.
  - `src/isaac/background/cron_engine.py`: binds `audit_task_context(f"cron:{task.id}")` and writes fail-closed `record_action_intent()` before running `pre_run_script`.
  - `src/isaac/skills/connectors/registry.py`: writes fail-closed `record_action_intent()` before running non-read connectors, preserves T09 secret scrubbing (`scrub_obj`/`scrub`), and keeps legacy `connector_audit.log`.
- CLI (`src/isaac/cli/legacy.py`): `isaac audit --verify`, `isaac audit --tasks`, `isaac audit --task <id>` (human-readable replay), and `--json`.
- Threat model (`docs/THREAT_MODEL.md`): moved `T-21` (with explicit local-disk / `ISAAC_AUDIT_ANCHOR_PATH` caveat) and `T-22` to `Mitigated`.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| S4 met: 100% of externally effective actions reconstructible across AgentLoop, cron, computer use, and connectors (with secret redaction & fail-closed pre-execution intent) | `record_action_intent` + `record_action` + `audit_task_context` across all 5 paths | `PYTHONPATH=src pytest tests/test_security/test_reconstructible_audit.py -k "test_s4_" -v` | `4 passed` — 100% reconstructible across all paths, 0 secrets in plaintext, and corrupt/locked audit log blocks execution across AgentLoop, connector, cron script, ComputerAgentRunner, and `computer_use_node` | PASS |
| Tampering detected (in-place edit, middle delete, reorder, incomplete tail, tail truncation, log wipe) AND crash-safe anchor recovery | `AuditLog.verify_integrity()` + `_scan_verified_hashes()` + `checkpoint.json` / `prev_hash` / `ISAAC_AUDIT_ANCHOR_PATH` | `PYTHONPATH=src pytest tests/test_security/test_reconstructible_audit.py tests/test_security/test_audit.py -k "verify or tamper or truncat or incomplete or crash" -v` | `8 passed` — crash windows A & B recover and re-anchor cleanly; all edits, deletions, reorders, incomplete tails, tail truncation, and wipes fail verification and block further appends | PASS |
| Human-readable per-task replay | `AuditLog.replay_task()`, `format_task_replay()`, `isaac audit --task <id>` | `PYTHONPATH=src pytest tests/test_security/test_reconstructible_audit.py -k test_cli_audit -v` | `1 passed` — CLI verifies valid chain, lists tasks, renders full human-readable timeline, and exits 1 with `BROKEN` / `TAMPERED` after tail truncation | PASS |
| Threat model links & counts valid | `docs/THREAT_MODEL.md` (`T-21`, `T-22` -> `Mitigated`) | `PYTHONPATH=src pytest tests/test_threat_model.py -v` | `66 passed` | PASS |
| Windows reference machine verification | N/A | N/A | Linux CI/local verified; Windows wheel check runs in GitHub Actions | NOT_RUN |

## Honest limits & security boundaries

- **Local same-privilege attacker on local disk:** `checkpoint.json` and `prev_hash` detect naive truncation or wiping of `audit.jsonl` (and catch accidental or partial edits). An attacker who has write permission to both `audit.jsonl` *and* the audit directory can rewrite both files unless `ISAAC_AUDIT_ANCHOR_PATH` is pointed at separate/remote/append-only storage.
- **Read-only vs externally effective:** `READ` calls stay best-effort audited; `REVERSIBLE` and `IRREVERSIBLE` actions require the pre-execution `intent` record to succeed or the call is blocked.

## Quality gates

Run on final commit of `feat/T10-reconstructible-audit` (see PR #137 comment for exact outputs).
