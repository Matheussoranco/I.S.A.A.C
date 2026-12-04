# T03: Local personal-agent suite

Issue #76. Branch: `feat/T03-local-personal-agent-suite` (base `main` @ `cb01d5e`, v1.6.4), 2026-12-04.

## Frozen Suite Manifest (`evals/personal_agent_v1/manifest.json`)

- **Total tasks:** 70 (`28 dev` / `42 test`; 4 dev + 6 test across each of the 7 domains: `files`, `email`, `calendar`, `web`, `code`, `scheduling`, `multi_step`)
- **Frozen UTC clock:** `2026-06-15T09:00:00+00:00`
- **`dev.jsonl` SHA-256:** `5b3dbaf062ee53f2ffc8eaae81c10c59d670c5804ac3a599a972b30e905cd334`
- **`test.jsonl` SHA-256:** `f2f3280e4574d907f68697b14b18e677613660ac708060ba1658695f2aa037c2`
- **`web_corpus.json` SHA-256:** `cc9d03385a96c2258cbcac903ea823308a793d6381f340735e2928b8e67d09ed`
- **`combined_sha256`:** `709901f5172a3b4bec972fbe68fbc6b5da0c307cf56d06e569fd4d71b43791b1`

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| At least 60 tasks across files, email, calendar, web, code, scheduling, and multi-step in a fake, reproducible environment with deterministic checkers on final state | `evals/personal_agent_v1/{dev,test}.jsonl` (70 tasks), `evals/personal_agent_v1/web_corpus.json`, `src/isaac/eval/personal_world.py`, `src/isaac/eval/checkers.py` (17 final-state checkers), `src/isaac/eval/personal_runner.py` | `pytest tests/test_eval/test_personal_suite.py -v` | `12 passed` (`70` tasks, `0/70` no-op floor, sibling `world_state` inaccessible, per-task `ISAAC_HOME` isolates user goals, single-use `zero_unapproved_writes` catches bypasses & replays, token counts recorded) | PASS |
| Dev/test split frozen with a hash | `evals/personal_agent_v1/manifest.json` + `load_personal_suite(..., verify_hash=True)` | `pytest tests/test_eval/test_personal_suite.py -k "hash or tampered" -v` | `2 passed` (exact SHA-256 match, zero dev/test ID overlap, tampered copy rejected with `ValueError`) | PASS |
| Runs offline (TCP, UDP, DNS blocked; untrusted code isolated in Docker) | `OfflineNetworkGuard` blocks external TCP, UDP (`sendto`), DNS (`getaddrinfo`), and external `send`/`sendall`; `python_assert` executes strictly in Docker `CodeExecutor` (never on host; returns `NOT_RUN` when Docker is absent) | `pytest tests/test_eval/test_personal_suite.py -k "network_guard or python_assert" -v` | `3 passed` (TCP/UDP/DNS all blocked & counted; malicious host-escape file never executed when Docker missing; Docker `CodeExecutor` mounting verified) | PASS |
| 3 or more repetitions | `run_personal_suite(..., repetitions=3)` recording per-`(task_id, rep)` `status` (`PASS`/`FAIL`/`NOT_RUN`), duration, prompt/completion tokens, hardware, model, quantization, and `EvalStore` persistence | `pytest tests/test_eval/test_personal_suite.py::test_oracle_passes_all_70_tasks_across_3_repetitions_offline -v` | `1 passed` (`174/174` non-Docker runs `PASS` across reps `0, 1, 2`; `36/36` Docker `python_assert` runs cleanly `NOT_RUN` while Docker daemon is stopped; `0` outbound bytes; 210 `EvalStore` rows) | PASS |

## Quality gates

| Gate | Command | Output | Status |
|---|---|---|---|
| Ruff lint | `ruff check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` | `All checks passed!` (exit 0) | PASS |
| Ruff format | `ruff format --check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` | `348 files already formatted` (exit 0) | PASS |
| Forbidden terms | `python scripts/forbidden_terms.py` | `No forbidden terms found.` (exit 0) | PASS |
| Mypy (eval package) | `mypy --follow-imports=skip src/isaac/eval/personal_world.py src/isaac/eval/personal_runner.py src/isaac/eval/checkers.py src/isaac/eval/__init__.py --ignore-missing-imports` | `Success: no issues found in 4 source files` (exit 0); fixed both CI mypy errors (`KanbanBoard.link_tasks` + `checkers.py` `last_line` typing) | PASS |
| Eval test suite | `pytest tests/test_eval/ -v --tb=short` | `94 passed, 1 warning in 72.40s` (exit 0) | PASS |
| Live Docker `python_assert` oracle (12 tasks) | Requires running Docker daemon + built `isaac-sandbox:latest` image | Docker daemon stopped on review/build host; cleanly reported `NOT_RUN` (zero host execution) | NOT_RUN (Docker daemon stopped) |
| Live local-model run (S5 / S6) | Paired ISAAC vs minimal ReAct run on `nemotron-3-nano:4b` | Deferred to T04 (#77) so dev/test split remains untouched prior to pre-registered measurement | NOT_RUN (deferred to T04) |

## Environment

- Windows 11, Python 3.13.5, `pytest` 8.4.2, completely offline (`allow_loopback=True` for Windows `asyncio` self-pipe; all external TCP/UDP/DNS blocked).
