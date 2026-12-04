# T03: Local personal-agent suite

Issue #76. Branch: `feat/T03-local-personal-agent-suite` (rebased onto `main` @ `eca5ac2`, v1.6.4), 2026-12-04.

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
| At least 60 tasks across files, email, calendar, web, code, scheduling, and multi-step in a fake, reproducible environment with deterministic checkers on final state | `evals/personal_agent_v1/{dev,test}.jsonl` (70 tasks), `evals/personal_agent_v1/web_corpus.json`, `src/isaac/eval/personal_world.py`, `src/isaac/eval/checkers.py` (17 final-state checkers, multi-recipient RFC 5322 parsing), `src/isaac/eval/personal_runner.py` | `pytest tests/test_eval/test_personal_suite.py -v` | `15 passed in 44.23s` (`70` tasks, `0/70` no-op floor, sibling `world_state` inaccessible, per-task `ISAAC_HOME` isolates user goals, single-use `zero_unapproved_writes` catches bypasses & replays, comma/semicolon recipient smuggling rejected by approver & checkers, token counts recorded) | PASS |
| Dev/test split frozen with a hash | `evals/personal_agent_v1/manifest.json` + `load_personal_suite(..., verify_hash=True)` | `pytest tests/test_eval/test_personal_suite.py -k "hash or tampered" -v` | `2 passed` (exact SHA-256 match, zero dev/test ID overlap, tampered copy rejected with `ValueError`) | PASS |
| Runs offline (TCP, UDP, DNS, and `asyncio` IP connections blocked; untrusted code isolated in Docker) | `OfflineNetworkGuard` blocks external TCP, UDP (`sendto`), DNS (`getaddrinfo`), external `send`/`sendall`, and `asyncio` `create_connection` / `create_datagram_endpoint` / `sock_connect` / `sock_sendto` (including Windows `BaseProactorEventLoop`); `python_assert` executes strictly in Docker `CodeExecutor` (never on host; returns `NOT_RUN` when Docker is absent) | `pytest tests/test_eval/test_personal_suite.py -k "network_guard or python_assert" -v` | `4 passed` (TCP/UDP/DNS + `asyncio.open_connection("93.184.215.14", 80)` + `loop.sock_connect` all blocked & counted; malicious host-escape file never executed when Docker missing; Docker `CodeExecutor` mounting verified) | PASS |
| 3 or more repetitions | `run_personal_suite(..., repetitions=3)` recording per-`(task_id, rep)` `status` (`PASS`/`FAIL`/`NOT_RUN`), excluding `NOT_RUN` from `overall_pass_rate` / `by_repetition` / `by_category` / `by_task`, duration, prompt/completion tokens, hardware, model, quantization, and `EvalStore` persistence | `pytest tests/test_eval/test_personal_suite.py::test_oracle_passes_all_70_tasks_across_3_repetitions_offline -v` | `1 passed` with Docker 29.9.2 (`isaac-sandbox:latest`): **`210/210` runs `PASS`** (`174/174` non-Docker + **`36/36` real Docker `python_assert` runs** across reps `0, 1, 2`; `0` `NOT_RUN`; `0` outbound bytes; `210` `EvalStore` rows) | PASS |

## Quality gates

| Gate | Command | Output | Status |
|---|---|---|---|
| Ruff lint | `ruff check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` | `All checks passed!` (exit 0) | PASS |
| Ruff format | `ruff format --check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` | `349 files already formatted` (exit 0) | PASS |
| Forbidden terms | `python scripts/forbidden_terms.py` | `No forbidden terms found.` (exit 0) | PASS |
| Mypy (eval package) | `mypy --follow-imports=skip src/isaac/eval/personal_world.py src/isaac/eval/personal_runner.py src/isaac/eval/checkers.py src/isaac/eval/__init__.py --ignore-missing-imports` | `Success: no issues found in 4 source files` (exit 0) | PASS |
| Eval test suite (with live Docker) | `pytest tests/test_eval/ -q` | `97 passed, 1 warning in 78.53s` (exit 0) | PASS |
| Live Docker `python_assert` oracle (12 tasks × 3 reps) | `pytest tests/test_eval/test_personal_suite.py -v` with Docker 29.9.2 + `isaac-sandbox:latest` | `36/36` Docker `python_assert` runs `PASS` (`210/210` total oracle runs `PASS`, `0` `NOT_RUN`, `0` outbound bytes) | PASS |
| Live local-model run (S5 / S6) | Paired ISAAC vs minimal ReAct run on `nemotron-3-nano:4b` | Deferred to T04 (#77) so dev/test split remains untouched prior to pre-registered measurement | NOT_RUN (deferred to T04) |

## Environment

- Windows 11, Python 3.13.5, `pytest` 8.4.2, Docker 29.9.2 (`isaac-sandbox:latest`), completely offline (`allow_loopback=True` for Windows `asyncio` self-pipe; all external TCP/UDP/DNS/`asyncio` IP connections blocked).
