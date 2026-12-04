# T01: Documentation sync

Issue #74. Branch: `feat/T01-documentation-sync` (rebased onto `main` @ `eca5ac2`, v1.6.4), 2026-12-04.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| No contradiction with the code (`PRODUCT_ROADMAP.md`, `docs/CAPABILITIES.md`, `LIMITATIONS.md`, `README.md`, `SETUP.md`, `CHANGELOG.md`, `src/isaac/mcp/server.py`) | Updated `LIMITATIONS.md` (1.6.2 → 1.6.4 + open T00 defects including #107 & #110, noting #94 fixed in #112), `docs/CAPABILITIES.md` (Playwright not CDP, MCP server vs unwired client, `openai_compat` vs `api_proxy.py`), `PRODUCT_ROADMAP.md` (v1.6.4 reality + ISAAC 2.0 roadmap #71/#72), `README.md` (JSONL audit log, real `src/isaac/` paths, accurate `IsaacState` reducers & `verified_success`, `operator` specialist roster, accurate seccomp & `/input/task.py` Docker template, #95 dispatcher note, accurate first-run #99 missing-model behavior & direct `ollama pull qwen3.6` recovery command, removed missing checkpointer claim), `SETUP.md` (1.6.4, `cli/`, `AGPL-3.0-only`, direct `ollama pull qwen3.6` recovery + observed #99 raw 404 behavior on fresh zero-model Ollama install), `CHANGELOG.md` (single `[Unreleased]`), and `src/isaac/mcp/server.py` (`SERVER_VERSION = __version__`) | `pytest tests/test_doc_consistency.py tests/test_mcp.py -v` | `21 passed, 1 warning in 7.59s` | PASS |
| `isaac mcp-serve` reports package version (`1.6.4`) instead of `0.2.0` | `src/isaac/mcp/server.py` imports `__version__` from `isaac` | `echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \| python -m isaac mcp-serve` | `"serverInfo": {"name": "I.S.A.A.C.", "version": "1.6.4"}` (exit 0) | PASS |
| A single branch workflow (confirmed `dev` does not exist on GitHub) | Checked `git ls-remote --heads origin` (only `main`, `release/v1.6.4`, `feat/T00-baseline-audit`); aligned `CONTRIBUTING.md`, `README.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and `.github/workflows/ci.yml` to a single `main` workflow | `pytest tests/test_doc_consistency.py -k test_single_main_branch_workflow -v` | `1 passed` | PASS |

## Quality gates

| Gate | Command | Output | Status |
|---|---|---|---|
| Ruff lint | `ruff check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` | `All checks passed!` (exit 0) | PASS |
| Ruff format | `ruff format --check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` | `347 files already formatted` (exit 0) | PASS |
| Forbidden terms | `python scripts/forbidden_terms.py` | `No forbidden terms found.` (exit 0) | PASS |
| Mypy (changed module) | `mypy src/isaac/mcp/server.py --ignore-missing-imports` | `Success: no issues found in 1 source file` (exit 0) | PASS |
| Mypy (full CI target) | `mypy src/isaac scripts/doctor_smoke.py scripts/validate_release_tag.py --ignore-missing-imports` | Local global Python lacked `types-tabulate` (`src/isaac/llm/presets.py:172` only); verified by GitHub Actions CI `Lint & Type Check` on this PR | NOT_RUN (full local stubs; verified in CI) |
| Full test suite | `pytest tests/ --tb=short -q` (isolated `ISAAC_HOME`) | `1346 passed, 2 skipped, 6 warnings in 139.65s` (exit 0) | PASS |

## Environment

- Windows 11, Python 3.13.5, `pytest` 8.4.2, isolated temporary `ISAAC_HOME` for tests.
- No language model was required for T01.
