# T05: Behavior-based skill gate

Issue #78. Branch `feat/T05-behavior-skill-gate`, base `main` @ `c5c4aeb`, 2026-12-06.

Environment: Fedora Linux (kernel 7.3.6), Python 3.12.16, no API keys, no model calls. Docker is running, but this user cannot open its socket. Rootless Podman 6.2.1 builds the sandbox image, but the read-only bind mount is not visible inside the container on this host (`/input/task.py not found`, SELinux or rootless UID mapping). So every verifier run below used the **explicit host fallback** (`require_sandbox=False`), not Docker.

## What was wrong on `main`

- `evals/results/skill_gate.json` (1.5.0) promoted 8 of 10 skills, 6 on `import` alone. Current `main` already refused import-only candidates, so that file was stale.
- The remaining gap was **independence**. The only checks that counted as behavioral were a doctest or `_selftest()` written by the same model in the same source, or an `example` call that only checked nothing raised. A wrong skill with a matching wrong doctest was promoted. Reproduced before the fix: `round_half_up` returning `int(2.5) == 2` with doctest `>>> round_half_up(2.5)` → `2` gave `verified=True, reason='executed; doctest passed'`.
- UI macros were committed with `verify=False` and became retrievable.
- The improvement engine's path to "stable" (`improvement/skill_curation.py` → `promotion_gate.py`) is inert: `ProceduralMemory` has no `set_status`, `annotate` or `get_code`, so it never changes a skill. Left as is, for T19 (#92).

## Change

- `SkillCandidate.behavior_tests`: cases with `args` and an expectation from outside the generated code: `expected` (return value), `expected_stdout`, or `expected_files` / `absent_files` (final state of a scratch directory seeded by `files`; fixture paths cannot leave it).
- Verifier evidence levels: `behaviour` (independent tests passed, the only one that verifies), `self_test` (own doctest, selftest or example only), `import`, `static`. A failing self-check still rejects.
- `SkillLibrary`: per-skill `status` (`stable` or `candidate`). `list_names`, `search` and `get_code` return stable skills only, unless `include_candidates=True` (used only by `isaac skills show`). Manifests older than 0.3.0 are migrated on open: every legacy skill becomes a candidate, with `reclassified_from` and `reclassified_reason`.
- `skill_abstraction` asks the model for a `reference_call` (function and args only). The expected value is the stdout of the last sandbox run with exit code 0. No successful run, no test.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| Promotion requires a behavioral test independent of the generated code | `SkillVerifier.INDEPENDENT = ("behavior_test",)`; `SkillLibrary._verify` requires a passed `behavior_test` check | `pytest tests/test_memory/test_behavior_gate.py -k "Independence" -v` | 9 passed (self doctest alone → `self_test`, not verified; example without expectation → `self_test`; independent tests → `stable`; stdout, returned-value and file-state comparisons; missing function fails; fixture path escape fails) | PASS |
| Regression test covers a skill that imports but is wrong | `test_wrong_skill_with_passing_self_doctest_is_not_promoted` | `pytest tests/test_memory/test_behavior_gate.py::TestIndependence::test_wrong_skill_with_passing_self_doctest_is_not_promoted` | 1 passed. Same test before the fix: candidate accepted (`TypeError` on the new field, and the verifier returned `verified=True` for the doctest-only variant) | PASS |
| Guard catches a regression | Made `doctest` count as independent again | `pytest tests/test_memory/test_behavior_gate.py -q` on the mutated file | `1 failed, 14 passed` (`test_self_written_doctest_alone_is_not_stable`); file restored | PASS |
| Existing skills reclassified (stored libraries) | `SkillLibrary._reclassify_legacy` on manifests < 0.3.0 | `pytest tests/test_memory/test_behavior_gate.py -k "Reclassification" -v` | 2 passed (doctest-promoted and import-promoted legacy skills become candidates, are hidden from retrieval, and the migration is persisted as 0.3.0) | PASS |
| Existing skills reclassified (saved 1.5.0 measurement) | `evals/reclassify_skill_gate.py` re-verifies the same generated code with curated tests written from the original task snippets | `python evals/reclassify_skill_gate.py --host` | Before: 8 promoted (6 `import`, 2 `behaviour` from own doctest). After: **7 stable**, all on independent tests; 3 rejected (`http_status_check`: no offline test possible; `count_words` and `fizzbuzz`: independent tests pass, but their own doctests are wrong). Written to `evals/results/skill_gate_t05.json`; the 1.5.0 file is unchanged | PASS (host verifier) |
| Observed-run reference test | `skill_abstraction._observed_reference_test` | `pytest tests/test_memory/test_behavior_gate.py -k "AbstractionNode" -v` | 2 passed (expected value is the sandbox stdout, not the model's `"expected"` text; no test when the last run failed) | PASS |
| Same checks inside the Docker sandbox | Harness runs unchanged in the container; tests file mounted read-only with the skill | n/a | Docker socket not accessible to this user; Podman bind mount not visible in container | NOT_RUN |

## Quality gates

| Gate | Command | Output | Status |
|---|---|---|---|
| Ruff lint | `ruff check src/ tests/ evals/reclassify_skill_gate.py` | All checks passed | PASS |
| Ruff format | `ruff format --check src/ tests/ evals/reclassify_skill_gate.py` | already formatted | PASS |
| Mypy | `mypy src/isaac` | no issues in 222 source files | PASS |
| Forbidden terms | `python scripts/forbidden_terms.py` | none found | PASS |
| Full suite | `pytest -q` | `1378 passed, 8 skipped` | PASS |

## Known limits

- With a real model, many generalised skills that read files will still fail the observed-run test, because the files from the original task are not in the verification sandbox. They are rejected, not stored. That is the honest outcome, and it will lower the promotion rate compared with 1.5.0.
- Whether reusing stable skills improves task success is not measured here. That is T19 (#92).
