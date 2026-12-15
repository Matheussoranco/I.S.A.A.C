# T04 evidence: ReAct baseline and statistics (#77)

Owner: CLAUDE. Reviewer: GEMINI. Branch `feat/T04-react-baseline`. Analysed run: run 3 at
`5248760`, 2026-12-06 14:40–18:24 local time (UTC−3).

## Headline

| Target | Estimate | 95% CI | Target | Met |
|---|---|---|---|---|
| S5 ISAAC pass rate | **34.9%** | 23.0% – 47.6% | ≥ 70% | **no** |
| ReAct baseline pass rate | 27.8% | 17.5% – 38.9% | n/a | n/a |
| S6 ISAAC − ReAct | **+7.1 pts** | −1.6 – +15.9 pts | ≥ +10 pts, CI above 0 | **no** |

Two-sided sign-flip permutation p = 0.18 (n = 42 tasks). Power: SD of paired differences 0.299,
so the minimum detectable effect at 80% power and alpha 0.05 is 12.9 points; detecting 10
points would take about 71 tasks.

**Reading.** On the default local model, ISAAC completes about a third of the frozen
personal-agent test tasks, far below the 70% target. It scores 7 points above a minimal ReAct
loop with the same model, tools, budget and approvals. That difference is not significant, and
this run was too small to detect anything under about 13 points. S6 is **not met, and not
refuted**. This is a null result and is published as one.

Full report: [`evals/results/s5_s6_test_t04.md`](../../../evals/results/s5_s6_test_t04.md)
(per-task table included). Machine-readable: `evals/results/s5_s6_test_t04.json`. Every run:
`s5_s6_test_t04.isaac.json`, `s5_s6_test_t04.react.json` and `s5_s6_test_t04.progress.jsonl`.

## Scope to proof

| Requirement (#77, #71 DoD) | Proof |
|---|---|
| Minimal loop with the same model, tools and budget | `src/isaac/eval/react_baseline.py`: `world.build_tools(only=task.tools)`, the task's `max_iterations` and wall-clock budget, and the same `llm` instance as ISAAC (`evals/run_s5_s6.py` builds one model and passes it to both). The task context string is identical to `personal_agent_runner`'s. Tests: `tests/test_eval/test_react_baseline.py::test_same_tools_as_isaac_are_bound`, `::test_iteration_budget_stops_the_run` |
| Same approval rules | The same rule as `AgentLoop` (`approval_required(**args)` or risk > 3) through `world.approver`. Test: `::test_high_risk_call_goes_through_the_world_approver` (the denied email is not sent, and the model is told so) |
| Paired test | `isaac.eval.stats.paired_differences` and `sign_flip_pvalue` (exact up to 20 non-zero differences, seeded Monte Carlo above). Tests: `tests/test_eval/test_stats.py::test_paired_differences_use_only_shared_tasks_in_a_fixed_order`, `::test_sign_flip_exact_p_value`, `::test_sign_flip_large_n_uses_seeded_monte_carlo` |
| Bootstrap over tasks | `per_task_rates` (repetitions averaged per task, `NOT_RUN` excluded) and `bootstrap_mean_ci` (seeded percentile). Tests: `::test_per_task_rates_average_repetitions_and_skip_not_run`, `::test_bootstrap_ci_is_seeded_and_brackets_the_mean` |
| Power analysis | `power_analysis` (normal approximation). Test: `::test_power_analysis_matches_the_normal_approximation` |
| **One command produces the S5 and S6 report with CIs** | `python evals/run_s5_s6.py --split test --repetitions 3` writes JSON and Markdown. Test: `::test_one_command_recomputes_the_report_from_saved_runs`. Re-running `--from-results` on run 3 reproduces `s5_s6_test_t04.json` **byte for byte** |
| S6 needs the CI, not just the point estimate | `::test_s6_target_needs_ci_above_zero_not_just_the_point_estimate` |
| Runs of different suites or models are never compared | `::test_s5_s6_report_refuses_runs_of_different_suites_or_models` |
| Experimental honesty (#71) | Analysis pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) at `14dbff9`, pushed before any test-split run. Dev split only for debugging. Deviations D1 and D2 are appended there with their reasons. Partial runs 1 and 2 are kept and not analysed |
| Gates | `pytest` 1391 passed, 8 skipped; `ruff check`, `ruff format --check` and `mypy src/isaac` clean (at `0014126`; later commits change only docs and results) |

## Run integrity (run 3)

| Check | ISAAC | ReAct |
|---|---|---|
| Runs / scored / `NOT_RUN` | 126 / 126 / 0 | 126 / 126 / 0 |
| Outbound bytes, blocked network attempts (offline guard, S1) | 0, 0 | 0, 0 |
| Git revision recorded in every report | `5248760` | `5248760` |
| Suite hash checked on load | `709901f5…` | same |

`python_assert` checks (code category) ran in `isaac-sandbox:latest` through rootless Podman
and were never run on the host. Without the #128 fix (PR #129, cherry-picked here) they would
have failed spuriously on Linux.

## Harness defects found and fixed before measuring (dev split only)

1. **The offline guard blocked the local model.** httpx resolves hosts as bytes
   (`b"localhost"`), and `_is_loopback` treated every non-`str` host as external, so no
   real-model personal-suite run could reach Ollama. T03's suite had never been run against a
   live model on this path. Fix and test: `src/isaac/eval/personal_world.py`,
   `tests/test_eval/test_network_guard.py` (failed before the fix).
2. **The sandbox couldn't read `/input` on Linux** (0700 temp dir, no SELinux label). #128,
   PR #129.
3. **Results were held in memory until the end of the run.** Added per-run fsync to a progress
   file after run 1 was lost (D1). Test: `tests/test_eval/test_run_s5_s6_progress.py` (failed
   before the change).

## Interrupted runs (reported, not analysed)

| Run | Commit | Reached | Saved | Cause |
|---|---|---|---|---|
| 1 | `14dbff9` | 79/252 | console log archived in git (`0014126` / `archive/pre-p2-arc`) | host out of RAM |
| 2 | `0014126` | 121/252 | every run: `run2_partial_killed.progress.jsonl` (raw log archived in git `0014126`) | host out of RAM |
| 3 | `5248760` | **252/252** | analysed | — |

Root cause of both interruptions: Ollama's runner (`llama-server`) kept a host-RAM prompt cache
with llama.cpp's default 8,192 MiB cap, and it grew to about 5.5 GB on a 15 GiB host. The Lead
capped it with `LLAMA_ARG_CACHE_RAM=1024` before run 3 (D2). The cache affects latency only, and
no analysed run mixes settings.

## Exploratory (not used for any claim)

Per category, mean per-task pass rate:

| Category | ISAAC | ReAct | Diff |
|---|---|---|---|
| scheduling | 0.78 | 0.28 | +0.50 |
| code | 0.44 | 0.33 | +0.11 |
| multi_step | 0.28 | 0.22 | +0.06 |
| calendar | 0.39 | 0.39 | 0.00 |
| files | 0.17 | 0.17 | 0.00 |
| email | 0.39 | 0.44 | −0.06 |
| web | 0.00 | 0.11 | −0.11 |

- Paired tasks: ISAAC better on 9, ReAct better on 3, tied on 30. **20 of 42 tasks were never
  passed by either system** in any repetition.
- Stop reasons. ISAAC: `final` 79, `no_progress` 21, `output_limit` 18, `max_iterations` 6,
  `budget_exhausted` 2. ReAct: `final` 123, `max_iterations` 3. ISAAC ends 47 of its 126 runs
  (37%) through its own stop mechanisms. `output_limit` means Ollama returned
  `done_reason == "length"` with no tool call. ISAAC counts that as a failure, while ReAct hands
  the truncated text to the checker as its answer.
- Pass rate by repetition. ISAAC: 0.43, 0.31, 0.31. ReAct: 0.26, 0.36, 0.21.
- Median cost per run. ISAAC: 22,937 tokens, 4 tool calls, 27.4 s. ReAct: 14,504 tokens, 3 tool
  calls, 21.0 s.

These suggest where E2 work may pay off: ISAAC's early stops (`no_progress`, `output_limit`)
and the web and files categories. They are hypotheses for a new pre-registered run, not
findings.

## Limits of this evidence

- **Not the full reference platform.** The GPU is the reference RTX 3050 6 GB, but the OS is
  Linux, not Windows 11. A Windows 11 replication is still to do.
- **One model, one run of 3 repetitions.** The CIs cover task sampling, not variation across
  models or quantizations.
- **The power is limited.** n = 42 detects about 13 points. Either S6 conclusion would need more
  tasks or a larger effect.
- The dev split (28 tasks) was used only for smoke checks (`smoke1` to `smoke3`, at most 8 tasks
  each) and is not reported as a result.
