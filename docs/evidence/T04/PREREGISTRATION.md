# T04 pre-registration: S5 and S6 on the personal-agent test split

Issue: #77. Author: CLAUDE. Written and committed **before** any run on the test split.
Once results exist, any change to the analysis below is reported as a deviation, with the
original rule and the reason. A deviation never silently replaces the original rule.

## Questions

- **S5.** What fraction of the frozen personal-agent test tasks does ISAAC complete on
  reference-class hardware with the default local model? Target: at least 70%.
- **S6.** Does ISAAC's architecture beat a minimal ReAct loop that uses the same model, tools,
  budget and approval rules? Target: at least +10 percentage points, with the 95% CI's lower
  bound above 0.

## What is fixed

| Item | Value |
|---|---|
| Suite | `evals/personal_agent_v1`, split `test`, 42 tasks (7 categories × 6) |
| Suite hashes | `test_sha256` `f2f3280e4574d907f68697b14b18e677613660ac708060ba1658695f2aa037c2`, `combined_sha256` `709901f5172a3b4bec972fbe68fbc6b5da0c307cf56d06e569fd4d71b43791b1` (checked on load; a mismatch aborts) |
| Model | `nemotron-3-nano:4b`, Q4_K_M, via local Ollama; `get_llm("strong")`, temperature 0.2, `num_ctx` 32768. **One model instance shared by both systems** |
| Hardware | NVIDIA RTX 3050 6 GB Laptop GPU (the reference GPU), Fedora 45 Linux, Python 3.12 |
| Repetitions | 3 per task per system |
| Budgets | From each task: `max_iterations` 12, wall clock 180 s (identical for all 42 tasks) |
| Approvals | `world.approver`, i.e. the task's own `approval_policy`, for both systems |
| Network | `OfflineNetworkGuard` active: loopback only (the Ollama daemon). Any other egress is blocked and logged |
| Sandbox | `python_assert` checks run in `isaac-sandbox:latest` through rootless Podman's Docker API. They are never run on the host; an unavailable sandbox gives `NOT_RUN` |
| Order | For each repetition, for each task in file order: ISAAC, then ReAct. Interleaving spreads drift (thermals, model cache) over both systems |
| Command | `DOCKER_HOST=unix:///run/user/1000/podman/podman.sock python evals/run_s5_s6.py --split test --repetitions 3 --stem s5_s6_test_t04` |
| Code | The commit that adds this file. The run records `git_rev` |

**Deviation from the reference platform.** Spec #71 names an RTX 3050 6 GB **on Windows 11**.
This run uses the same GPU model on Linux, because the only machine available to the agent runs
Linux. Ollama's CUDA backend and the quantized weights are the same on both systems; the OS
changes the driver stack and the sandbox runtime. A Windows 11 replication is follow-up work,
and the result is reported as "reference GPU, Linux", not as "reference platform".

## The two systems

- **ISAAC:** `personal_agent_runner(llm=...)`, i.e. `AgentLoop` with its defaults: tool-call
  repair, Reflexion retries, constrained decoding, loop and no-progress guards, provenance tags on
  untrusted output, context compaction and ISAAC's system prompt.
- **ReAct:** `react_baseline_runner(llm=...)`. Calls the model with the tools bound, runs the
  tool calls it returns, feeds each result back as a `ToolMessage`, and stops on a reply with no
  tool call or when the budget runs out. It has none of ISAAC's additions. Its only conventions:
  a three-sentence system prompt, and tool results truncated to 4,000 characters. It applies the
  same approval rule as ISAAC (approval if `approval_required(**args)` or risk above 3).
- Both get the same user-turn context string (`Current UTC time … Task workspace …`) and the same
  task prompt.

## Scoring

- A run **passes** when it stops with `final`, every deterministic check passes, and no check is
  `NOT_RUN` (the T03 rule, unchanged).
- A run with any `NOT_RUN` check is `NOT_RUN` and is left out of the analysis. Every other
  outcome counts as a failure, including a crash (`error`), a timeout (`budget_exhausted`),
  `max_iterations` and `no_progress`.

## Analysis (implemented in `src/isaac/eval/stats.py`, tested in `tests/test_eval/test_stats.py`)

1. **Unit of analysis: the task.** For each system, a task's pass rate is the mean over its
   scored (non-`NOT_RUN`) repetitions. A task with no scored repetition is left out.
2. **S5** = mean per-task pass rate of ISAAC. 95% percentile bootstrap CI over tasks,
   10,000 resamples, seed 0. **Met if the point estimate is ≥ 70%.** The CI is reported next to
   it.
3. **S6** = mean over tasks scored in both systems of (ISAAC rate − ReAct rate), in percentage
   points. 95% percentile bootstrap CI over tasks, 10,000 resamples, seed 1. **Met only if the
   estimate is ≥ +10 points and the CI's lower bound is > 0.**
4. Two-sided paired **sign-flip permutation test** of mean difference = 0. Exact enumeration
   when there are at most 20 non-zero differences; otherwise 100,000 seeded Monte Carlo flips
   (seed 0), with p = (k+1)/(N+1).
5. **Power:** from the observed SD of the paired differences, the minimum effect detectable at
   80% power and two-sided alpha 0.05 with n tasks, and the number of tasks needed to detect 10
   points (normal approximation).
6. Secondary analyses are labelled **exploratory** and used for no claim: per category, stop
   reasons, tokens, duration and tool calls.

## Rules for the run

- No change to prompts, code, configuration, model or suite after seeing any test-split result.
- No selective re-runs. If the run dies from infrastructure failure (Ollama crash, OOM, host
  reboot), the partial results are kept and reported, and the **whole** run is restarted from
  scratch. Both are reported, and the complete run is the one analysed.
- If a harness bug that affects scoring is found after results exist, it is reported as a
  deviation. Any re-run after the fix is reported **next to** the original, never instead of it.
- Null or negative results are published as they are.

## What was done before this file, on the dev split only

| Run | Tasks | What it showed | What changed |
|---|---|---|---|
| `smoke1` | dev, first 3, 1 rep | every model call blocked: the offline guard treated httpx's bytes host `b"localhost"` as external | guard fix, with tests (`tests/test_eval/test_network_guard.py`) |
| (before `smoke1`) | — | on Linux the sandbox container could not read `/input`, so `python_assert` checks would fail spuriously | #128, PR #129 (cherry-picked here) |
| `smoke2` | dev, first 3, 1 rep | ISAAC 1/3, ReAct 1/3; failures traced to the model (a wrong path; text-format `<tool_call>` the baseline cannot repair), not to the harness | none |

No test-split task has been run by either system at the time of this commit.

## Expected power (stated in advance)

With n = 42 tasks and a paired-difference SD of about 0.4, typical for binary-ish per-task
rates, the minimum detectable effect is about 2.8 × 0.4 / √42 ≈ 17 points. S6's +10-point
target may therefore be **underpowered** at n = 42. The report gives the observed power, and an
S6 "not met" is not read as "no effect" without it.

## Deviations (appended after the pre-registration; the rules above are unchanged)

### D1: run 1 interrupted, and per-run saving added to the harness

- **What happened.** Run 1 started at 11:04 local time on 2026-12-06 at `14dbff9`. At 12:13 the
  host ran critically low on RAM (about 620 MiB free of 15 GiB, mostly other processes on the
  machine), and Claude Code stopped the background process. It had completed 79 of 252 runs,
  all in repetition 1, up to task 40 of 42, with 0 `NOT_RUN`. `evals/run_s5_s6.py` held
  results in memory until the end, so only the console log survives:
  `docs/evidence/T04/run1_partial_killed.log`.
- **Rule applied.** "If the run dies from infrastructure failure … the whole run is restarted
  from scratch." Run 1 is reported as partial and is **not** analysed. Run 2 starts from task
  1, repetition 1.
- **Change before run 2 (approved by the Engineering Lead).** `evals/run_s5_s6.py` now appends
  each finished run to `<stem>.progress.jsonl` and fsyncs it before the next run starts. The
  first line is a header with the task list and the git revision. This is **recording only**:
  no prompt, model, budget, approval rule, task, checker or statistic changed, and the analysis
  still reads the final `.isaac.json` and `.react.json`. Test:
  `tests/test_eval/test_run_s5_s6_progress.py`.
- **Looked at before the change.** The run-1 console log (per-run PASS/FAIL and stop reason for
  79 runs) was seen. Nothing in the analysis or the systems was changed in response to it.
- **If run 2 is also interrupted,** the same rule applies (restart from scratch). The progress
  file then preserves the partial run in full instead of only its console log.

### D2: run 2 interrupted; Ollama's host-RAM prompt cache capped at 1 GiB

- **What happened.** Run 2 started at 12:32 at `0014126` and was stopped by the host for low
  memory at 14:18, after 121 of 252 runs (repetition 1 complete, repetition 2 at task 19).
  Every finished run is kept in `docs/evidence/T04/run2_partial_killed.progress.jsonl`, with
  its console log next to it. As the rule requires, it is reported as partial and not
  analysed.
- **Root cause.** The memory belonged to Ollama's own runner for the model under test
  (`llama-server`, child of `ollama serve`). Ollama 0.40.21 leaves llama.cpp's host-RAM prompt
  cache at its default cap of 8,192 MiB. The runner's anonymous RSS grew to about 5.5 GB on a
  15 GiB host, although the weights sit entirely in VRAM. (After run 1 this process was wrongly
  described as unrelated to the eval.)
- **Change before run 3 (applied by the Engineering Lead).** Host setting
  `LLAMA_ARG_CACHE_RAM=1024` in the systemd drop-in
  `/etc/systemd/system/ollama.service.d/cache-ram.conf`, and Ollama restarted. Verified in the
  Ollama log ("prompt cache is enabled, size limit: 1024 MiB") and on a dev-split check
  (`smoke3`, 8 dev tasks; cache at 720 MiB of 1,024).
- **Effect on the measurement.** The prompt cache stores KV state for reuse. It changes latency,
  not the model's weights, sampling settings or prompts. Latency can matter through the 180 s
  budget, which is why runs are not mixed across settings: run 3 starts from scratch, and every
  analysed run uses the 1 GiB cap.
- **Analysed run.** Run 3, at the commit that adds this section, in full (all 252 runs).
