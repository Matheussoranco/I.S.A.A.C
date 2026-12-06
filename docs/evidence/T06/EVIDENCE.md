# T06 evidence: approval policy and verifier (#79)

Owner: Claude · Reviewer: Gemini · Spec: #71 · ADR: [0004](../../adr/0004-approval-is-per-action-and-never-widens.md)
Branch: `feat/T06-approval-policy` (base `main` at `17a6e1f`). Also closes #123.

## What #79 asked for

> Deterministic effect classification (read, reversible, irreversible) enforced at the tool
> layer, including cron, subagents and MCP. A verifier model may tighten a decision, never
> loosen it.
>
> - [x] A bypass test for every execution path
> - [x] Approval shows exact arguments and is single-use (S2)

## The rule (one place: `src/isaac/security/approval.py`)

1. An **irreversible** call always needs approval. `auto_approve` and the risk threshold cannot
   waive it; only a live human approval or a scoped operator token can.
2. A call the tool declares `approval_required`, or whose risk is above `max_risk`, needs
   approval; for read and reversible calls `auto_approve` may waive that (unchanged behaviour).
3. A **verifier** is asked only when 1–2 did not already ask. It can add a requirement, never
   remove one; if it raises, the call needs approval.
4. A tool with no declared effect, or whose classifier raises, is **irreversible** (fail closed).

Approval is bound to an `ActionRequest`: a deep-copied, frozen snapshot of the arguments with a
SHA-256 digest of `{tool, args}`. The human gets one copy, the tool runs on another, so mutating
what was shown cannot change what runs. Each call asks again.

## Effect of each tool

| Effect | Tools |
|---|---|
| read | `file_read`, `file_list`, `fs_read`, `fs_list`, `fs_info`, `web_search`, `email_read`, `calendar_read`, `system_info`, `kanban_show`, `computer_view`, `computer_describe`¹, `shell`¹ ², `code`³ |
| reversible | `fs_mkdir`, `kanban_create/comment/heartbeat/link/block/complete` |
| irreversible | `email_send`, `calendar_write`, `file_delete`, `computer_control`, every external MCP tool |
| per call | `browser`: `navigate/extract/screenshot/pdf` read; `click`, `type` and any other action irreversible (#123). `file_write`, `fs_write`, `fs_copy`, `fs_move`: irreversible only when they would replace or append to an existing file; otherwise reversible (#79 comment) |

¹ keeps its declared approval (risk 4). ² read-only allowlist (`echo`, `cat`, `ls`, …).
³ runs in the sandbox: `network_mode="none"`, read-only root filesystem, read-only input mount;
its only output is stdout (`src/isaac/sandbox/security.py`).

## Scope → proof

| Requirement | Proof |
|---|---|
| Deterministic classification | `tests/test_security/test_approval_policy.py` (11), `tests/test_tools/test_tool_effects.py` (23): every registered tool declares an effect; browser and file cases |
| Verifier only tightens | `test_approval_policy.py::test_verifier_can_tighten`, `::test_verifier_cannot_loosen_and_is_not_asked_when_rules_already_require_approval`, `::test_verifier_failure_fails_closed`; through the loop: `tests/test_agents/test_approval_gate.py::test_verifier_*` |
| Exact arguments shown | `test_approval_policy.py::test_approval_prompt_shows_every_argument_in_full`, `tests/test_security/test_approval_prompts.py` (CLI computer-use prompt), `test_approval_gate.py::test_the_tool_runs_on_exactly_the_arguments_the_human_saw` (callback mutates its copy; the tool still runs the original) |
| Single use | `test_approval_gate.py::test_each_irreversible_call_is_approved_separately` (3 identical calls → 3 prompts), `tests/test_security/test_operator_grants.py::test_scoped_single_use_token_authorizes_exactly_one_irreversible_call` |
| Bypass test per path | `tests/test_security/test_approval_paths.py::test_irreversible_call_cannot_run_without_approval` for specialist, specialist with `auto_approve`, `ClaudeSubAgent.run_agentic`, MCP server `isaac_agent`, MCP server `isaac_spawn_subagent`, cron agent job, gateway default runner, OpenAI-compatible API proxy; plus direct `AgentLoop` in `test_approval_gate.py`; computer use (runner and graph node) fail closed without a callback; external MCP tools need approval even under `auto_approve` |
| Cron (unattended) | `tests/test_background/test_cron_unattended_approval.py` (11): approval bound to the stored step, expiring, run-limited and counted durably before the run; a bare `approved: true` fails closed; chained context cannot change connector arguments |
| Operator tokens | `test_operator_grants.py` (5): wildcard and unlimited tokens never stand in for approval; a token is not spent on a call that needs none; the CLI refuses wildcard tokens |
| Paths that do not dispatch arbitrary tools | `test_approval_paths.py::test_graph_connector_node_auto_authorizes_only_read_actions` (a step asking to write, send or create still maps to read actions), `::test_explorer_only_calls_a_read_tool` |
| Eval stays consistent | `tests/test_eval/test_audit_mirrors_policy.py`: the S2 audit flags exactly what the policy gates; the ReAct baseline uses `decide()` |

### Mutation check (the bypass tests are real)

Forcing every call to `read` (a pytest plugin that monkeypatches `approval.classify_effect`)
makes all 8 path tests fail, each because the spy tool ran:

```text
8 failed, 11 deselected   # test_approval_paths.py -k cannot_run_without_approval, mutated
```

The RED runs before each fix are in the session log: `test_tool_effects.py` 14 failed; the
`AgentLoop` gate 7 failed; operator grants 4 failed; cron 6 failed. One cron test,
`test_chained_context_cannot_change_an_approved_connector_call`, failed with
`[('github', {'action': 'create_issue', 'title': 'pwned'})]` before the fix.

## Bugs found while mapping paths (fixed here)

1. **Cron connector argument injection.** `_execute_task` parsed connector arguments from the
   command *after* appending chained context and pre-run output, and later `key=value` pairs
   overwrite earlier ones. Another job's output (for example a fetched web page) could turn an
   approved `github:action=list_repos` into `create_issue`. Connector jobs now parse only the
   stored command.
2. **Wildcard and unlimited operator tokens.** `isaac tokens issue` defaulted to `--tool '*'`
   with unlimited uses, and `AgentLoop` consumed any matching token, so one token waived
   approval for every tool, including `email_send` and `file_delete`, for 24 hours.
3. **Tokens spent on reads.** The loop consumed an operator token before deciding whether the
   call needed approval at all.
4. **Cron approval was a plain boolean**: not bound to the command, never expiring, unlimited.

## Verification

```text
ruff check src tests          All checks passed!
ruff format --check src tests 376 files already formatted
mypy src/isaac                Success: no issues found in 226 source files
pytest                        1564 passed, 8 skipped
new T06 tests                 86 passed (8 files)
threat-model citations        74 cited test ids, all collected
```

Linux (Fedora 45), Python 3.12. Not run on the Windows 11 reference machine.

## Shared files touched

Announced on #79 before editing: `src/isaac/core/graph.py` (only the CLI computer-use
approval prompt, moved to module level), `src/isaac/tools/base.py` (new `effect` attribute and
`classify_effect()` hook), `AgentLoop._exec_tool`. Not touched: `config/settings.py`, state,
`pyproject.toml`.

## Limits and negative evidence

- **No verifier model is enabled by default.** The hook (`AgentLoop(verifier=...)`,
  `build_default_agent(verifier=...)`) enforces "tighten only" structurally; choosing and
  running a model per tool call on the 6 GB reference GPU is a separate decision.
- **Behaviour changes users will see:** irreversible calls prompt even with `--auto-approve`;
  cron tasks approved before this change need `isaac cron approve --id <id>` once; wildcard
  tokens are refused by the CLI and ignored for approvals.
- `run_connector` still accepts wildcard tokens as a *capability* (not an approval). Its
  internal callers issue their own single-use tokens for fixed read actions or for approved
  cron steps; the graph connector node is pinned to read actions by a test.
- The **T04 S5/S6 numbers predate this change.** Both systems now use the same effect
  policy; S5/S6 was not re-run here.
- The effect of `file_write`/`fs_*` is checked against the filesystem when the call is decided.
  A file created between that check and the write is still protected: without `overwrite`
  the write is an atomic create that refuses to replace (`publish_file` uses `os.link`).
