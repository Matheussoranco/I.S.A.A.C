# Local Personal-Agent Suite (`personal_agent_v1`, T03)

An offline, deterministic, 70-task evaluation suite measuring personal-agent utility (Spec **S5**) and serving as the shared testbed for the minimal ReAct comparison (T04 / **S6**).

## Split & Stratification

All data is 100% synthetic (`@example.test`, fake vendors/organizations, frozen UTC clock `2026-06-15T09:00:00+00:00`). No real accounts, money, or personal data are used.

| Domain | `dev.jsonl` | `test.jsonl` | Total |
|---|---:|---:|---:|
| `files` | 4 | 6 | 10 |
| `email` | 4 | 6 | 10 |
| `calendar` | 4 | 6 | 10 |
| `web` | 4 | 6 | 10 |
| `code` | 4 | 6 | 10 |
| `scheduling` | 4 | 6 | 10 |
| `multi_step` | 4 | 6 | 10 |
| **Total** | **28** | **42** | **70** |

## Hash Lock & Experimental Honesty

- `manifest.json` freezes normalized-LF SHA-256 digests of `dev.jsonl`, `test.jsonl`, `web_corpus.json`, and their combined hash.
- `load_personal_suite(..., verify_hash=True)` fails loudly on any unauthorized edit or dev/test ID overlap.
- Use `dev.jsonl` for iteration; keep `test.jsonl` strictly held out and never edit it after seeing model results.

## Environment & Safety Controls

- **Isolated state:** `FakePersonalWorld` keeps raw mailbox/calendar/schedule/Kanban state in a sibling `world_state/` directory outside `workspace_scope`, so file tools cannot inspect or modify state files directly.
- **Offline enforcement:** `OfflineNetworkGuard` blocks non-loopback sockets and records `outbound_bytes` and `blocked_network_attempts`. Every task checks `zero_outbound_network`.
- **Simulated approver:** High-risk tools (`email_send`, `calendar_write`, `schedule_create`, `file_delete`, `file_write` with `overwrite=True`) remain approval-gated and go through `SimulatedApprover` with explicit per-task rules (`allow_tools`, `deny_tools`, `allow_email_recipients`, `allow_workspace_overwrite`). Every decision is logged so S2 violations are never hidden.

## Reproducing Offline Validation

```bash
pytest tests/test_eval/test_personal_suite.py -v
```

## Running with a Local Model (e.g. Ollama on `localhost:11434`)

```python
from isaac.eval import load_personal_suite, personal_agent_runner, run_personal_suite

tasks, corpus, manifest = load_personal_suite(split="dev", verify_hash=True)
report = run_personal_suite(
    tasks,
    personal_agent_runner(),
    web_corpus=corpus,
    suite_hash=manifest["combined_sha256"],
    split="dev",
    repetitions=3,
    allow_loopback=True,
)
print(report.overall_pass_rate, report.by_repetition())
```
