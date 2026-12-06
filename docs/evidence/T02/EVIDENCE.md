# T02: CONTEXT.md, ADRs and threat model

Issue #75. Branch `feat/T02-context-adrs-threat-model`, base `main` @ `c5c4aeb`, 2026-12-06.

Environment: Fedora Linux (kernel 7.3.6), Python 3.12, pytest 8.x, no API keys. Docker is running, but this user cannot open its socket (not in the `docker` group), so live-container tests skip.

## Deliverables

- `CONTEXT.md`: domain glossary (roles, work, control, places, information, models, evaluation), built from the names the code uses.
- `docs/adr/0001`–`0006`: local-first with no silent cloud fallback; reference hardware sets the default model; generated code only in the sandbox; approval per action and never widened; external content is data; suites frozen before measurement.
- `docs/THREAT_MODEL.md`: 8 assets, 6 attackers, 7 trust boundaries (with a diagram), 30 threats. 13 Mitigated, 8 Partial, 9 Open (after Gemini's review: T-16 moved to Partial, see #127).
- New issues: #123 (`browser` click and type run without approval), found while writing the model; #127 (voice falls back to OpenAI), found by Gemini in review.
- `tests/test_threat_model.py`: structural guard for the model.

## Acceptance criteria

| Criterion | Implementation | Command | Output | Status |
|---|---|---|---|---|
| Assets, attackers and trust boundaries defined | `docs/THREAT_MODEL.md` sections Assets (A1–A8), Attackers (X1–X6), Trust boundaries (B1–B7) | `pytest tests/test_threat_model.py -k "defined" -q` | 31 passed (every row uses only defined IDs) | PASS |
| Every threat linked to a test or issue | Evidence column of the threat table; Mitigated rows must cite a test, Partial and Open rows must cite an issue | `pytest tests/test_threat_model.py -q` | `66 passed` | PASS |
| Linked tests exist and pass | 65 unique test nodes cited | `pytest $(grep -oE '`tests/[A-Za-z0-9_/]+\.py::[A-Za-z0-9_:]+`' docs/THREAT_MODEL.md \| tr -d '`' \| sort -u) -q` | `69 passed, 2 skipped` (65 nodes; parametrized ones expand) | PASS |
| Guard catches rot | Renamed one cited test and stripped the issue from an Open row, then ran the guard | `pytest tests/test_threat_model.py -q` on the mutated file | `2 failed, 64 passed` (`test_linked_tests_exist`, `test_every_threat_links_to_a_test_or_issue[T-14]`); file restored afterwards | PASS |
| Live sandbox isolation (cited by T-12, T-24) | `tests/test_sandbox/test_live_isolation.py::test_documented_isolation`, `::test_documented_limits` | same as above | skipped: `PermissionError(13)` on `/var/run/docker.sock` | NOT_RUN |

The two live isolation tests passed on the T00 Windows run (`docs/evidence/T00/EVIDENCE.md`). They were not rerun here.

## Quality gates

See the handoff comment on #75 for the gate outputs of the final commit.
