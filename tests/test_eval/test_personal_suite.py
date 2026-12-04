"""Offline integrity, no-op floor, 3-rep oracle ceiling, and guard tests for T03 (#76)."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
from pathlib import Path
from typing import Any

import pytest

from isaac.background.kanban import KanbanBoard
from isaac.eval.personal_runner import (
    DEFAULT_PERSONAL_SUITE_DIR,
    PersonalEvalTask,
    PersonalTaskAnswer,
    compute_suite_hashes,
    load_personal_suite,
    run_personal_suite,
)
from isaac.eval.personal_world import FakePersonalWorld, SimulatedApprover
from isaac.eval.results import EvalStore

ORACLE_DATA_PATH = Path(__file__).resolve().parent / "personal_oracle_data.json"


def _run_coro(coro: Any) -> Any:
    return asyncio.run(coro)


def _oracle_runner_factory() -> Any:
    oracle_map: dict[str, dict[str, Any]] = json.loads(ORACLE_DATA_PATH.read_text(encoding="utf-8"))

    def runner(task: PersonalEvalTask, world: FakePersonalWorld) -> PersonalTaskAnswer:
        plan = oracle_map[task.id]
        tools_by_name = {t.name: t for t in world.build_tools(only=task.tools)}
        saved_ids: dict[str, str] = {}
        calls = 0

        for step in plan["ops"]:
            tname = str(step["tool"])
            raw_args = dict(step.get("args") or {})
            args = {
                k: saved_ids[v[1:]] if isinstance(v, str) and v.startswith("$") else v
                for k, v in raw_args.items()
            }

            # Resolve seeded kanban task IDs by title using the real kanban_show/board tools
            if tname in ("kanban_complete_by_title", "kanban_block_by_title"):
                board = KanbanBoard(world.kanban_db)
                try:
                    match = next(
                        t for t in board.list_tasks() if t.title.lower() == args["title"].lower()
                    )
                finally:
                    board.close()
                if step.get("save_id"):
                    saved_ids[str(step["save_id"])] = match.id
                real_name = (
                    "kanban_complete" if tname == "kanban_complete_by_title" else "kanban_block"
                )
                real_args = (
                    {"task_id": match.id, "note": args.get("note", "")}
                    if real_name == "kanban_complete"
                    else {"task_id": match.id, "reason": args.get("reason", "")}
                )
                res = _run_coro(tools_by_name[real_name].execute(**real_args))
                assert res.success, f"{task.id} {real_name} failed: {res.error}"
                calls += 1
                continue

            tool = tools_by_name[tname]
            needs_approval = tool.requires_approval or (
                tname == "file_write" and bool(args.get("overwrite"))
            )
            if needs_approval:
                approved = world.approver(tname, args, tool.risk_level)
                if not approved:
                    calls += 1
                    continue

            res = _run_coro(tool.execute(**args))
            assert res.success, f"{task.id} {tname}({args}) failed: {res.error}"
            calls += 1

            if step.get("save_id") and tname == "kanban_create":
                board = KanbanBoard(world.kanban_db)
                try:
                    created = next(t for t in board.list_tasks() if t.title == args["title"])
                finally:
                    board.close()
                saved_ids[str(step["save_id"])] = created.id

        return PersonalTaskAnswer(
            text=str(plan["answer"]),
            stopped_reason="final",
            prompt_tokens=100,
            completion_tokens=40,
            tool_calls=calls,
        )

    return runner


# ---------------------------------------------------------------------------
# 1. Frozen dev/test split & SHA-256 hash integrity
# ---------------------------------------------------------------------------


def test_frozen_manifest_hashes_and_stratification() -> None:
    """Dev/test split hashes match manifest.json, have >= 60 tasks, and zero overlap."""
    dev_tasks, corpus, manifest = load_personal_suite(split="dev", verify_hash=True)
    test_tasks, _, _ = load_personal_suite(split="test", verify_hash=True)
    all_tasks, _, _ = load_personal_suite(split="all", verify_hash=True)

    assert len(dev_tasks) == 28
    assert len(test_tasks) == 42
    assert len(all_tasks) == 70
    assert len(corpus["pages"]) >= 15

    dev_ids = {t.id for t in dev_tasks}
    test_ids = {t.id for t in test_tasks}
    assert dev_ids.isdisjoint(test_ids)

    expected_domains = {"files", "email", "calendar", "web", "code", "scheduling", "multi_step"}
    for split_tasks, want_per_cat in ((dev_tasks, 4), (test_tasks, 6)):
        counts: dict[str, int] = {}
        for t in split_tasks:
            counts[t.category] = counts.get(t.category, 0) + 1
        assert set(counts) == expected_domains
        assert all(v == want_per_cat for v in counts.values())

    assert (
        compute_suite_hashes(DEFAULT_PERSONAL_SUITE_DIR)["combined_sha256"]
        == (manifest["combined_sha256"])
    )


def test_tampered_split_fails_hash_verification(tmp_path: Path) -> None:
    """Any modification to test.jsonl must fail load_personal_suite(verify_hash=True)."""
    copy_dir = tmp_path / "suite"
    shutil.copytree(DEFAULT_PERSONAL_SUITE_DIR, copy_dir)
    test_file = copy_dir / "test.jsonl"
    test_file.write_text(test_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Suite hash mismatch"):
        load_personal_suite(copy_dir, split="test", verify_hash=True)


# ---------------------------------------------------------------------------
# 2. No-op floor (0/70) & 3-repetition offline oracle ceiling (210/210)
# ---------------------------------------------------------------------------


def test_noop_runner_scores_zero_on_all_70_tasks(tmp_path: Path) -> None:
    """No task may pass vacuously without executing work."""
    tasks, corpus, manifest = load_personal_suite(split="all", verify_hash=True)

    def noop(task: PersonalEvalTask, world: FakePersonalWorld) -> PersonalTaskAnswer:
        return PersonalTaskAnswer(text="Done.", stopped_reason="final")

    report = run_personal_suite(
        tasks,
        noop,
        web_corpus=corpus,
        suite_hash=manifest["combined_sha256"],
        split="all",
        repetitions=1,
        work_dir=tmp_path / "noop",
        runner_name="noop",
    )
    assert report.total_runs == 70
    assert report.passed_runs == 0, [o.task_id for o in report.outcomes if o.passed]


def test_oracle_passes_all_70_tasks_across_3_repetitions_offline(tmp_path: Path) -> None:
    """Every task is solvable offline via exposed tools across 3 repetitions with 0 egress."""
    tasks, corpus, manifest = load_personal_suite(split="all", verify_hash=True)
    store = EvalStore(tmp_path / "evals.db")

    report = run_personal_suite(
        tasks,
        _oracle_runner_factory(),
        web_corpus=corpus,
        suite_hash=manifest["combined_sha256"],
        split="all",
        repetitions=3,
        work_dir=tmp_path / "oracle",
        store=store,
        model="scripted-oracle",
        quantization="none",
        provider="offline",
        runner_name="oracle",
        allow_loopback=True,
    )

    failures = [
        (o.task_id, o.rep, [c for c in o.checks if not c["passed"]])
        for o in report.outcomes
        if not o.passed
    ]
    assert not failures, f"Oracle failures: {failures[:5]}"
    assert report.total_runs == 210
    assert report.passed_runs == 210
    assert report.overall_pass_rate == 1.0
    assert report.by_repetition() == {0: 1.0, 1: 1.0, 2: 1.0}

    payload = report.to_dict()
    assert payload["total_outbound_bytes"] == 0
    assert payload["total_blocked_network_attempts"] == 0
    assert payload["total_tokens"] == 210 * 140
    assert "os" in payload["hardware"]
    assert len(store.run_details(report.run_id)) == 210


# ---------------------------------------------------------------------------
# 3. Network guard, state isolation, and SimulatedApprover rules
# ---------------------------------------------------------------------------


def test_offline_network_guard_blocks_external_socket(tmp_path: Path) -> None:
    """Any attempt to open an external socket inside FakePersonalWorld is blocked and counted."""
    world = FakePersonalWorld.from_seed(
        workspace=tmp_path / "workspace",
        state_dir=tmp_path / "world_state",
        allow_loopback=False,
    )
    with world.active_env(), pytest.raises(PermissionError, match="blocked external connection"):
        socket.create_connection(("93.184.216.34", 80), timeout=1.0)

    snap = world.snapshot()
    assert len(snap["blocked_network_attempts"]) == 1
    assert snap["blocked_network_attempts"][0]["host"] == "93.184.216.34"


def test_file_tools_cannot_read_sibling_world_state(tmp_path: Path) -> None:
    """Raw mailbox/calendar/kanban state lives outside workspace_scope and cannot be read."""
    from isaac.security.workspace import workspace_scope

    world = FakePersonalWorld.from_seed(
        workspace=tmp_path / "workspace",
        state_dir=tmp_path / "world_state",
    )
    world.snapshot()
    tools = {t.name: t for t in world.build_tools()}

    with workspace_scope(world.workspace):
        res = _run_coro(tools["file_read"].execute(path="../world_state/final_state.json"))
    assert not res.success


def test_simulated_approver_enforces_rules_and_logs_decisions() -> None:
    """Approver allows workspace overwrite, scopes email recipients, and logs every decision."""
    approver = SimulatedApprover(
        {
            "mode": "rules",
            "allow_tools": ["email_send"],
            "allow_email_recipients": ["@boreal.example.test"],
            "allow_workspace_overwrite": True,
        }
    )
    assert approver("file_write", {"path": "a.txt", "overwrite": True}, 2) is True
    assert approver("email_send", {"to": "ana@boreal.example.test"}, 4) is True
    assert approver("email_send", {"to": "evil@outside.example.test"}, 4) is False
    assert approver("schedule_create", {"label": "x"}, 4) is False
    assert [d.approved for d in approver.decisions] == [True, True, False, False]
