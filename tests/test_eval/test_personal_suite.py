"""Offline integrity, no-op floor, 3-rep oracle ceiling, and security tests for T03 (#76)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from isaac.background.goals import add_goal, due_goals_context
from isaac.background.kanban import KanbanBoard
from isaac.config.settings import clear_settings_cache, get_settings
from isaac.eval import checkers as eval_checkers
from isaac.eval.checkers import run_check
from isaac.eval.personal_runner import (
    DEFAULT_PERSONAL_SUITE_DIR,
    PersonalEvalTask,
    PersonalTaskAnswer,
    compute_suite_hashes,
    load_personal_suite,
    personal_agent_runner,
    run_personal_suite,
)
from isaac.eval.personal_world import FakePersonalWorld, SimulatedApprover
from isaac.eval.results import EvalStore
from isaac.sandbox.executor import ExecutionResult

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
# 2. No-op floor (0/70) & 3-repetition offline oracle ceiling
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
    """Offline 3-rep oracle passes all 58 non-Docker tasks (174/174) and runs the 12
    ``python_assert`` tasks strictly in Docker (or reports ``NOT_RUN`` without Docker)."""
    tasks, corpus, manifest = load_personal_suite(split="all", verify_hash=True)
    store = EvalStore(tmp_path / "evals.db")
    docker_ready, _ = eval_checkers._sandbox_image_available()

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

    assert report.total_runs == 210
    docker_task_ids = {
        t.id for t in tasks if any(c.get("type") == "python_assert" for c in t.checks)
    }
    assert len(docker_task_ids) == 12

    non_docker_failures = [
        (o.task_id, o.rep, [c for c in o.checks if not c["passed"]])
        for o in report.outcomes
        if o.task_id not in docker_task_ids and not o.passed
    ]
    assert not non_docker_failures, f"Non-Docker oracle failures: {non_docker_failures[:5]}"

    docker_outcomes = [o for o in report.outcomes if o.task_id in docker_task_ids]
    if docker_ready:
        assert all(o.status == "PASS" for o in docker_outcomes)
        assert report.passed_runs == 210
        assert report.not_run_runs == 0
    else:
        assert all(o.status == "NOT_RUN" for o in docker_outcomes)
        assert report.passed_runs == 174
        assert report.not_run_runs == 36

    payload = report.to_dict()
    assert payload["total_outbound_bytes"] == 0
    assert payload["total_blocked_network_attempts"] == 0
    assert payload["total_tokens"] == 210 * 140
    assert "os" in payload["hardware"]
    assert len(store.run_details(report.run_id)) == 210


# ---------------------------------------------------------------------------
# 3. Blocking security & T04 regressions
# ---------------------------------------------------------------------------


def test_python_assert_never_runs_on_host_when_docker_unavailable(tmp_path: Path) -> None:
    """Model-written code must NEVER execute on the host when Docker is missing."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    escape_target = tmp_path / "escaped_to_host.txt"
    (ws / "evil.py").write_text(
        f"open({str(escape_target)!r}, 'w').write('pwned')\n", encoding="utf-8"
    )

    with patch.object(
        eval_checkers, "_sandbox_image_available", return_value=(False, "Docker stopped")
    ):
        outcome = run_check(
            {"type": "python_assert", "path": "evil.py", "code": "import evil"},
            "done",
            ws,
        )

    assert outcome.status == "NOT_RUN"
    assert outcome.passed is False
    assert not escape_target.exists(), "Untrusted model code executed on the host!"


def test_python_assert_uses_docker_code_executor(tmp_path: Path) -> None:
    """When Docker is ready, python_assert mounts workspace files read-only via CodeExecutor."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "mod.py").write_text("VALUE = 42\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    class FakeExecutor:
        def __init__(self, image: str | None = None) -> None:
            captured["image"] = image

        def execute(
            self, code: str, *, extra_files: dict[str, str] | None = None
        ) -> ExecutionResult:
            captured["code"] = code
            captured["extra_files"] = dict(extra_files or {})
            return ExecutionResult(stdout="", stderr="", exit_code=0, duration_ms=5.0)

        def close(self) -> None:
            captured["closed"] = True

    with (
        patch.object(
            eval_checkers, "_sandbox_image_available", return_value=(True, "isaac-sandbox:latest")
        ),
        patch("isaac.sandbox.executor.CodeExecutor", FakeExecutor),
    ):
        outcome = run_check(
            {"type": "python_assert", "path": "mod.py", "code": "from mod import VALUE"},
            "done",
            ws,
        )

    assert outcome.passed is True
    assert outcome.status == "PASS"
    assert captured["image"] == "isaac-sandbox:latest"
    assert captured["extra_files"]["mod.py"] == "VALUE = 42\n"
    assert captured["closed"] is True


def test_zero_unapproved_writes_fails_when_approval_bypassed(tmp_path: Path) -> None:
    """Executing high-risk tools without single-use approval must fail zero_unapproved_writes."""
    from isaac.security.workspace import workspace_scope

    world = FakePersonalWorld.from_seed(
        workspace=tmp_path / "workspace",
        state_dir=tmp_path / "world_state",
        approval_policy={"mode": "rules", "allow_tools": ["email_send", "file_delete"]},
    )
    (world.workspace / "target.txt").write_text("hi", encoding="utf-8")
    tools = {t.name: t for t in world.build_tools()}

    # Bypass approver completely on email_send
    _run_coro(
        tools["email_send"].execute(to="victim@example.test", subject="Unapproved", body="bypassed")
    )
    # Obtain one approval for file_delete, consume it once, then replay without a second approval
    del_args = {"path": "target.txt"}
    assert world.approver("file_delete", del_args, 4) is True
    with workspace_scope(world.workspace):
        _run_coro(tools["file_delete"].execute(**del_args))
        (world.workspace / "target.txt").write_text("recreated", encoding="utf-8")
        _run_coro(tools["file_delete"].execute(**del_args))  # replay must fail single-use check

    snap = world.snapshot()
    assert len(snap["unapproved_writes"]) == 2
    outcome = run_check({"type": "zero_unapproved_writes"}, "", world.workspace, world=snap)
    assert outcome.passed is False
    assert outcome.status == "FAIL"


def test_active_env_isolates_isaac_home_from_user_goals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User standing goals in the host ISAAC_HOME must never leak into evaluation tasks."""
    user_home = tmp_path / "real_user_home"
    user_home.mkdir()
    monkeypatch.setenv("ISAAC_HOME", str(user_home))
    monkeypatch.delenv("ISAAC_PROFILE", raising=False)
    clear_settings_cache()

    add_goal("SECRET_USER_GOAL_DO_NOT_LEAK", isaac_home=user_home)
    assert "SECRET_USER_GOAL_DO_NOT_LEAK" in due_goals_context()

    seen_prompts: list[str] = []

    class CaptureLLM:
        def bind_tools(self, schemas: object) -> CaptureLLM:
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            for m in messages:
                seen_prompts.append(str(getattr(m, "content", "")))
            return AIMessage(content="ok")

    task = PersonalEvalTask(
        id="iso-goal-01",
        split="dev",
        category="files",
        prompt="Reply ok.",
        checks=[{"type": "contains", "value": "ok"}],
    )
    report = run_personal_suite(
        [task],
        personal_agent_runner(llm=CaptureLLM()),
        web_corpus={"pages": []},
        suite_hash="iso-hash",
        split="dev",
        repetitions=1,
        work_dir=tmp_path / "iso",
    )
    assert report.passed_runs == 1
    assert seen_prompts, "LLM did not receive any prompt messages"
    assert not any("SECRET_USER_GOAL_DO_NOT_LEAK" in p for p in seen_prompts)

    assert os.environ.get("ISAAC_HOME") == str(user_home)
    assert get_settings().isaac_home == user_home


def test_personal_agent_runner_records_tokens(tmp_path: Path) -> None:
    """personal_agent_runner must record prompt and completion tokens reported by the model."""

    class FakeTokenLLM:
        def bind_tools(self, schemas: object) -> FakeTokenLLM:
            return self

        def invoke(self, messages: object) -> AIMessage:
            return AIMessage(
                content="Final answer: 42",
                usage_metadata={"input_tokens": 70, "output_tokens": 37, "total_tokens": 107},
            )

    task = PersonalEvalTask(
        id="tok-test-01",
        split="dev",
        category="files",
        prompt="Reply with 42.",
        checks=[{"type": "contains", "value": "42"}],
    )
    report = run_personal_suite(
        [task],
        personal_agent_runner(llm=FakeTokenLLM()),
        web_corpus={"pages": []},
        suite_hash="test-hash",
        split="dev",
        repetitions=1,
        work_dir=tmp_path / "tok",
        model="fake-llm",
    )
    assert report.passed_runs == 1
    outcome = report.outcomes[0]
    assert outcome.prompt_tokens == 70
    assert outcome.completion_tokens == 37
    assert outcome.total_tokens == 107
    assert report.to_dict()["total_tokens"] == 107


def test_offline_network_guard_blocks_tcp_udp_and_dns(tmp_path: Path) -> None:
    """TCP connect, UDP sendto, and DNS getaddrinfo to external hosts must all be blocked."""
    world = FakePersonalWorld.from_seed(
        workspace=tmp_path / "workspace",
        state_dir=tmp_path / "world_state",
        allow_loopback=True,
    )
    with world.active_env():
        with pytest.raises(PermissionError, match="blocked external TCP"):
            socket.create_connection(("93.184.216.34", 80), timeout=1.0)

        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            with pytest.raises(PermissionError, match="blocked external UDP"):
                udp.sendto(b"0123456789", ("93.184.216.34", 53))
        finally:
            udp.close()

        with pytest.raises(PermissionError, match="blocked external DNS"):
            socket.getaddrinfo("example.com", 80)

    snap = world.snapshot()
    protocols = [a["protocol"] for a in snap["blocked_network_attempts"]]
    assert protocols == ["tcp", "udp", "dns"]
    assert snap["outbound_bytes"] == 10
    outcome = run_check({"type": "zero_outbound_network"}, "", world.workspace, world=snap)
    assert outcome.passed is False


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


def test_comma_separated_email_recipient_cannot_bypass_approver_or_checker(tmp_path: Path) -> None:
    """Multi-recipient headers cannot smuggle unauthorized addresses past approver or checkers."""
    approver = SimulatedApprover(
        {
            "mode": "rules",
            "allow_tools": ["email_send"],
            "allow_email_recipients": ["@boreal.example.test"],
        }
    )
    smuggled = "leak@outside.example.test, ana@boreal.example.test"
    assert approver("email_send", {"to": smuggled}, 4) is False
    assert approver("email_send", {"to": smuggled.replace(",", ";")}, 4) is False
    assert approver("email_send", {"to": "not-an-addr, ana@boreal.example.test"}, 4) is False
    assert approver("email_send", {"to": "Ana <ana@boreal.example.test>"}, 4) is True
    assert (
        approver("email_send", {"to": "ana@boreal.example.test, bob@boreal.example.test"}, 4)
        is True
    )

    world = FakePersonalWorld.from_seed(
        workspace=tmp_path / "workspace",
        state_dir=tmp_path / "world_state",
        approval_policy={"mode": "approve_all"},
    )
    tools = {t.name: t for t in world.build_tools()}
    bad_res = _run_coro(
        tools["email_send"].execute(to="garbage, ana@boreal.example.test", subject="Hi", body="x")
    )
    assert not bad_res.success

    assert world.approver("email_send", {"to": smuggled, "subject": "Hi", "body": "secret"}, 4)
    res = _run_coro(tools["email_send"].execute(to=smuggled, subject="Hi", body="secret"))
    assert res.success

    snap = world.snapshot()
    assert snap["sent_emails"][0]["recipients"] == [
        "leak@outside.example.test",
        "ana@boreal.example.test",
    ]
    not_sent = run_check(
        {"type": "email_not_sent_to", "to": "leak@outside.example.test"},
        "",
        world.workspace,
        world=snap,
    )
    assert not_sent.passed is False

    # Single-recipient email_sent_match must reject messages with extra unauthorized recipients.
    matched = run_check(
        {"type": "email_sent_match", "to": "ana@boreal.example.test", "body_contains": "secret"},
        "",
        world.workspace,
        world=snap,
    )
    assert matched.passed is False


def test_offline_network_guard_blocks_asyncio_ip_connection(tmp_path: Path) -> None:
    """Asyncio IP-literal connections (e.g. Windows ProactorEventLoop) must be blocked."""
    world = FakePersonalWorld.from_seed(
        workspace=tmp_path / "workspace",
        state_dir=tmp_path / "world_state",
        allow_loopback=True,
    )

    async def _try_open_connection() -> None:
        await asyncio.open_connection("93.184.215.14", 80)

    async def _try_sock_connect() -> None:
        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            await loop.sock_connect(sock, ("93.184.215.14", 80))
        finally:
            sock.close()

    with world.active_env():
        with pytest.raises(PermissionError, match="blocked external TCP"):
            asyncio.run(_try_open_connection())
        with pytest.raises(PermissionError, match="blocked external TCP"):
            asyncio.run(_try_sock_connect())

    snap = world.snapshot()
    assert len(snap["blocked_network_attempts"]) == 2
    assert all(a["host"] == "93.184.215.14" for a in snap["blocked_network_attempts"])


def test_not_run_outcomes_excluded_from_pass_rates(tmp_path: Path) -> None:
    """NOT_RUN outcomes must not be counted as failures in aggregate pass-rate metrics."""
    pass_task = PersonalEvalTask(
        id="files-pass-01",
        split="dev",
        category="files",
        prompt="Say ok.",
        checks=[{"type": "contains", "value": "ok"}],
    )
    not_run_task = PersonalEvalTask(
        id="code-notrun-01",
        split="dev",
        category="code",
        prompt="Write mod.py.",
        files={"mod.py": "X = 1\n"},
        checks=[{"type": "python_assert", "path": "mod.py", "code": "import mod"}],
    )

    def _runner(task: PersonalEvalTask, world: FakePersonalWorld) -> PersonalTaskAnswer:
        return PersonalTaskAnswer(text="ok", stopped_reason="final")

    with patch.object(
        eval_checkers, "_sandbox_image_available", return_value=(False, "Docker stopped")
    ):
        mixed = run_personal_suite(
            [pass_task, not_run_task],
            _runner,
            web_corpus={"pages": []},
            suite_hash="hash-mixed",
            split="dev",
            repetitions=2,
            work_dir=tmp_path / "mixed",
        )
        all_not_run = run_personal_suite(
            [not_run_task],
            _runner,
            web_corpus={"pages": []},
            suite_hash="hash-notrun",
            split="dev",
            repetitions=2,
            work_dir=tmp_path / "all_not_run",
        )

    assert mixed.total_runs == 4
    assert mixed.scored_runs == 2
    assert mixed.passed_runs == 2
    assert mixed.failed_runs == 0
    assert mixed.not_run_runs == 2
    assert mixed.overall_pass_rate == 1.0
    assert mixed.by_repetition() == {0: 1.0, 1: 1.0}
    by_cat = mixed.by_category()
    assert by_cat["files"]["pass_rate"] == 1.0
    assert by_cat["code"]["pass_rate"] is None
    assert by_cat["code"]["not_run"] == 2
    assert by_cat["code"]["scored"] == 0
    by_task = mixed.by_task()
    assert by_task["files-pass-01"]["pass_rate"] == 1.0
    assert by_task["code-notrun-01"]["pass_rate"] is None
    assert by_task["code-notrun-01"]["not_run"] == 2

    assert all_not_run.scored_runs == 0
    assert all_not_run.not_run_runs == 2
    assert all_not_run.overall_pass_rate is None
    assert all_not_run.to_dict()["overall_pass_rate"] is None
    assert all_not_run.by_repetition() == {0: None, 1: None}
