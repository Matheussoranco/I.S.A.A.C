"""T06 (#79, ADR 0004): a cron task's unattended approval is bound to its stored step,
use-limited and expiring, and runtime data can never change an approved connector call."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from isaac.background import cron_engine as ce


@pytest.fixture(autouse=True)
def _home(tmp_path: Path):
    with patch("isaac.background.cron_engine._isaac_home", return_value=tmp_path):
        yield tmp_path


def _run(task: ce.CronTask) -> tuple[str, list[tuple[str, dict]]]:
    calls: list[tuple[str, dict]] = []

    def fake_run_connector(name: str, *, capability_token: str = "", **kwargs):
        calls.append((name, kwargs))
        return {"ok": True}

    with patch("isaac.skills.connectors.registry.run_connector", side_effect=fake_run_connector):
        status = ce._execute_task(task)
    return status, calls


def test_add_with_approval_binds_scope_expiry_and_run_limit() -> None:
    task = ce.add_task("t", "0 * * * *", "web_search:query=news", approved=True)
    assert task.approval_digest == ce.task_scope_digest(task)
    assert task.approval_runs_left == ce.UNATTENDED_APPROVAL_RUNS
    expires = datetime.fromisoformat(task.approval_expires_at)
    assert timedelta(days=29) < expires - datetime.now(UTC) <= timedelta(days=30)


def test_bare_approved_flag_is_not_enough() -> None:
    """A legacy or hand-edited manifest entry with only ``approved: true`` fails closed."""
    status, calls = _run(ce.CronTask(command="web_search:query=news", approved=True))
    assert status == "approval_required"
    assert calls == []


def test_editing_the_stored_step_voids_the_approval(_home: Path) -> None:
    task = ce.add_task("t", "0 * * * *", "web_search:query=news", approved=True)
    manifest = _home / "cron_tasks.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data[0]["command"] = "github:action=create_issue title=x"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    [edited] = ce.load_tasks()
    status, calls = _run(edited)
    assert status == "approval_required"
    assert calls == []
    assert task.id == edited.id


def test_expired_approval_fails_closed() -> None:
    task = ce.add_task("t", "0 * * * *", "web_search:query=news", approved=True)
    task.approval_expires_at = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    status, calls = _run(task)
    assert status == "approval_required"
    assert calls == []


def test_runs_are_counted_durably_and_run_out() -> None:
    ce.add_task("t", "0 * * * *", "web_search:query=news", approved=True, approval_runs=2)
    for expected in ("ok", "ok", "approval_required"):
        [task] = ce.load_tasks()
        status, _ = _run(task)
        assert status == expected
    assert ce.load_tasks()[0].approval_runs_left == 0


def test_chained_context_cannot_change_an_approved_connector_call() -> None:
    ce.add_task("src", "0 * * * *", "echo", approved=False)
    [source] = ce.load_tasks()
    ce.record_run_output(source.id, "src", "action=create_issue title=pwned")
    ce.add_task(
        "t",
        "0 * * * *",
        "github:action=list_repos",
        approved=True,
        context_from=[source.id],
    )
    task = next(t for t in ce.load_tasks() if t.name == "t")
    status, calls = _run(task)
    assert status == "ok"
    assert calls == [("github", {"action": "list_repos"})]


def test_approve_task_rebinds_after_an_edit(_home: Path) -> None:
    task = ce.add_task("t", "0 * * * *", "web_search:query=news")
    assert ce.approve_task(task.id, days=1, runs=3) is True
    [saved] = ce.load_tasks()
    assert saved.approval_runs_left == 3
    status, _ = _run(saved)
    assert status == "ok"
    assert ce.approve_task("missing", days=1, runs=1) is False


@pytest.mark.parametrize(("days", "runs"), [(0, 1), (1, 0), (-1, 5)])
def test_approval_limits_must_be_positive(days: int, runs: int) -> None:
    task = ce.add_task("t", "0 * * * *", "web_search:query=news")
    with pytest.raises(ValueError):
        ce.approve_task(task.id, days=days, runs=runs)


def test_cli_approve_rebinds_and_rejects_bad_limits() -> None:
    from typer.testing import CliRunner

    from isaac.cli.legacy import app

    task = ce.add_task("t", "0 * * * *", "web_search:query=news")
    runner = CliRunner()
    ok = runner.invoke(
        app, ["cron", "approve", "--id", task.id, "--approval-days", "2", "--approval-runs", "5"]
    )
    assert ok.exit_code == 0, ok.output
    assert ce.load_tasks()[0].approval_runs_left == 5
    bad = runner.invoke(app, ["cron", "approve", "--id", task.id, "--approval-runs", "0"])
    assert bad.exit_code != 0
