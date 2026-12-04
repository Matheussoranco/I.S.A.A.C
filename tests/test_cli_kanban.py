"""Run the ``isaac kanban`` command against a real database."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from isaac.cli.legacy import app
from isaac.kanban import Claim, get_active_claim, get_board, list_tasks


class Kanban:
    def __init__(self, db: Path) -> None:
        self.db = db

    def __call__(self, *args: str) -> str:
        result = CliRunner().invoke(app, ["kanban", *args, "--db", str(self.db)])
        assert result.exit_code == 0, f"{args}: {result.output} {result.exception!r}"
        return result.output

    def task_id(self, title: str) -> str:
        board = get_board(self.db, "demo")
        assert board
        return next(t.id for t in list_tasks(self.db, board.id) if t.title == title)

    def claim(self, task: str) -> Claim:
        claim = get_active_claim(self.db, task)
        assert claim
        return claim


@pytest.fixture
def kanban(tmp_path: Path) -> Kanban:
    kanban = Kanban(tmp_path / "kanban.db")
    kanban("init", "demo")
    kanban("task", "demo", "--title", "First")
    kanban("task", "demo", "--title", "Second")
    return kanban


def test_every_action_runs(kanban: Kanban) -> None:
    first, second = kanban.task_id("First"), kanban.task_id("Second")
    assert "demo" in kanban("list")
    assert "Backlog" in kanban("column", "demo")
    assert "Blocked: No" in kanban("task", first)
    for args in (
        ("board", "demo"),
        ("column", "demo", "--title", "Ideas"),
        ("task", "demo"),
        ("task", first, "--column", "review"),
        ("assign", first, "--assignee", "ana"),
        ("block", first),
        ("unblock", first),
        ("dep", second, "--title", first),
        ("rmdep", second, "--title", first),
        ("complete", first),
        ("claim", second, "--worker", "w1", "--profile", "coder"),
        ("release", second),
        ("reclaim-stale",),
        ("comment", second, "--body", "Working on it"),
    ):
        kanban(*args)
    assert "Working on it" in kanban("comment", second)
    assert json.loads(kanban("stats", "demo", "--json"))["total_tasks"] == 2


def test_claim_is_stored_and_exclusive(kanban: Kanban) -> None:
    task = kanban.task_id("First")
    kanban("claim", task, "--worker", "w1")
    assert kanban.claim(task).worker_id == "w1"
    with pytest.raises(AssertionError, match="already claimed by w1"):
        kanban("claim", task, "--worker", "w2")


def test_claiming_replaces_a_stale_claim(kanban: Kanban) -> None:
    task = kanban.task_id("First")
    kanban("claim", task, "--worker", "w1", "--stale-minutes", "-1")
    kanban("claim", task, "--worker", "w2")
    assert kanban.claim(task).worker_id == "w2"


def test_dispatcher_assigns_a_ready_task(kanban: Kanban) -> None:
    from isaac.kanban.dispatcher import (
        DispatchConfig,
        Dispatcher,
        WorkerProfile,
        WorkerRegistry,
    )

    task = kanban.task_id("First")
    kanban("task", task, "--column", "ready")
    workers = WorkerRegistry()
    workers.register(WorkerProfile("w1", "general"))
    workers.heartbeat("w1")
    Dispatcher(DispatchConfig(board_name="demo"), worker_registry=workers)._dispatch_cycle(
        kanban.db
    )
    assert kanban.claim(task).worker_id == "w1"


def test_late_completion_keeps_the_new_workers_claim(kanban: Kanban) -> None:
    from isaac.kanban.dispatcher import DispatchConfig, Dispatcher

    task = kanban.task_id("First")
    kanban("claim", task, "--worker", "w1", "--stale-minutes", "-1")
    late = kanban.claim(task)
    kanban("claim", task, "--worker", "w2")
    current = kanban.claim(task)

    dispatcher = Dispatcher(DispatchConfig(board_name="demo", db_path=kanban.db))
    assert not dispatcher.complete_task("w1", task, late.id)
    assert kanban.claim(task) == current
    assert dispatcher.complete_task("w2", task, current.id)
    assert get_active_claim(kanban.db, task) is None


def test_failed_delivery_releases_only_its_own_claim(kanban: Kanban) -> None:
    from isaac.kanban.dispatcher import (
        DispatchConfig,
        Dispatcher,
        TaskGateway,
        WorkerProfile,
        WorkerRegistry,
    )

    task = kanban.task_id("First")
    kanban("task", task, "--column", "ready")

    class SlowFailure(TaskGateway):
        """Fails after the claim expired and another worker took the task."""

        def deliver(self, *args: object) -> bool:
            kanban("claim", task, "--worker", "w2")
            return False

    workers = WorkerRegistry()
    workers.register(WorkerProfile("w1", "general"))
    workers.heartbeat("w1")
    config = DispatchConfig(board_name="demo", stale_threshold_minutes=-1)
    Dispatcher(config, SlowFailure(), workers)._dispatch_cycle(kanban.db)
    assert kanban.claim(task).worker_id == "w2"
