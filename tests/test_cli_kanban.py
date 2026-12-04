"""Run ``isaac kanban`` on the board the agent's tools use."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from isaac.background.kanban import reset_default_board
from isaac.cli.legacy import app
from isaac.tools.kanban import KanbanCreateTool

OLD_BOARD = """
CREATE TABLE board (id TEXT PRIMARY KEY, name TEXT);
CREATE TABLE column (id TEXT PRIMARY KEY, board_id TEXT, name TEXT);
CREATE TABLE task (id TEXT PRIMARY KEY, board_id TEXT, column_id TEXT, title TEXT,
    description TEXT, priority INTEGER, assignee TEXT, created_at TEXT, updated_at TEXT,
    due_at TEXT, blocked INTEGER, tags TEXT);
CREATE TABLE task_dep (task_id TEXT, depends_on_task_id TEXT);
CREATE TABLE comment (id TEXT PRIMARY KEY, task_id TEXT, author TEXT, body TEXT, created_at TEXT);
INSERT INTO board VALUES ('b_1', 'home');
INSERT INTO column VALUES ('c_1', 'b_1', 'In Progress');
INSERT INTO task VALUES
    ('t_1', 'b_1', 'c_1', 'Urgent', 'Details', 3, NULL, '2026', '2026', '2026-12-10', 0, ''),
    ('t_2', 'b_1', 'c_1', 'Stuck', '', 0, 'coder', '2026', '2026', NULL, 1, '');
INSERT INTO task_dep VALUES ('t_1', 't_2');
INSERT INTO comment VALUES ('m_1', 't_1', 'user', 'Hello', '2026');
"""


@pytest.fixture(autouse=True)
def board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("ISAAC_KANBAN_DB", str(tmp_path / "kanban.db"))
    reset_default_board()
    yield
    reset_default_board()


def kanban(*args: str, exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, ["kanban", *args])
    assert result.exit_code == exit_code, f"{args}: {result.output} {result.exception!r}"
    return result.output


def test_shows_tasks_the_agent_created() -> None:
    assert "No tasks yet" in kanban("list")
    asyncio.run(KanbanCreateTool().execute(title="From the agent"))
    assert "From the agent" in kanban("list")


def test_init_works_on_a_clean_profile() -> None:
    for _ in range(2):
        assert "kanban.db" in kanban("init")
        assert "No tasks yet" in kanban("list")


def test_moving_to_complete_releases_waiting_tasks() -> None:
    first = kanban("add", "First").split()[-1]
    second = kanban("add", "Second", "--after", first).split()[-1]
    kanban("move", first, "complete")
    assert json.loads(kanban("show", second, "--json"))["status"] == "ready"


def test_keeps_tasks_from_the_old_board(tmp_path: Path) -> None:
    with contextlib.closing(sqlite3.connect(tmp_path / "kanban.db")) as db:
        db.executescript(OLD_BOARD)
    for _ in range(2):
        listed = json.loads(kanban("list", "--json"))
        assert listed["counts"]["blocked"] == listed["counts"]["running"] == 1
        assert listed["total"] == 2

    urgent = json.loads(kanban("show", "t_1", "--json"))
    assert urgent["title"] == "Urgent" and urgent["priority"] == 2
    assert "Due: 2026-12-10" in urgent["description"] and "Board: home" in urgent["description"]
    assert urgent["depends_on"] == ["t_2"]
    assert [c["body"] for c in urgent["comments"]] == ["Hello"]


def test_task_lifecycle() -> None:
    first = kanban("add", "First", "--desc", "Details", "-p", "1").split()[-1]
    second = kanban("add", "Second", "--after", first).split()[-1]
    third = kanban("add", "Third").split()[-1]

    kanban("assign", first, "coder")
    kanban("comment", first, "Working on it")
    shown = kanban("show", first)
    assert "@coder" in shown and "Details" in shown and "user: Working on it" in shown

    kanban("complete", first)
    assert json.loads(kanban("show", second, "--json"))["status"] == "ready"

    kanban("link", third, second)
    kanban("block", third, "Needs a decision")
    assert "Blocked: Needs a decision" in kanban("show", third)
    kanban("move", third, "ready")
    assert json.loads(kanban("list", "--json"))["counts"]["ready"] == 2


@pytest.mark.parametrize("args", [("show", "nope"), ("complete", "nope"), ("move", "nope", "x")])
def test_errors_are_short(args: tuple[str, ...]) -> None:
    output = kanban(*args, exit_code=1)
    assert "Traceback" not in output
