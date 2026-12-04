"""Run ``isaac kanban`` on the board the agent's tools use."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from isaac.background.kanban import reset_default_board
from isaac.cli.legacy import app
from isaac.tools.kanban import KanbanCreateTool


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
