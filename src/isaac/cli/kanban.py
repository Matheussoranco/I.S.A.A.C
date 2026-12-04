"""``isaac kanban``: the task board that the agent's kanban tools use."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Annotated

import typer

from isaac.background.kanban import COLUMNS, KanbanBoard, KanbanError, Task

kanban_app = typer.Typer(help="Manage the task board shared with the agent.", no_args_is_help=True)


@contextmanager
def _open_board() -> Iterator[KanbanBoard]:
    board = KanbanBoard()
    board.init_board()
    try:
        yield board
    except KanbanError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    finally:
        board.close()


def _line(task: Task) -> str:
    assignee = f" @{task.assignee}" if task.assignee else ""
    return f"{task.id}  p{task.priority}  {task.title}{assignee}"


@kanban_app.command("init")
def init_board() -> None:
    """Create the board. Other commands also do this when needed."""
    with _open_board() as board:
        typer.echo(f"Board ready at {board.db_path}")


@kanban_app.command("list")
def list_tasks(json_output: bool = typer.Option(False, "--json", help="Output as JSON.")) -> None:
    """Show every task by column."""
    with _open_board() as board:
        if json_output:
            typer.echo(board.board_json())
            return
        tasks = board.list_tasks()
        if not tasks:
            typer.echo("No tasks yet.")
        for column in COLUMNS:
            in_column = [t for t in tasks if t.status == column]
            if in_column:
                typer.echo(f"{column}:")
                for task in in_column:
                    typer.echo(f"  {_line(task)}")


@kanban_app.command("add")
def add_task(
    title: str,
    description: str = typer.Option("", "--desc", help="Details."),
    priority: int = typer.Option(5, "--priority", "-p", help="Lower is more urgent."),
    assignee: str = typer.Option("", "--assignee", "-a", help="Profile that should do it."),
    after: Annotated[
        list[str] | None, typer.Option(help="ID of a task that must finish first.")
    ] = None,
) -> None:
    """Create a task."""
    with _open_board() as board:
        task = board.create_task(
            title, description, priority=priority, assignee=assignee, depends_on=after
        )
        typer.echo(f"Created {task.id}")


@kanban_app.command("show")
def show_task(
    task_id: str, json_output: bool = typer.Option(False, "--json", help="Output as JSON.")
) -> None:
    """Show one task with its comments."""
    with _open_board() as board:
        task = board.get_task(task_id)
        if task is None:
            raise KanbanError(f"task not found: {task_id}")
        comments = board.list_comments(task_id)
        depends_on = board.dependencies_of(task_id)
        if json_output:
            data = {**asdict(task), "depends_on": depends_on, "comments": comments}
            typer.echo(json.dumps(data, indent=2))
            return
        typer.echo(f"{_line(task)}  [{task.status}]")
        if task.description:
            typer.echo(task.description)
        if task.blocked_reason:
            typer.echo(f"Blocked: {task.blocked_reason}")
        if depends_on:
            typer.echo(f"After: {', '.join(depends_on)}")
        for comment in comments:
            typer.echo(f"{comment['author']}: {comment['body']}")


@kanban_app.command("move")
def move_task(
    task_id: str, column: str = typer.Argument(help=f"One of: {', '.join(COLUMNS)}.")
) -> None:
    """Move a task to another column."""
    with _open_board() as board:
        typer.echo(f"{task_id} is now {board.move_task(task_id, column).status}")


@kanban_app.command("assign")
def assign_task(task_id: str, assignee: str) -> None:
    """Assign a task to a profile."""
    with _open_board() as board:
        board.assign_task(task_id, assignee)
        typer.echo(f"Assigned {task_id} to {assignee}")


@kanban_app.command("complete")
def complete_task(task_id: str) -> None:
    """Finish a task. Tasks that were waiting for it become ready."""
    with _open_board() as board:
        board.complete_task(task_id)
        typer.echo(f"Completed {task_id}")


@kanban_app.command("block")
def block_task(task_id: str, reason: str = typer.Argument("")) -> None:
    """Mark a task as blocked."""
    with _open_board() as board:
        board.block_task(task_id, reason)
        typer.echo(f"Blocked {task_id}")


@kanban_app.command("link")
def link_tasks(task_id: str, depends_on: str) -> None:
    """Make a task wait for another one."""
    with _open_board() as board:
        board.link_tasks(task_id, depends_on)
        typer.echo(f"{task_id} now waits for {depends_on}")


@kanban_app.command("comment")
def comment_task(task_id: str, body: str) -> None:
    """Add a comment to a task."""
    with _open_board() as board:
        board.add_comment(task_id, body, author="user")
        typer.echo(f"Commented on {task_id}")
