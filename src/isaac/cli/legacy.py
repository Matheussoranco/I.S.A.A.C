"""I.S.A.A.C. CLI — Typer-based unified entry point.

Command implementations are modularized by domain under ``isaac.cli.*_cmds``.
This module assembles the root ``app`` and preserves the canonical
``isaac.cli.legacy`` exports (``app``, ``main``, ``run_command``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaac.cli.common import run_command
from isaac.cli.common import setup_logging as _setup_logging

if TYPE_CHECKING:
    import typer

    app = typer.Typer(
        name="isaac",
        help="I.S.A.A.C. — Intelligent System for Autonomous Action and Cognition",
        add_completion=False,
    )
else:
    try:
        import typer  # type: ignore[import-untyped]
    except ImportError:
        typer = None  # type: ignore[assignment]

    if typer is not None:
        app = typer.Typer(
            name="isaac",
            help="I.S.A.A.C. — Intelligent System for Autonomous Action and Cognition",
            add_completion=False,
        )
    else:
        app = None  # type: ignore[assignment]


if TYPE_CHECKING or typer is not None:
    assert app is not None

    @app.callback()
    def _cli_startup(ctx: typer.Context) -> None:
        """Install process-wide egress enforcement when the active policy restricts traffic."""
        if ctx.invoked_subcommand in {"config", "profile"}:
            return
        from isaac.security.egress import activate_runtime_egress_guard

        activate_runtime_egress_guard()

    from isaac.cli import (
        automation_cmds,
        config_cmds,
        eval_cmds,
        multimodal_cmds,
        runtime_cmds,
        security_cmds,
    )
    from isaac.cli.kanban import kanban_app
    from isaac.cli.network import network_app

    runtime_cmds.register(app)
    multimodal_cmds.register(app)
    automation_cmds.register(app)
    eval_cmds.register(app)
    security_cmds.register(app)
    config_cmds.register(app)
    app.add_typer(kanban_app, name="kanban")
    app.add_typer(network_app, name="network")


def main() -> int:
    """Entry point — delegates to Typer if available, else basic REPL."""
    import sys

    from isaac.config.profiles import pin_active_profile

    if sys.argv[1:2] != ["profile"]:
        try:
            pin_active_profile()
        except (ValueError, OSError):
            print(
                "Could not resolve the active profile. Run 'isaac profile switch default'.",
                file=sys.stderr,
            )
            return 1
    from isaac.security.egress import activate_runtime_egress_guard

    activate_runtime_egress_guard()
    if app is not None:
        from isaac.llm.providers.ollama import OllamaUnavailableError

        try:
            app()
        except OllamaUnavailableError as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    _setup_logging()
    try:
        from isaac.interfaces.repl import run_repl

        return run_repl()
    except ImportError:
        from isaac.core.graph import build_and_run

        return build_and_run()


__all__ = ["app", "main", "run_command"]
