"""Core runtime, UI, server, model, and diagnostic CLI commands."""

from __future__ import annotations

from typing import Any

import typer

from isaac.cli.common import setup_logging as _setup_logging


def register(app: typer.Typer) -> None:
    """Register commands on the root Typer *app*."""

    @app.command()
    def run(
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
        classic: bool = typer.Option(False, "--classic", help="Use the classic plain-text REPL."),
    ) -> None:
        """Start the interactive cognitive loop (REPL)."""
        _setup_logging(verbose)

        if classic:
            # Legacy plain-text REPL
            from isaac.background.heartbeat import start_scheduler, stop_scheduler
            from isaac.core.graph import build_and_run
            from isaac.tools import register_all_tools

            register_all_tools()
            start_scheduler()
            try:
                code = build_and_run()
            finally:
                stop_scheduler()
            raise typer.Exit(code)

        from isaac.interfaces.repl import run_repl

        code = run_repl()
        raise typer.Exit(code)

    @app.command()
    def agent(
        task: str = typer.Argument(..., help="The task for the agent to accomplish."),
        max_iters: int = typer.Option(12, "--max-iters", "-n", help="Max tool-use rounds."),
        max_seconds: float = typer.Option(
            600.0, "--max-seconds", help="Wall-clock budget for the run (0 = unlimited)."
        ),
        auto_approve: bool = typer.Option(
            False, "--auto-approve", "-y", help="Run high-risk (4-5) tools without approval."
        ),
        tools_csv: str = typer.Option(
            "", "--tools", help="Comma-separated tool names to restrict the agent to."
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
    ) -> None:
        """Run the autonomous tool-use agent on a single task (Claude-Code style).

        The agent is given the full built-in toolbox — web search, a persistent
        browser, a Python runner, and a sandboxed file workspace — and iterates
        (call tool → observe → decide) until it produces a final answer.

        Example::

            isaac agent "Find the current stable Python version and save it to version.txt"
        """
        _setup_logging(verbose)

        try:
            from rich.console import Console
            from rich.panel import Panel

            console = Console()
            _rich = True
        except Exception:
            console = None
            _rich = False

        def _echo(*a: Any, **k: Any) -> None:
            if _rich and console is not None:
                console.print(*a, **k)
            else:
                typer.echo(" ".join(str(x) for x in a))

        def on_event(kind: str, data: dict) -> None:
            if kind == "iteration":
                _echo(f"\n[dim]— step {data['n']} —[/dim]" if _rich else f"\n— step {data['n']} —")
            elif kind == "thought" and data.get("text"):
                _echo(f"[cyan]{data['text']}[/cyan]" if _rich else data["text"])
            elif kind == "tool_call":
                _echo(
                    f"[yellow]→ {data['name']}[/yellow] {data.get('args', {})}"
                    if _rich
                    else f"→ {data['name']} {data.get('args', {})}"
                )
            elif kind == "tool_result":
                mark = "ok" if data.get("success") else "ERR"
                snippet = (data.get("output", "") or "").replace("\n", " ")[:200]
                _echo(
                    f"[green]  ✓[/green] {snippet}"
                    if data.get("success") and _rich
                    else f"  [{mark}] {snippet}"
                )
            elif kind == "error":
                msg = data.get("message", "")
                _echo(f"[red]! {msg}[/red]" if _rich else f"! {msg}")

        import sys

        from isaac.agents.agent_loop import build_default_agent
        from isaac.agents.trace import TraceStore
        from isaac.tools import register_all_tools

        register_all_tools()
        only = [t.strip() for t in tools_csv.split(",") if t.strip()] or None

        # Human-in-the-loop approval when a terminal is attached. ``--auto-approve``
        # waives only read/reversible approvals (the policy does that); irreversible
        # calls still reach this prompt, which shows the exact arguments (T06, #79).
        def _ask_approval(name: str, args: Any, risk: Any) -> bool:
            from isaac.security.approval import format_approval_request

            typer.echo("\nApproval required:\n" + format_approval_request(name, args, int(risk)))
            return bool(typer.confirm("Allow this call?", default=False))

        approval_callback: Any = _ask_approval if sys.stdin.isatty() else None

        try:
            trace_store: TraceStore | None = TraceStore()
        except Exception:
            trace_store = None

        loop = build_default_agent(
            max_iterations=max_iters,
            auto_approve=auto_approve,
            on_event=on_event,
            only=only,
            max_wall_seconds=max_seconds,
            approval_callback=approval_callback,
            trace_store=trace_store,
        )
        result = loop.run(task)

        if _rich and console is not None:
            console.print(
                Panel(
                    result.output or "(no output)",
                    title=f"Result  ·  {result.iterations} steps  ·  "
                    f"{len(result.tool_calls)} tool calls  ·  {result.stopped_reason}",
                    border_style="green" if result.success else "yellow",
                )
            )
        else:
            typer.echo("\n=== RESULT ===")
            typer.echo(result.output or "(no output)")

        # Surface tool-call reliability only when something actually went wrong;
        # on a clean run this line is noise.
        health = result.health
        if health.malformed:
            _echo(
                f"[dim]tool-call health: {health.malformed}/{health.intended_calls} "
                f"malformed ({health.malformed_rate:.0%}), "
                f"{health.repaired} repaired, "
                f"{health.reflexion_recovered} recovered via retry, "
                f"{health.unrecovered} lost[/dim]"
                if _rich
                else f"tool-call health: {health.malformed}/{health.intended_calls} malformed, "
                f"{health.repaired} repaired, {health.unrecovered} lost"
            )
        raise typer.Exit(0 if result.completed else 1)

    @app.command(name="ui")
    def ui_command(
        host: str = typer.Option(
            "127.0.0.1", "--host", help="Interface address (local-only by default)."
        ),
        port: int = typer.Option(8765, "--port", min=1024, max=65535),
        no_open: bool = typer.Option(False, "--no-open", help="Do not open a browser tab."),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Start the graphical chat, activity, and live-browser interface."""
        _setup_logging(verbose)
        try:
            import uvicorn
        except ImportError as exc:
            raise typer.BadParameter(
                "The UI dependencies are missing. Run: pip install -e ."
            ) from exc

        if host.strip().lower() not in {"127.0.0.1", "localhost", "::1"}:
            raise typer.BadParameter(
                "The UI is local-only and does not support non-loopback binding "
                "without an authenticated reverse proxy."
            )

        from isaac.interfaces.web_app import create_app

        web_app = create_app()
        token = str(getattr(web_app.state, "session_token", ""))
        url_host = "127.0.0.1" if host == "localhost" else host
        open_url = (
            f"http://{url_host}:{port}/?token={token}" if token else f"http://{url_host}:{port}"
        )

        if not no_open:
            import threading
            import webbrowser

            timer = threading.Timer(1.0, lambda: webbrowser.open(open_url))
            timer.daemon = True
            timer.start()

        typer.echo(f"I.S.A.A.C. UI: http://{host}:{port}")
        uvicorn.run(
            web_app,
            host=host,
            port=port,
            log_level="debug" if verbose else "info",
            ws_max_size=12 * 1024 * 1024,
        )

    @app.command(name="desktop")
    def desktop_command(
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Start I.S.A.A.C. in a native desktop window."""
        _setup_logging(verbose)
        from isaac.interfaces.desktop_app import run_desktop_app

        try:
            code = run_desktop_app(verbose=verbose)
        except RuntimeError as exc:
            typer.echo(f"Could not start the native app: {exc}", err=True)
            raise typer.Exit(1) from exc
        raise typer.Exit(code)

    @app.command()
    def serve(
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Start the Telegram gateway + heartbeat scheduler (daemon mode)."""
        _setup_logging(verbose)
        import asyncio

        from isaac.background.heartbeat import start_scheduler, stop_scheduler
        from isaac.interfaces.telegram_gateway import start_bot
        from isaac.tools import register_all_tools

        register_all_tools()
        start_scheduler()

        typer.echo("Starting Telegram gateway... Press Ctrl+C to stop.")
        try:
            asyncio.run(start_bot())
        except KeyboardInterrupt:
            typer.echo("\nShutting down.")
        finally:
            stop_scheduler()

    @app.command(name="mcp-serve")
    def mcp_serve(
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
    ) -> None:
        """Run the MCP stdio server — expose I.S.A.A.C. as a Claude tool provider.

        Add to Claude Code via:
            claude mcp add isaac -- isaac mcp-serve
        """
        _setup_logging(verbose)
        from isaac.mcp.server import run_server

        run_server()

    @app.command()
    def ask(
        path: str = typer.Argument(
            ..., help="Text, PNG/JPEG/WebP, PDF, DOCX/XLSX/PPTX or audio (optional parsers)."
        ),
        prompt: str = typer.Option("", "--prompt", "-p", help="Question about the file."),
        max_iters: int = typer.Option(8, "--max-iters", "-n"),
        auto_approve: bool = typer.Option(
            False,
            "--auto-approve/--no-auto-approve",
            "-y/-N",
            help="Allow high-risk tools without approval (default off).",
        ),
    ) -> None:
        _setup_logging()

        from isaac.agents.agent_loop import build_default_agent
        from isaac.multimodal.files import read_any_file
        from isaac.tools import register_all_tools

        register_all_tools()
        info = read_any_file(path)
        if not info["ok"]:
            typer.echo(f"Attachment error: {info['error']}", err=True)
            raise typer.Exit(2)
        q = prompt or "Summarise this file and list the key facts."
        try:
            agent = build_default_agent(max_iterations=max_iters, auto_approve=auto_approve)
            result = agent.run(q, attachments=info["attachments"])
        except Exception as exc:
            # No LLM configured (no Ollama model / no API key): still useful —
            # show the local parse plus how to enable the agent.
            typer.echo(info["text"][:8000])
            typer.echo(f"\n[agent unavailable: {exc}]")
            typer.echo("Tip: pull a local model (ollama pull nemotron-3-nano:4b) or set")
            typer.echo("ISAAC_LLM_PROVIDER + OPENAI_API_KEY / ANTHROPIC_API_KEY.")
            raise typer.Exit(2) from None
        typer.echo(result.output or "(no output)")
        raise typer.Exit(0 if result.completed else 1)

    @app.command()
    def doctor(
        strict: bool = typer.Option(
            False,
            "--strict",
            help="Fail on unknown ISAAC_* env vars (typo guard) plus connector env audit.",
        ),
        download_memory_model: bool = typer.Option(
            False, "--download-memory-model", help="Download the memory search model (83 MB)."
        ),
    ) -> None:
        """Preflight check: Python, settings, Ollama, Docker, and optional extras.

        Exits non-zero only when a *core* requirement is broken; missing
        optional capabilities are reported as warnings with the fix.
        With ``--strict``, unknown ``ISAAC_*`` variables (probable typos —
        e.g. ``ISAAC_TIMEOUT`` instead of ``ISAAC_SANDBOX_TIMEOUT_SECONDS``)
        are reported as failures.
        """
        _setup_logging()
        from isaac.doctor import has_failures, run_checks

        if download_memory_model:
            from isaac.memory.embeddings import download_model

            download_model()
        results = run_checks(strict=strict)
        marks = {"ok": "✓", "warn": "!", "fail": "✗"}
        for r in results:
            typer.echo(f"  [{marks.get(r.status, '?')}] {r.name:18s} {r.detail}")
        if has_failures(results):
            typer.echo("\nCore checks failed — fix the items marked ✗ above.")
            raise typer.Exit(1)
        typer.echo("\nAll core checks passed.")

    @app.command(name="providers")
    def providers_cmd() -> None:
        """List available providers and detect locally-installed models.

        Named ``providers`` rather than ``models``: since 1.4.0 ``isaac models``
        is the preset ladder, and registering both under one name silently
        shadowed whichever lost the race.
        """
        _setup_logging()
        from isaac.config.settings import settings
        from isaac.llm.providers import LOCAL_PROVIDERS, PROVIDERS
        from isaac.llm.providers.ollama import health_check
        from isaac.llm.providers.ollama import list_models as list_ollama_models

        typer.echo("Registered providers:")
        for name in sorted(PROVIDERS):
            tag = "local" if name in LOCAL_PROVIDERS else "cloud"
            typer.echo(f"  - {name:15s} [{tag}]")

        typer.echo("\nOllama:")
        if health_check(settings.ollama_base_url):
            tags = list_ollama_models(settings.ollama_base_url)
            typer.echo(f"  reachable at {settings.ollama_base_url}")
            for t in tags:
                typer.echo(f"    - {t}")
        else:
            typer.echo(f"  not reachable at {settings.ollama_base_url}")

    @app.command(name="models")
    def models_cmd(
        action: str = typer.Argument("list", help="'list', 'show <name>', 'recommend', or 'use'."),
        name: str = typer.Argument("", help="Preset name for 'show' / 'use'."),
        json_only: bool = typer.Option(False, "--json", help="Machine-readable output."),
    ) -> None:
        """Inspect and apply the good/better/best model presets.

        Each preset pins a model *and* the loop settings that model needs — a
        4B model wants constrained decoding and self-consistency; a frontier
        model is only slowed down by them.

        Example::

            isaac models list
            isaac models show good
            isaac models use better
        """
        import json as _json

        from isaac.llm.presets import (
            describe_presets,
            get_preset,
            preset_dicts,
            recommend_preset,
        )

        act = (action or "list").strip().lower()

        if act == "list":
            typer.echo(_json.dumps(preset_dicts(), indent=2) if json_only else describe_presets())
            return

        if act == "recommend":
            import os as _os

            preset = recommend_preset(has_api_key=bool(_os.environ.get("ANTHROPIC_API_KEY")))
            typer.echo(f"Recommended preset: {preset.name}  ({preset.model})")
            typer.echo(f"  {preset.tagline}")
            typer.echo(f"\n{preset.notes}")
            typer.echo(f"\nApply with:  isaac models use {preset.name}")
            return

        if act in {"show", "use"}:
            if not name:
                typer.echo(f"'{act}' needs a preset name. Try: isaac models list")
                raise typer.Exit(2)
            try:
                preset = get_preset(name)
            except KeyError as exc:
                typer.echo(str(exc))
                raise typer.Exit(2) from exc

            if act == "show":
                typer.echo(f"{preset.name} — {preset.tagline}")
                typer.echo(f"  provider   {preset.provider}")
                typer.echo(f"  model      {preset.model}")
                if preset.vram_gb:
                    typer.echo(f"  VRAM       ~{preset.vram_gb:.0f} GB ({preset.quantisation})")
                typer.echo(f"  constrain  {preset.constrained_decoding}")
                typer.echo(f"  samples    {preset.test_time_samples}")
                typer.echo(f"\n{preset.notes}")
                typer.echo("\nEnvironment:")
                for key, value in preset.as_env().items():
                    typer.echo(f"  {key}={value}")
                return

            # 'use' — presets are per-process, so print the .env block rather
            # than pretend a child process inherits this one's environment.
            typer.echo(f"# Add to your .env to activate the '{preset.name}' preset:")
            for key, value in preset.as_env().items():
                typer.echo(f"{key}={value}")
            return

        typer.echo(f"Unknown action: {action}. Try 'list', 'show', 'recommend', or 'use'.")
        raise typer.Exit(2)
