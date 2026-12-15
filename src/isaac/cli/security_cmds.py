"""Audit, capability tokens, connectors, and sandbox CLI commands."""

from __future__ import annotations

import typer

from isaac.cli.common import setup_logging as _setup_logging


def register(app: typer.Typer) -> None:
    """Register commands on the root Typer *app*."""

    @app.command()
    def audit(
        verify: bool = typer.Option(
            False, "--verify", help="Verify audit chain and truncation anchors."
        ),
        last: int = typer.Option(10, "--last", "-n", help="Show last N entries."),
        task: str = typer.Option(
            "", "--task", "-t", help="Replay all audited actions for one task ID."
        ),
        tasks: bool = typer.Option(
            False, "--tasks", help="List recent task IDs recorded in the audit log."
        ),
        as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    ) -> None:
        """View, verify, or replay the tamper-evident audit log (T10, #83)."""
        _setup_logging()
        import json

        from isaac.security.audit import format_task_replay, get_audit_log

        log = get_audit_log()

        if verify:
            integrity = log.verify_integrity()
            if as_json:
                typer.echo(json.dumps(integrity.to_dict(), indent=2))
            else:
                status = "VALID" if integrity.valid else f"BROKEN ({integrity.reason})"
                typer.echo(f"Audit chain: {status} ({integrity.count} entries verified)")
                if integrity.detail:
                    typer.echo(f"  detail: {integrity.detail}")
            if not integrity.valid:
                raise typer.Exit(1)
            return

        if task:
            replay = log.replay_task(task)
            if as_json:
                typer.echo(json.dumps(replay.to_dict(), indent=2))
            else:
                typer.echo(format_task_replay(replay))
            if not replay.integrity.valid or not replay.actions:
                raise typer.Exit(1)
            return

        if tasks:
            rows = log.list_tasks(limit=last)
            if as_json:
                typer.echo(json.dumps(rows, indent=2))
                return
            if not rows:
                typer.echo("No audited tasks recorded.")
                return
            for row in rows:
                typer.echo(
                    f"{row['task_id']}  actions={row['total_actions']}  "
                    f"effective={row['externally_effective']}  "
                    f"denied={row['denied_or_blocked']}  "
                    f"last={str(row['last_timestamp'])[:19]}"
                )
            return

        entries = log.recent(last)
        if as_json:
            from dataclasses import asdict

            typer.echo(json.dumps([asdict(e) for e in entries], indent=2))
            return
        if not entries:
            typer.echo("No audit entries.")
            return
        for entry in entries:
            typer.echo(
                f"[{entry.timestamp}] {entry.category}/{entry.action} "
                f"actor={entry.actor} hash={entry.entry_hash[:12]}..."
            )
            if entry.details:
                typer.echo(f"  details: {entry.details}")

    @app.command()
    def tokens(
        action: str = typer.Argument("list", help="Action: list, issue, revoke, cleanup."),
        tool_name: str = typer.Option("", "--tool", help="Exact tool name for issue/revoke."),
        token_id: str = typer.Option("", "--id", help="Token ID for revoke."),
        ttl: int = typer.Option(24, "--ttl", help="TTL in hours for issue."),
        uses: int = typer.Option(1, "--uses", help="How many calls the token approves."),
    ) -> None:
        """Manage capability tokens."""
        _setup_logging()
        from isaac.security.capabilities import get_token_store

        store = get_token_store()

        if action == "list":
            active = store.list_active()
            if not active:
                typer.echo("No active tokens.")
                return
            for t in active:
                typer.echo(
                    f"  {t.token_id[:12]}...  tool={t.tool_name}  "
                    f"action={t.action}  uses={t.use_count}/{t.max_uses or '∞'}  "
                    f"expires={t.expires_at}"
                )
        elif action == "issue":
            # ADR 0004: an operator token stands in for a human approval, so it must
            # name one tool, be use-limited and expire.
            if not tool_name or tool_name == "*":
                typer.echo("Provide --tool with one exact tool name (wildcards are refused).")
                raise typer.Exit(1)
            if uses < 1 or ttl < 1:
                typer.echo("--uses and --ttl must both be at least 1.")
                raise typer.Exit(1)
            token = store.issue(
                tool_name, action="execute", ttl_hours=ttl, issued_by="cli", max_uses=uses
            )
            typer.echo(
                f"Issued token: {token.token_id} (tool={tool_name}, uses={uses}, ttl={ttl}h)"
            )
        elif action == "revoke":
            if not token_id:
                typer.echo("Provide --id to revoke.")
                raise typer.Exit(1)
            ok = store.revoke(token_id, revoked_by="cli")
            typer.echo("Revoked." if ok else "Token not found.")
        elif action == "cleanup":
            n = store.cleanup_expired()
            typer.echo(f"Cleaned up {n} expired tokens.")
        else:
            typer.echo(f"Unknown action: {action}")

    @app.command()
    def connectors() -> None:
        """List all registered connectors and their availability."""
        _setup_logging()
        from isaac.skills.connectors.registry import get_registry

        reg = get_registry()
        if not reg:
            typer.echo("No connectors found.")
            return

        for name, connector in sorted(reg.items()):
            avail = "✓" if connector.is_available() else "✗"
            env = ", ".join(connector.requires_env) if connector.requires_env else "none"
            typer.echo(f"  [{avail}] {name:15s}  env={env:30s}  {connector.description[:50]}")

    @app.command(name="sandbox")
    def sandbox_cmd(
        action: str = typer.Argument("status", help="'status' or 'run <code>'."),
        code: str = typer.Argument("", help="Python source to execute (for 'run')."),
        timeout: int = typer.Option(0, "--timeout", help="Override timeout in seconds."),
    ) -> None:
        """Check the Docker sandbox, or run code inside it.

        Example::

            isaac sandbox status
            isaac sandbox run "print(sum(range(10)))"
        """
        _setup_logging()
        from isaac.config.settings import get_settings

        settings = get_settings()
        act = (action or "status").strip().lower()

        if act == "status":
            typer.echo("Code sandbox:")
            typer.echo(f"  image      {settings.sandbox.image}")
            typer.echo(f"  timeout    {settings.sandbox.timeout_seconds}s")
            typer.echo(f"  memory     {settings.sandbox.memory_limit}")
            typer.echo(f"  cpus       {settings.sandbox.cpu_limit}")
            typer.echo(f"  network    {settings.sandbox.network}")
            typer.echo("UI sandbox:")
            typer.echo(f"  image      {settings.ui_sandbox.image}")
            typer.echo(f"  timeout    {settings.ui_sandbox.timeout_seconds}s")

            import shutil as _shutil

            docker = _shutil.which("docker")
            typer.echo(f"\ndocker     {docker or 'NOT FOUND — sandboxed tools will fail'}")
            if docker:
                import subprocess as _sp

                try:
                    _sp.run(
                        ["docker", "image", "inspect", settings.sandbox.image],
                        capture_output=True,
                        check=True,
                        timeout=20,
                    )
                    typer.echo(f"image      {settings.sandbox.image} present")
                except Exception:
                    typer.echo(
                        f"image      {settings.sandbox.image} MISSING — "
                        f"build it with:  docker build -t {settings.sandbox.image} sandbox_image/"
                    )
            return

        if act == "run":
            if not code:
                typer.echo("'run' needs a code string.")
                raise typer.Exit(2)
            from dataclasses import replace

            from isaac.sandbox.executor import CodeExecutor
            from isaac.sandbox.security import default_policy

            # SecurityPolicy is a frozen dataclass — assigning to it raises
            # FrozenInstanceError, so --timeout has to rebuild it.
            policy = default_policy()
            if timeout > 0:
                policy = replace(policy, timeout_seconds=timeout)
            executor = CodeExecutor(policy=policy)
            try:
                result = executor.execute(code)
            finally:
                executor.close()
            if result.stdout:
                typer.echo(result.stdout)
            if result.stderr:
                typer.echo(result.stderr, err=True)
            typer.echo(f"[exit {result.exit_code} in {result.duration_ms:.0f}ms]", err=True)
            raise typer.Exit(result.exit_code if result.exit_code >= 0 else 1)

        typer.echo(f"Unknown action: {action}. Try 'status' or 'run'.")
        raise typer.Exit(2)
