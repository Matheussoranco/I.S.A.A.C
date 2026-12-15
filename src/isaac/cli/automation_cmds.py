"""Cron, goals, specialists, experts, and skills CLI commands."""

from __future__ import annotations

import typer

from isaac.cli.common import setup_logging as _setup_logging


def register(app: typer.Typer) -> None:
    """Register commands on the root Typer *app*."""

    @app.command()
    def cron(
        action: str = typer.Argument(
            "list",
            help="Action: list, add, approve, remove, pause, resume, start, stop, status.",
        ),
        name: str = typer.Option("", "--name", help="Task name (for add)."),
        schedule: str = typer.Option(
            "0 * * * *", "--schedule", "-s", help="Cron expression (for add)."
        ),
        command: str = typer.Option("", "--command", "-c", help="Command string (for add)."),
        task_id: str = typer.Option("", "--id", help="Task ID (for remove/pause/resume)."),
        approve_unattended: bool = typer.Option(
            False,
            "--approve-unattended",
            help="Explicitly authorize this task to execute without a live approval prompt.",
        ),
        approval_days: int = typer.Option(
            30, "--approval-days", help="Unattended approval lapses after this many days."
        ),
        approval_runs: int = typer.Option(
            100, "--approval-runs", help="Unattended approval lapses after this many runs."
        ),
        foreground: bool = typer.Option(False, "--foreground", hidden=True),
    ) -> None:
        """Manage background cron tasks."""
        _setup_logging()
        from isaac.background.cron_engine import (
            add_task,
            approve_task,
            is_cron_running,
            list_tasks,
            pause_task,
            remove_task,
            resume_task,
            run_cron_daemon,
            stop_cron_daemon,
        )

        if action == "list":
            tasks = list_tasks()
            if not tasks:
                typer.echo("No cron tasks.")
                return
            for t in tasks:
                status = "enabled" if t["enabled"] else "PAUSED"
                approval = (
                    f"approved: {t.get('approval_runs_left', 0)} runs, "
                    f"until {str(t.get('approval_expires_at', ''))[:10]}"
                    if t.get("approved") and t.get("approval_digest")
                    else "approval-required"
                )
                typer.echo(
                    f"  {t['id']}  [{status}; {approval}]  {t['schedule']}  "
                    f"{t['name'] or t['command'][:40]}  "
                    f"last={t['last_run'] or 'never'}  result={t['last_status'] or '-'}"
                )
        elif action == "add":
            if not command:
                typer.echo("Provide --command (-c).")
                raise typer.Exit(1)
            task = add_task(
                name=name or command[:30],
                schedule=schedule,
                command=command,
                approved=approve_unattended,
                approval_days=approval_days,
                approval_runs=approval_runs,
            )
            typer.echo(f"Created task: {task.id} ({task.name})")
        elif action == "approve":
            if not task_id:
                typer.echo("Provide --id.")
                raise typer.Exit(1)
            try:
                ok = approve_task(task_id, days=approval_days, runs=approval_runs)
            except ValueError as exc:
                typer.echo(str(exc))
                raise typer.Exit(1) from exc
            typer.echo(
                f"Approved for {approval_runs} runs / {approval_days} days."
                if ok
                else "Task not found."
            )
        elif action == "remove":
            if not task_id:
                typer.echo("Provide --id.")
                raise typer.Exit(1)
            ok = remove_task(task_id)
            typer.echo("Removed." if ok else "Task not found.")
        elif action == "pause":
            if not task_id:
                typer.echo("Provide --id.")
                raise typer.Exit(1)
            ok = pause_task(task_id)
            typer.echo("Paused." if ok else "Task not found.")
        elif action == "resume":
            if not task_id:
                typer.echo("Provide --id.")
                raise typer.Exit(1)
            ok = resume_task(task_id)
            typer.echo("Resumed." if ok else "Task not found.")
        elif action == "start":
            if foreground:
                run_cron_daemon()
                return
            if is_cron_running():
                typer.echo("Cron daemon is already running.")
                return
            import subprocess
            import sys
            import time

            argv = [sys.executable, "-m", "isaac", "cron", "start", "--foreground"]
            if sys.platform == "win32":
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    creationflags=(
                        subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                    ),
                )
            else:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    start_new_session=True,
                )
            time.sleep(0.4)
            if is_cron_running():
                typer.echo(f"Cron daemon started (PID {proc.pid}).")
            else:
                typer.echo(f"Cron daemon failed to start (exit code {proc.poll()}).")
        elif action == "stop":
            stop_cron_daemon()
            typer.echo("Cron daemon stopped.")
        elif action == "status":
            running = is_cron_running()
            typer.echo(f"Cron daemon: {'RUNNING' if running else 'STOPPED'}")
            tasks = list_tasks()
            typer.echo(
                f"Tasks: {len(tasks)} total, {sum(1 for t in tasks if t['enabled'])} enabled"
            )
        else:
            typer.echo(f"Unknown action: {action}")

    @app.command()
    def goal(
        action: str = typer.Argument(
            "list", help="Action: set, list, show, complete, pause, resume, progress."
        ),
        text: str = typer.Option("", "--text", "-t", help="Goal text (for set)."),
        goal_id: str = typer.Option("", "--id", help="Goal id or unique prefix."),
        due: str = typer.Option("", "--due", help="ISO due date (for set)."),
        note: str = typer.Option("", "--note", help="Progress note (for progress)."),
    ) -> None:
        """Manage persistent goals that persist across sessions."""
        _setup_logging()
        from isaac.background.goals import (
            add_goal,
            complete_goal,
            get_goal,
            list_goals,
            mark_goal_progress,
            pause_goal,
            resume_goal,
        )

        if action in {"set", "add"}:
            if not text.strip():
                typer.echo("Provide --text.")
                raise typer.Exit(1)
            created = add_goal(text, due=due)
            typer.echo(f"Created goal {created.id}: {created.text}")
            return
        if action == "list":
            goals = list_goals()
            if not goals:
                typer.echo("No goals.")
                return
            for item in goals:
                typer.echo(f"  {item.id}  [{item.status}]  {item.text}  (progress={item.progress})")
            return
        if not goal_id:
            typer.echo("Provide --id.")
            raise typer.Exit(1)
        if action == "show":
            found = get_goal(goal_id)
            if found is None:
                typer.echo("Goal not found.")
                raise typer.Exit(1)
            typer.echo(f"{found.id}  [{found.status}]  {found.text}")
            if found.due:
                typer.echo(f"due: {found.due}")
            if found.notes:
                typer.echo(found.notes)
            return
        if action == "complete":
            updated = complete_goal(goal_id)
        elif action == "pause":
            updated = pause_goal(goal_id)
        elif action == "resume":
            updated = resume_goal(goal_id)
        elif action == "progress":
            updated = mark_goal_progress(goal_id, note)
        else:
            typer.echo(f"Unknown action: {action}")
            raise typer.Exit(1)
        typer.echo("Updated." if updated else "Goal not found.")

    @app.command()
    def team(
        goal: str = typer.Argument(..., help="The high-level goal for the specialist team."),
        auto_approve: bool = typer.Option(
            False,
            "--auto-approve",
            "-y",
            help="Allow high-risk (4-5) tool actions without approval.",
        ),
        max_workers: int = typer.Option(
            4, "--workers", "-w", help="Max specialists to run in parallel."
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Decompose a goal and dispatch it to the specialist team (orchestrator).

        The manager LLM breaks the goal into subtasks, assigns each to the best
        specialist (coder, file_organizer, researcher, designer, operator, …),
        runs independent subtasks in parallel, and synthesises one final answer.

        Example::

            isaac team "Research the top 3 local vector DBs and write a comparison to compare.md"
        """
        _setup_logging(verbose)
        from isaac.specialists import Orchestrator
        from isaac.tools import register_all_tools

        register_all_tools()

        def on_event(kind: str, data: dict) -> None:
            if kind == "plan":
                typer.echo("Plan:")
                for s in data.get("plan", []):
                    dep = f"  <- {', '.join(s['depends_on'])}" if s.get("depends_on") else ""
                    typer.echo(f"  [{s['id']}] {s['specialist']}: {s['description']}{dep}")
            elif kind == "subtask_start":
                typer.echo(f"\n> {data['specialist']} ({data['id']}): {data['description']}")
            elif kind == "subtask_done":
                mark = "ok" if data.get("success") else "ERR"
                typer.echo(f"  [{mark}]")

        result = Orchestrator(
            max_workers=max_workers,
            auto_approve=auto_approve,
            on_event=on_event,
            max_iterations=8,
            timeout_seconds=600.0,
            max_wall_seconds=1800.0,
        ).run(goal)
        typer.echo("\n=== RESULT ===")
        typer.echo(result.final_output or "(no output)")
        raise typer.Exit(0 if result.completed else 1)

    @app.command()
    def specialists() -> None:
        """List the specialist team and the tools each one is allowed to use."""
        _setup_logging()
        from isaac.specialists import list_specialists

        for c in list_specialists():
            tools = "all" if c["tools"] is None else (", ".join(c["tools"]) or "none")
            typer.echo(f"  {c['name']:15s} {c['title']:24s} risk<={c['max_risk']}")
            typer.echo(f"      {c['domain']}")
            typer.echo(f"      tools: {tools}")

    @app.command(name="experts")
    def experts_cmd(
        action: str = typer.Argument("list", help="'list' or 'route <question>'."),
        question: str = typer.Argument("", help="Question to route (for 'route')."),
    ) -> None:
        """List the Mixture-of-Experts panel, or show which expert would answer.

        Example::

            isaac experts list
            isaac experts route "integrate x^2 from 0 to 3"
        """
        _setup_logging()
        from isaac.specialists.experts.registry import get_registry

        registry = get_registry()
        act = (action or "list").strip().lower()

        if act == "list":
            experts = list(registry.all())
            if not experts:
                typer.echo("No experts registered.")
                return
            for ex in experts:
                typer.echo(f"  {ex.name:14s} {ex.description}")
            return

        if act == "route":
            if not question:
                typer.echo("'route' needs a question.")
                raise typer.Exit(2)
            from isaac.specialists.experts.router import HybridRouter

            result = HybridRouter(registry).route(question, top_k=len(registry.all()) or 1)
            sel = result.selection
            typer.echo(f"primary: {sel.primary}")
            if sel.rationale:
                typer.echo(f"  {sel.rationale}")
            if sel.candidates:
                typer.echo("\nranked:")
                for cand_name, score in sel.candidates:
                    feat = result.features.get(cand_name)
                    detail = (
                        f"  raw={feat.raw_confidence:.2f} winrate={feat.meta_winrate:.2f} "
                        f"cost={feat.cost:.1f}"
                        if feat
                        else ""
                    )
                    typer.echo(f"  {cand_name:14s} score={score:.3f}{detail}")
            return

        typer.echo(f"Unknown action: {action}. Try 'list' or 'route'.")
        raise typer.Exit(2)

    @app.command(name="skills")
    def skills_cmd(
        action: str = typer.Argument(
            "list", help="'list', 'show <name>', 'search <query>', 'stats', or 'deprecate <name>'."
        ),
        name: str = typer.Argument("", help="Skill name or search query."),
        k: int = typer.Option(5, "--k", help="Number of search results."),
    ) -> None:
        """Inspect the learned-skill library (procedural memory).

        Skills are Python functions I.S.A.A.C. wrote for itself and committed
        after they worked; this is the read/write surface for that library.

        Example::

            isaac skills list
            isaac skills show sort_numbers
            isaac skills search "parse csv"
        """
        _setup_logging()
        from isaac.memory.procedural import ProceduralMemory

        pm = ProceduralMemory()
        act = (action or "list").strip().lower()

        if act == "list":
            names = pm.list_active()
            if not names:
                typer.echo("No skills learned yet.")
                return
            for sname in names:
                rate = pm.get_success_rate(sname)
                rec = pm.get_record(sname)
                uses = rec.total_invocations if rec else 0
                ver = f" v{rec.current_version}" if rec else ""
                meta = pm.base_library.get_metadata(sname) or {}
                status = meta.get("status", "candidate")
                typer.echo(f"  {sname:32s} {status:9s} success={rate:.0%} uses={uses}{ver}")
            return

        if act == "stats":
            names = pm.list_active()
            typer.echo(f"  skills     {len(names)}")
            typer.echo(f"  library    {pm.base_library.size} committed")
            if names:
                avg = sum(pm.get_success_rate(n) for n in names) / len(names)
                typer.echo(f"  avg succ.  {avg:.0%}")
            return

        if act == "show":
            if not name:
                typer.echo("'show' needs a skill name.")
                raise typer.Exit(2)
            # Inspection shows candidates too; only stable skills are ever executed.
            code = pm.base_library.get_code(name, include_candidates=True)
            if code is None:
                typer.echo(f"No such skill: {name}")
                raise typer.Exit(2)
            meta = pm.base_library.get_metadata(name) or {}
            if meta:
                typer.echo(f"# {name}  success={pm.get_success_rate(name):.0%}")
                for mk, mv in meta.items():
                    typer.echo(f"#   {mk}: {mv}")
                typer.echo("")
            typer.echo(code)
            return

        if act == "search":
            if not name:
                typer.echo("'search' needs a query.")
                raise typer.Exit(2)
            hits = pm.search(name, top_k=k)
            if not hits:
                typer.echo("No matching skills.")
                return
            for hit in hits:
                typer.echo(f"  {hit:32s} success={pm.get_success_rate(hit):.0%}")
            return

        if act == "deprecate":
            if not name:
                typer.echo("'deprecate' needs a skill name.")
                raise typer.Exit(2)
            pm.deprecate(name)
            typer.echo(f"Deprecated skill '{name}'.")
            return

        typer.echo(
            f"Unknown action: {action}. Try 'list', 'show', 'search', 'stats', or 'deprecate'."
        )
        raise typer.Exit(2)
