"""Evaluation, ablation, and tool-call benchmark CLI commands."""

from __future__ import annotations

import typer

from isaac.cli.common import setup_logging as _setup_logging


def register(app: typer.Typer) -> None:
    """Register commands on the root Typer *app*."""

    @app.command(name="eval")
    def eval_cmd(
        suite: str = typer.Argument(
            "", help="Path to a JSONL task suite (e.g. evals/golden_v1.jsonl)."
        ),
        report: bool = typer.Option(
            False, "--report", "-r", help="Show recent recorded runs instead of running."
        ),
        fmt: str = typer.Option(
            "jsonl", "--format", "-f", help="Suite format: 'jsonl' (native), 'gaia', or 'arc'."
        ),
        level: int = typer.Option(1, "--level", help="GAIA difficulty level (gaia format only)."),
        download: bool = typer.Option(
            False,
            "--download",
            help="Download the benchmark dataset first (GAIA needs HF auth; ARC is ungated).",
        ),
        limit: int = typer.Option(0, "--limit", "-n", help="Run only the first N tasks."),
        task_id: str = typer.Option("", "--task", help="Run only the task with this id."),
        task_timeout: float = typer.Option(
            0.0,
            "--task-timeout",
            help="Per-task wall-clock budget in seconds (0 = suite default). "
            "Does not change the suite hash; useful for slower local models.",
        ),
        auto_approve: bool = typer.Option(
            False, "--auto-approve", "-y", help="Allow high-risk tools during eval runs."
        ),
        db: str = typer.Option("", "--db", help="Results DB path (default ~/.isaac/eval.db)."),
        no_store: bool = typer.Option(False, "--no-store", help="Do not persist this run."),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Run a task suite against the agent and score it (reproducible evals).

        Loads a JSONL suite, runs each task through the AgentLoop (or the
        specialist team for ``runner: team`` tasks), scores answers with
        programmatic checkers, and records the run to a SQLite results DB.

        Example::

            isaac eval evals/golden_v1.jsonl
            isaac eval --report
        """
        _setup_logging(verbose)
        from pathlib import Path as _Path

        from isaac.config.settings import get_settings
        from isaac.eval import EvalStore, load_suite, run_suite
        from isaac.eval.report import format_recent, format_summary
        from isaac.eval.runner import default_runner

        db_path = _Path(db) if db else get_settings().isaac_home / "eval.db"
        store = EvalStore(db_path)

        if report and not suite:
            typer.echo(format_recent(store))
            return

        suite_label: str
        if fmt == "gaia":
            from isaac.eval.gaia import download_gaia, load_gaia_tasks

            if download:
                typer.echo("Downloading GAIA validation split from Hugging Face ...")
                suite = str(download_gaia(suite or None))
                typer.echo(f"Downloaded to {suite}")
            if not suite:
                typer.echo(
                    "Provide the GAIA split directory (containing metadata.jsonl) "
                    "or add --download."
                )
                raise typer.Exit(2)
            if task_timeout:
                tasks = load_gaia_tasks(suite, level=level, timeout_seconds=task_timeout)
            else:
                tasks = load_gaia_tasks(suite, level=level)
            suite_label = f"gaia-2023-l{level}-validation"
        elif fmt == "arc":
            from isaac.eval.arc import download_arc, load_arc_tasks

            if download:
                typer.echo("Downloading ARC-AGI-1 (public, ungated) from GitHub ...")
                suite = str(download_arc(suite or None))
                typer.echo(f"Downloaded to {suite}")
            if not suite:
                typer.echo(
                    "Provide the ARC split directory (containing *.json tasks) or add --download."
                )
                raise typer.Exit(2)
            tasks = load_arc_tasks(
                suite, **({"time_budget_s": task_timeout} if task_timeout else {})
            )
            suite_label = f"arc-agi-1-{_Path(suite).name}"
        else:
            if not suite:
                typer.echo("Provide a suite path (e.g. evals/golden_v1.jsonl) or --report.")
                raise typer.Exit(2)
            tasks = load_suite(suite)
            suite_label = _Path(suite).stem
        if task_id:
            tasks = [t for t in tasks if t.id == task_id]
            if not tasks:
                typer.echo(f"No task with id '{task_id}' in {suite}.")
                raise typer.Exit(2)
        if limit > 0:
            tasks = tasks[:limit]

        run_kwargs: dict = {}
        if fmt == "arc":
            # Symbolic solver run — no agent tools, no LLM; record it as such.
            from isaac.eval.arc import arc_runner

            runner = arc_runner(suite)
            run_kwargs = {"model": "arc-synthesis (symbolic, no LLM)", "provider": "none"}
        else:
            from isaac.tools import register_all_tools

            register_all_tools()
            runner = default_runner(auto_approve=auto_approve)

        def on_event(kind: str, data: dict) -> None:
            if kind == "task_start":
                typer.echo(f"[{data['n']}/{data['total']}] {data['task_id']} ...")
            elif kind == "task_done":
                mark = "PASS" if data["passed"] else "FAIL"
                typer.echo(f"    {mark}  ({data['duration_ms']:.0f}ms)")

        summary = run_suite(
            tasks,
            runner,
            suite_name=suite_label,
            store=None if no_store else store,
            on_event=on_event,
            **run_kwargs,
        )
        typer.echo("\n" + format_summary(summary))
        raise typer.Exit(0 if summary.accuracy == 1.0 else 1)

    @app.command(name="ablate")
    def ablate_cmd(
        suite: str = typer.Argument(
            "", help="Path to a JSONL task suite (default: evals/golden_v1.jsonl)."
        ),
        trials: int = typer.Option(3, "--trials", "-t", help="Paired trials per arm."),
        warmup: int = typer.Option(
            2, "--warmup", "-w", help="History-building passes before measuring."
        ),
        per_category: int = typer.Option(
            2, "--per-category", help="Tasks to take from each category (0 = all)."
        ),
        task_timeout: float = typer.Option(180.0, "--task-timeout"),
        out: str = typer.Option("", "--out", "-o", help="Write the JSON report here."),
        simulate: bool = typer.Option(
            False, "--simulate", help="Run the LLM-free mechanism simulation instead."
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Measure whether self-improvement actually helps (ON vs OFF).

        Runs the task set through the specialist team twice per trial — once
        with MetaLearner-guided specialist selection, once without — from an
        identical warmed-up history, and reports the paired difference with a
        permutation p-value.

        A **flat** verdict is a real answer, not a failed run: it says the
        machinery does not pay for itself on this suite, which is exactly what
        1.5.0 measured. See ``docs/ROADMAP-1.0.md`` §7.

        Example::

            isaac ablate --trials 3 --warmup 2
            isaac ablate --simulate
        """
        _setup_logging(verbose)
        import json as _json
        from pathlib import Path as _Path

        from isaac.eval.ablation import format_report, run_ablation, simulate_selection

        if simulate:
            # Kept small enough to answer interactively; the numbers quoted in
            # the roadmap come from a longer run.
            result = simulate_selection(rounds=120, repeats=40)
            typer.echo("Mechanism simulation (no LLM, seeded) — a PROXY, not task accuracy:")
            for key, value in result.to_dict().items():
                typer.echo(f"  {key:<20} {value}")
            raise typer.Exit(0)

        from isaac.eval.suite import load_suite
        from isaac.tools import register_all_tools

        register_all_tools()

        suite_path = _Path(suite) if suite else _Path("evals/golden_v1.jsonl")
        if not suite_path.exists():
            typer.echo(f"Suite not found: {suite_path}")
            raise typer.Exit(2)

        tasks = load_suite(suite_path)
        if per_category > 0:
            seen: dict[str, int] = {}
            kept = []
            for task in tasks:
                n = seen.get(task.category, 0)
                if n < per_category:
                    seen[task.category] = n + 1
                    kept.append(task)
            tasks = kept
        for task in tasks:
            task.runner = "team"  # the arm under test only exists on this path
            task.timeout_seconds = task_timeout

        total = (warmup + 2 * trials) * len(tasks)
        typer.echo(
            f"{len(tasks)} tasks x ({warmup} warm-up + 2 arms x {trials} trials) "
            f"= {total} team runs"
        )

        def on_event(kind: str, data: dict) -> None:
            if kind == "task_done":
                mark = "PASS" if data["passed"] else "FAIL"
                typer.echo(f"  [{data['arm']}/{data['trial']}] {data['task_id']:<18} {mark}")
            elif kind == "trial_done":
                typer.echo(f"== {data['arm']}/trial {data['trial']}: {data['accuracy']:.3f}")

        out_path = _Path(out) if out else None
        report = run_ablation(
            tasks,
            trials=trials,
            warmup_trials=warmup,
            suite_name=suite_path.stem,
            on_event=on_event,
            checkpoint_path=out_path,
        )
        typer.echo("\n" + format_report(report))
        if out_path is not None:
            out_path.write_text(
                _json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            typer.echo(f"\nWrote {out_path}")

    @app.command(name="eval-toolcalls")
    def eval_toolcalls(
        model: str = typer.Option(
            "nemotron-3-nano:4b", "--model", "-m", help="Ollama model tag to measure."
        ),
        mode: str = typer.Option(
            "repair",
            "--mode",
            help="'native' (1.3.x baseline), 'repair' (+salvage/Reflexion), "
            "or 'constrained' (grammar-enforced envelope).",
        ),
        base_url: str = typer.Option(
            "http://localhost:11434", "--base-url", help="Ollama server URL."
        ),
        temperature: float = typer.Option(0.2, "--temperature", "-t"),
        limit: int = typer.Option(0, "--limit", "-n", help="Run only the first N cases."),
        no_reflexion: bool = typer.Option(
            False, "--no-reflexion", help="Measure the parser alone, without corrective retries."
        ),
        out: str = typer.Option("", "--out", "-o", help="Write the full JSON report here."),
        json_only: bool = typer.Option(False, "--json", help="Print JSON instead of a table."),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Measure how reliably a model emits well-formed tool calls.

        Twenty prompts, each with exactly one correct tool call. Reports the
        **malformed rate** — attempted calls that did not arrive through the
        provider's native channel — plus what the 1.4.0 recovery layer salvages
        from the same model turns.

        Example::

            isaac eval-toolcalls --model qwen3.5:2b --mode repair
        """
        _setup_logging(verbose)
        from isaac.eval.toolcall import SUITE, run_suite

        cases = SUITE[:limit] if limit > 0 else None
        typer.echo(f"Running {len(cases) if cases else len(SUITE)} cases on {model} ({mode})…")
        report = run_suite(
            model=model,
            base_url=base_url,
            mode=mode,
            temperature=temperature,
            cases=cases,
            reflexion=not no_reflexion,
            progress=not json_only,
        )
        typer.echo("")
        typer.echo(report.to_json() if json_only else report.render())
        if out:
            from pathlib import Path

            Path(out).write_text(report.to_json(), encoding="utf-8")
            typer.echo(f"\nWrote {out}")
