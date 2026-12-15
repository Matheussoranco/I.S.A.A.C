"""Memory, multimodal, reasoning, persona, and utility CLI commands."""

from __future__ import annotations

import typer

from isaac.cli.common import setup_logging as _setup_logging


def register(app: typer.Typer) -> None:
    """Register commands on the root Typer *app*."""

    @app.command()
    def learn(
        task_type: str = typer.Option("", "--type", "-t", help="Filter by task type."),
        failures: bool = typer.Option(False, "--failures", "-f", help="Show failure analysis."),
    ) -> None:
        """Show self-improvement statistics from the MetaLearner."""
        _setup_logging()
        import json

        from isaac.meta.learner import get_learner

        learner = get_learner()
        if failures:
            data = learner.analyse_failures()
        else:
            data = learner.get_stats(task_type=task_type or None)
        typer.echo(json.dumps(data, indent=2))

    @app.command()
    def transcribe(
        audio_file: str = typer.Argument(..., help="Path to audio file (.wav/.mp3/etc.)"),
        model: str = typer.Option("", "--model", "-m", help="Whisper model size."),
        language: str = typer.Option("", "--lang", "-l", help="Language code (e.g. 'en')."),
        provider: str = typer.Option(
            "local", "--provider", "-p", help="STT provider: local (default) or openai."
        ),
    ) -> None:
        """Transcribe an audio file to text using local Whisper (faster-whisper)."""
        _setup_logging()
        from isaac.config.settings import get_settings
        from isaac.multimodal.audio import transcribe as do_transcribe

        settings = get_settings()
        text = do_transcribe(
            audio_file,
            model=model or settings.voice_stt_model,  # type: ignore[arg-type]
            language=language or settings.voice_stt_language or None,
            provider=provider,  # type: ignore[arg-type]
        )
        typer.echo(text)

    @app.command()
    def speak(
        text: str = typer.Argument(..., help="Text to synthesise."),
        output: str | None = typer.Option(
            None, "--out", "-o", help="Save to file instead of playing."
        ),
        engine: str = typer.Option(
            "", "--engine", "-e", help="TTS engine: pyttsx3/kokoro/openai/auto."
        ),
        voice: str = typer.Option("", "--voice", help="Voice name (engine-specific)."),
    ) -> None:
        """Convert text to speech using local TTS (pyttsx3/kokoro/openai)."""
        _setup_logging()
        from isaac.config.settings import get_settings
        from isaac.multimodal.audio import speak as do_speak

        settings = get_settings()
        result = do_speak(
            text,
            output_path=output,
            engine=engine or settings.tts_engine,  # type: ignore[arg-type]
            voice=voice or settings.tts_voice,
        )
        if result:
            typer.echo(f"Saved to: {result}")

    @app.command()
    def extract(
        doc_path: str = typer.Argument(..., help="Document path (.pdf/.docx/.pptx/.png/etc.)"),
        pages_only: bool = typer.Option(
            False, "--pages", "-p", help="Show page-by-page (PDF only)."
        ),
    ) -> None:
        """Extract text from a document (PDF, DOCX, PPTX, image)."""
        _setup_logging()
        from isaac.multimodal.document import extract_pages, extract_text

        if pages_only:
            pages = extract_pages(doc_path)
            for i, page in enumerate(pages, 1):
                typer.echo(f"\n--- Page {i} ---\n{page}")
        else:
            typer.echo(extract_text(doc_path))

    @app.command()
    def prove(
        constraints_json: str = typer.Argument(..., help="JSON array of constraint strings."),
        variables_json: str = typer.Option("{}", "--vars", "-v", help="JSON object: {name: sort}."),
    ) -> None:
        """Check satisfiability of symbolic constraints using Z3."""
        _setup_logging()
        import json

        from isaac.reasoning.theorem_prover import TheoremProver

        constraints = json.loads(constraints_json)
        variables = json.loads(variables_json)
        prover = TheoremProver()
        result = prover.check_sat(constraints, variables or None)
        typer.echo(json.dumps(result, indent=2))

    @app.command()
    def memory(
        query: str = typer.Argument("recent", help="Search query for memory recall."),
        k: int = typer.Option(5, "--k", help="Number of results per layer."),
    ) -> None:
        """Query the unified memory system."""
        _setup_logging()
        from isaac.memory.manager import get_memory_manager

        mm = get_memory_manager()
        result = mm.recall(query, k=k)
        typer.echo(result.combined_context or "No memories found.")

    @app.command()
    def tools() -> None:
        """List all registered tools."""
        _setup_logging()
        from isaac.tools import register_all_tools
        from isaac.tools.base import IsaacTool, get_tool_registry

        register_all_tools()
        registry = get_tool_registry()
        all_tools = registry.list_all()

        if not all_tools:
            typer.echo("No tools registered.")
            return

        for tool in all_tools:
            approval = " [APPROVAL REQUIRED]" if tool.requires_approval else ""
            sandbox = " [SANDBOX]" if tool.sandbox_required else ""
            effect = tool.effect.value if tool.effect else "irreversible"
            if type(tool).classify_effect is not IsaacTool.classify_effect:
                effect = "per-call"
            typer.echo(
                f"  {tool.name:20s} risk={tool.risk_level}  effect={effect:12s} "
                f"{tool.description[:60]}{approval}{sandbox}"
            )

    @app.command()
    def voice(
        hands_free: bool = typer.Option(
            False, "--hands-free", "-f", help="Continuous listening mode."
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Start the conversational voice REPL (mic ↔ STT ↔ agent ↔ TTS ↔ speaker)."""
        _setup_logging(verbose)
        try:
            from isaac.tools import register_all_tools

            register_all_tools()
        except Exception:
            pass
        from isaac.interfaces.voice_repl import run_voice_repl

        code = run_voice_repl(hands_free=hands_free)
        raise typer.Exit(code)

    @app.command()
    def vision(
        image: str = typer.Argument(..., help="Path or URL of the image to analyse."),
        prompt: str = typer.Option(
            "Describe this image in detail.",
            "--prompt",
            "-p",
            help="Question to ask about the image.",
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Ask the local vision-language model a question about an image."""
        _setup_logging(verbose)
        from isaac.multimodal.vision.vision_lm import get_vision_lm

        try:
            answer = get_vision_lm().ask(prompt, image)
        except Exception as exc:
            typer.echo(f"Vision call failed: {exc}", err=True)
            raise typer.Exit(1) from exc
        typer.echo(answer)

    @app.command()
    def improve(
        report: bool = typer.Option(
            False, "--report", "-r", help="Print the last critique report."
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
    ) -> None:
        """Run one self-improvement cycle (curation + critique + telemetry prune)."""
        _setup_logging(verbose)
        from isaac.improvement import run_improvement_cycle

        result = run_improvement_cycle()
        promoted = sum(1 for d in result.curation_decisions if d.get("action") == "promote")
        deprecated = sum(1 for d in result.curation_decisions if d.get("action") == "deprecate")
        typer.echo(
            f"Improvement cycle complete in {result.finished_at - result.started_at:.1f}s — "
            f"promoted={promoted}, deprecated={deprecated}, pruned_rows={result.pruned_rows}"
        )
        if result.critique_summary:
            typer.echo(f"\nCritique: {result.critique_summary}")
        if result.critique_action:
            typer.echo(f"Suggested action: {result.critique_action}")
        if result.errors:
            typer.echo(f"\nErrors during cycle: {result.errors}")
        if report and result.curation_decisions:
            typer.echo("\nCuration decisions:")
            for d in result.curation_decisions:
                typer.echo(
                    f"  - {d['action']:10s} {d['skill_name']}  "
                    f"(runs={d['runs']}, sr={d['success_rate']:.2f})"
                )

    @app.command()
    def trace(
        run_id: str = typer.Argument("", help="Run ID to inspect (blank = list recent runs)."),
        last: int = typer.Option(20, "--last", "-n", help="How many recent runs to list."),
    ) -> None:
        """Inspect persisted agent run traces (see also: isaac agent)."""
        _setup_logging()
        import json as _json
        from datetime import datetime as _dt

        from isaac.agents.trace import TraceStore

        store = TraceStore()
        if not run_id:
            runs = store.recent_runs(last)
            if not runs:
                typer.echo('No agent runs recorded yet. Run: isaac agent "<task>"')
                return
            for r in runs:
                date = _dt.fromtimestamp(r["started_at"]).strftime("%Y-%m-%d %H:%M")
                typer.echo(
                    f"  {r['run_id']}  {date}  [{r['stopped_reason'] or 'running'}] "
                    f"iters={r['iterations']}  {r['task'][:60]}"
                )
            return

        events = store.run_events(run_id)
        if not events:
            typer.echo(f"No trace found for run '{run_id}'.")
            raise typer.Exit(1)
        for e in events:
            ts = _dt.fromtimestamp(e["ts"]).strftime("%H:%M:%S")
            try:
                data = _json.loads(e["data_json"])
            except Exception:
                data = {}
            detail = ", ".join(f"{k}={str(v)[:80]}" for k, v in data.items())
            typer.echo(f"  {e['seq']:>3} {ts}  {e['kind']:<12s} {detail}")

    @app.command()
    def remind(
        action: str = typer.Argument("list", help="add, list, done, due"),
        text: str = typer.Argument(
            "", help="Reminder text (for add). Use 'text @ in 2h' for due date."
        ),
    ) -> None:
        """Persistent reminders with due dates (surfaced by heartbeat + REPL).

        Examples::

            isaac remind add "Pay bills @ in 2h"
            isaac remind list
            isaac remind due
            isaac remind done <id>
        """
        _setup_logging()
        from isaac.memory.reminders import (
            add_reminder,
            complete_reminder,
            due_reminders,
            list_reminders,
            parse_remind_args,
        )

        if action == "add":
            if not text:
                text = typer.prompt("Reminder text")
            body, due = parse_remind_args(text)
            if not body:
                typer.echo("Empty reminder.")
                raise typer.Exit(1)
            rem = add_reminder(body, due)
            typer.echo(
                f"Saved [{rem.id}] {rem.text}" + (f" (due {rem.due_at})" if rem.due_at else "")
            )
        elif action == "list":
            items = list_reminders()
            if not items:
                typer.echo('No reminders. Add one: isaac remind add "Call mom @ in 2h"')
                return
            for r in items:
                due = f" | due {r.due_at}" if r.due_at else ""
                typer.echo(f"  [{r.id}] {r.text}{due}")
        elif action == "due":
            items = due_reminders()
            if not items:
                typer.echo("Nothing due.")
                return
            for r in items:
                typer.echo(f"  DUE [{r.id}] {r.text} (due {r.due_at})")
        elif action == "done":
            if not text:
                typer.echo("Provide an id: isaac remind done <id>")
                raise typer.Exit(1)
            typer.echo("Done." if complete_reminder(text) else "Not found.")
        else:
            typer.echo(f"Unknown action: {action} (add, list, due, done)")

    @app.command()
    def persona(
        action: str = typer.Argument(
            "list", help="Action: list, show, new, activate, delete, examples."
        ),
        slug: str = typer.Option("", "--slug", "-s", help="Persona slug."),
    ) -> None:
        """Create, list, and activate user-built personas (custom agent identities)."""
        _setup_logging()
        import json as _json

        from isaac.identity import persona_builder as pb

        if action == "list":
            active = pb.active_persona()
            names = pb.list_personas()
            if not names:
                typer.echo("No personas yet. Try: isaac persona examples  (or)  isaac persona new")
                return
            for s in names:
                typer.echo(f"{'* ' if s == active else '  '}{s}")
        elif action == "examples":
            saved = pb.install_examples()
            typer.echo(f"Installed examples: {', '.join(saved) or '(none new)'}")
        elif action == "show":
            if not slug:
                typer.echo("Provide --slug.")
                raise typer.Exit(1)
            typer.echo(_json.dumps(pb.load_persona(slug), indent=2, ensure_ascii=False))
        elif action == "activate":
            if not slug:
                typer.echo("Provide --slug.")
                raise typer.Exit(1)
            p = pb.activate_persona(slug)
            typer.echo(f"Activated persona '{slug}' ({p.get('name')}).")
            typer.echo(f"Set ISAAC_SOUL_PATH={pb.active_soul_path()} in .env to persist it.")
        elif action == "delete":
            if not slug:
                typer.echo("Provide --slug.")
                raise typer.Exit(1)
            typer.echo("Deleted." if pb.delete_persona(slug) else "Not found.")
        elif action == "new":
            answers: dict[str, str] = {}
            for q in pb.interactive_questions():
                val = typer.prompt(q["prompt"], default=None if q["required"] else "")
                if val:
                    answers[q["key"]] = val
            s, p = pb.create_and_activate(answers, activate=True)
            typer.echo(f"Created and activated persona '{s}' ({p['name']}).")
            typer.echo(f"Set ISAAC_SOUL_PATH={pb.active_soul_path()} in .env to persist it.")
        else:
            typer.echo(f"Unknown action: {action}")
