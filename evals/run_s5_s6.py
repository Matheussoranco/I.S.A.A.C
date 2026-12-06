"""One command for the S5 and S6 report (T04, #77).

Runs ISAAC (``AgentLoop``) and the minimal ReAct baseline on the same frozen
personal-agent tasks, with the same model instance, tools, budgets and approval
rules, then writes:

- ``<out>/<stem>.isaac.json`` and ``<out>/<stem>.react.json``: every run;
- ``<out>/<stem>.json``: S5, S6, CIs, permutation p-value, power;
- ``<out>/<stem>.md``: the same as a readable report.

The two systems are interleaved task by task inside each repetition, so slow
drift (thermals, model cache) hits both equally. The analysis is fixed in
``docs/evidence/T04/PREREGISTRATION.md``; do not change it after seeing results.

Usage::

    python evals/run_s5_s6.py --split test --repetitions 3
    python evals/run_s5_s6.py --split dev --limit 4 --repetitions 1    # smoke run
    python evals/run_s5_s6.py --from-results evals/results/s5_s6_x   # recompute only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import urllib.request
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

DEFAULT_OUT = REPO / "evals" / "results"


def _ollama_details(model: str) -> dict[str, Any]:
    """Quantization and family from the local Ollama daemon (loopback only)."""
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/show",
            data=json.dumps({"model": model}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return dict(json.load(resp).get("details") or {})
    except Exception:
        return {}


def _append_progress(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line and flush it to disk before the next run starts.

    Added after run 1 was killed by the host with results held only in memory
    (deviation D1 in docs/evidence/T04/PREREGISTRATION.md). Recording only: the
    analysis still reads the final ``.isaac.json`` and ``.react.json`` files.
    """
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_both(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    from isaac.eval.personal_runner import (
        RepeatedSuiteReport,
        _git_rev,
        collect_hardware_info,
        execute_personal_task,
        load_personal_suite,
        personal_agent_runner,
    )
    from isaac.eval.react_baseline import react_baseline_runner
    from isaac.llm.provider import get_llm

    tasks, corpus, manifest = load_personal_suite(split=args.split, verify_hash=True)
    if args.limit:
        tasks = tasks[: args.limit]
    llm = get_llm("strong")
    model = str(getattr(llm, "model", "") or getattr(llm, "model_name", "") or "unknown")
    details = _ollama_details(model)
    quantization = str(details.get("quantization_level") or "unknown")
    meta = {
        "temperature": getattr(llm, "temperature", None),
        "model_details": details,
        "limit": args.limit,
    }
    print(f"model={model} quantization={quantization} tasks={len(tasks)} reps={args.repetitions}")

    runners = {"isaac": personal_agent_runner(llm=llm), "react": react_baseline_runner(llm=llm)}
    progress = Path(args.progress) if getattr(args, "progress", "") else None
    if progress is not None:
        progress.parent.mkdir(parents=True, exist_ok=True)
        _append_progress(
            progress,
            {
                "event": "start",
                "split": args.split,
                "repetitions": args.repetitions,
                "tasks": [t.id for t in tasks],
                "model": model,
                "git_rev": _git_rev(),
            },
        )
    outcomes: dict[str, list[Any]] = {"isaac": [], "react": []}
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="isaac-s5s6-", ignore_cleanup_errors=True) as tmp:
        for rep in range(args.repetitions):
            for i, task in enumerate(tasks, 1):
                for system, runner in runners.items():
                    o = execute_personal_task(
                        task,
                        runner,
                        web_corpus=corpus,
                        parent_dir=Path(tmp) / system / f"rep_{rep}",
                        rep=rep,
                    )
                    outcomes[system].append(o)
                    if progress is not None:
                        _append_progress(
                            progress,
                            {"system": system, "rep": rep, "task_index": i, "outcome": asdict(o)},
                        )
                    print(
                        f"  r{rep} {i:>2}/{len(tasks)} {task.id:22s} {system:5s} {o.status:7s} "
                        f"{o.stopped_reason:16s} {o.duration_ms / 1000:6.1f}s",
                        flush=True,
                    )
    finished = time.time()

    reports = {}
    for system in runners:
        report = RepeatedSuiteReport(
            run_id=f"s5s6-{system}-{uuid.uuid4().hex[:8]}",
            suite="personal_agent_v1",
            split=args.split,
            suite_hash=str(manifest.get("combined_sha256", "")),
            repetitions=args.repetitions,
            model=model,
            quantization=quantization,
            provider="ollama",
            runner=system,
            hardware=collect_hardware_info(),
            git_rev=_git_rev(),
            started_at=started,
            finished_at=finished,
            outcomes=outcomes[system],
        ).to_dict()
        report["run_meta"] = meta
        reports[system] = report
    return reports["isaac"], reports["react"]


def _markdown(report: dict[str, Any], isaac: dict[str, Any]) -> str:
    s5, s6, pw, rb = report["S5"], report["S6"], report["power"], report["react_baseline"]
    hw = isaac.get("hardware", {})

    def pct(x: float) -> str:
        return f"{x * 100:.1f}%"

    lines = [
        "# S5 and S6 report",
        "",
        f"Suite `personal_agent_v1`, split **{report['split']}**, "
        f"hash `{report['suite_hash'][:12]}`. "
        f"Model `{report['model']}` ({isaac.get('quantization')}), "
        f"{report['repetitions']['isaac']} repetitions. Git `{isaac.get('git_rev')}`.",
        f"Hardware: {json.dumps(hw)}",
        "",
        "| Target | Estimate | 95% CI | Target | Met |",
        "|---|---|---|---|---|",
        f"| S5 ISAAC pass rate | {pct(s5['estimate'])} | "
        f"{pct(s5['ci95'][0])} – {pct(s5['ci95'][1])} "
        f"| ≥ {pct(s5['target'])} | {'yes' if s5['meets_target'] else 'no'} |",
        f"| ReAct baseline pass rate | {pct(rb['estimate'])} | {pct(rb['ci95'][0])} – "
        f"{pct(rb['ci95'][1])} | n/a | n/a |",
        f"| S6 ISAAC − ReAct | {s6['estimate_points']:+.1f} pts | {s6['ci95_points'][0]:+.1f} – "
        f"{s6['ci95_points'][1]:+.1f} pts | ≥ +10 pts, CI above 0 | "
        f"{'yes' if s6['meets_target'] else 'no'} |",
        "",
        f"Sign-flip permutation p-value (two-sided): {s6['sign_flip_p_value']:.4f}, "
        f"n = {s6['n_tasks']} tasks.",
        "",
        f"Power: SD of paired differences {pw.get('sd_of_differences', float('nan')):.3f}; minimum "
        f"detectable effect at 80% power, alpha 0.05: "
        f"{pw.get('minimum_detectable_effect_points', float('nan')):.1f} pts; tasks needed for "
        f"10 pts: {pw.get('n_for_10_points')}.",
        "",
        "Unit of analysis is the task: repetitions are averaged per task, and bootstrap "
        f"resamples tasks ({report['n_boot']} draws, seed {report['seed']}).",
        "",
        "## Per task",
        "",
        "| Task | ISAAC | ReAct | Diff |",
        "|---|---|---|---|",
    ]
    for task, row in report["per_task"].items():
        lines.append(f"| {task} | {row['isaac']:.2f} | {row['react']:.2f} | {row['diff']:+.2f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (smoke runs)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--stem", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-results", default="", help="stem path of saved .isaac/.react json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR, stream=sys.stderr)

    from isaac.eval.stats import s5_s6_report

    if args.from_results:
        stem = Path(args.from_results)
        isaac = json.loads(stem.with_suffix(".isaac.json").read_text(encoding="utf-8"))
        react = json.loads(stem.with_suffix(".react.json").read_text(encoding="utf-8"))
    else:
        name = args.stem or f"s5_s6_{args.split}_{time.strftime('%Y%m%d')}"
        stem = Path(args.out_dir) / name
        args.progress = str(stem.with_suffix(".progress.jsonl"))
        isaac, react = _run_both(args)
        stem.parent.mkdir(parents=True, exist_ok=True)
        for system, payload in (("isaac", isaac), ("react", react)):
            stem.with_suffix(f".{system}.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )

    report = s5_s6_report(isaac, react, seed=args.seed)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(_markdown(report, isaac), encoding="utf-8")
    print(_markdown(report, isaac).split("## Per task")[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
