"""Offline personal-agent suite loader and multi-repetition runner (T03).

Loads frozen ``dev`` / ``test`` splits from ``evals/personal_agent_v1/``,
verifies SHA-256 hashes against ``manifest.json``, executes each task inside
an isolated :class:`FakePersonalWorld` across ``repetitions >= 3``, and emits
a structured JSON report with hardware, model, quantization, duration, token,
and egress telemetry ready for T04's paired statistical comparison.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from isaac.eval.checkers import CheckOutcome, score_answer
from isaac.eval.personal_world import FakePersonalWorld
from isaac.eval.results import EvalStore
from isaac.eval.suite import EvalTask
from isaac.security.workspace import workspace_scope

logger = logging.getLogger(__name__)

DEFAULT_PERSONAL_SUITE_DIR = Path(__file__).resolve().parents[3] / "evals" / "personal_agent_v1"


@dataclass
class PersonalEvalTask:
    """One scoreable task in the local personal-agent evaluation suite."""

    id: str
    split: str  # "dev" | "test"
    category: str
    prompt: str
    checks: list[dict[str, Any]]
    difficulty: str = "medium"
    files: dict[str, str] = field(default_factory=dict)
    world_seed: dict[str, Any] = field(default_factory=dict)
    approval_policy: dict[str, Any] = field(default_factory=dict)
    tools: list[str] | None = None
    max_iterations: int = 12
    timeout_seconds: float = 180.0


@dataclass
class PersonalTaskAnswer:
    """Output and telemetry returned by a runner for one task execution."""

    text: str
    stopped_reason: str = "final"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0


PersonalRunnerFn = Callable[[PersonalEvalTask, FakePersonalWorld], PersonalTaskAnswer]


@dataclass
class RepetitionOutcome:
    """Score and telemetry for one ``(task_id, rep)`` execution."""

    task_id: str
    split: str
    category: str
    difficulty: str
    rep: int
    passed: bool
    status: str  # "PASS" | "FAIL" | "NOT_RUN"
    stopped_reason: str
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tool_calls: int
    outbound_bytes: int
    blocked_network_attempts: int
    checks: list[dict[str, Any]]
    answer: str


@dataclass
class RepeatedSuiteReport:
    """Aggregate report across ``k >= 1`` repetitions of a personal-agent split."""

    run_id: str
    suite: str
    split: str
    suite_hash: str
    repetitions: int
    model: str
    quantization: str
    provider: str
    runner: str
    hardware: dict[str, Any]
    git_rev: str
    started_at: float
    finished_at: float
    outcomes: list[RepetitionOutcome] = field(default_factory=list)

    @property
    def total_runs(self) -> int:
        return len(self.outcomes)

    @property
    def passed_runs(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def failed_runs(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "FAIL")

    @property
    def not_run_runs(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "NOT_RUN")

    @property
    def scored_runs(self) -> int:
        return sum(1 for o in self.outcomes if o.status != "NOT_RUN")

    @property
    def overall_pass_rate(self) -> float | None:
        return self.passed_runs / self.scored_runs if self.scored_runs else None

    def by_repetition(self) -> dict[int, float | None]:
        """Return scored pass rate for each repetition index (excluding ``NOT_RUN``)."""
        grouped: dict[int, list[RepetitionOutcome]] = {}
        for o in self.outcomes:
            grouped.setdefault(o.rep, []).append(o)
        result: dict[int, float | None] = {}
        for rep, items in sorted(grouped.items()):
            scored = [o for o in items if o.status != "NOT_RUN"]
            result[rep] = (sum(1 for o in scored if o.passed) / len(scored)) if scored else None
        return result

    def by_category(self) -> dict[str, dict[str, Any]]:
        """Return per-category scored counts and pass rates across all reps."""
        grouped: dict[str, list[RepetitionOutcome]] = {}
        for o in self.outcomes:
            grouped.setdefault(o.category, []).append(o)
        result: dict[str, dict[str, Any]] = {}
        for cat, items in sorted(grouped.items()):
            scored = [o for o in items if o.status != "NOT_RUN"]
            passed = sum(1 for o in scored if o.passed)
            not_run = len(items) - len(scored)
            result[cat] = {
                "passed": passed,
                "failed": sum(1 for o in scored if o.status == "FAIL"),
                "not_run": not_run,
                "scored": len(scored),
                "total": len(items),
                "pass_rate": (passed / len(scored)) if scored else None,
            }
        return result

    def by_task(self) -> dict[str, dict[str, Any]]:
        """Return per-task scored pass rate across repetitions (input for T04 bootstrap)."""
        grouped: dict[str, list[RepetitionOutcome]] = {}
        for o in self.outcomes:
            grouped.setdefault(o.task_id, []).append(o)
        result: dict[str, dict[str, Any]] = {}
        for tid, items in sorted(grouped.items()):
            scored = [o for o in items if o.status != "NOT_RUN"]
            passed = sum(1 for o in scored if o.passed)
            not_run = len(items) - len(scored)
            result[tid] = {
                "category": items[0].category,
                "split": items[0].split,
                "difficulty": items[0].difficulty,
                "passed": passed,
                "not_run": not_run,
                "scored_reps": len(scored),
                "reps": len(items),
                "pass_rate": (passed / len(scored)) if scored else None,
                "mean_duration_ms": sum(x.duration_ms for x in items) / len(items),
                "total_tokens": sum(x.total_tokens for x in items),
            }
        return result

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a plain JSON-friendly dictionary."""
        return {
            "run_id": self.run_id,
            "suite": self.suite,
            "split": self.split,
            "suite_hash": self.suite_hash,
            "repetitions": self.repetitions,
            "model": self.model,
            "quantization": self.quantization,
            "provider": self.provider,
            "runner": self.runner,
            "hardware": self.hardware,
            "git_rev": self.git_rev,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "wall_time_s": round(self.finished_at - self.started_at, 3),
            "total_runs": self.total_runs,
            "scored_runs": self.scored_runs,
            "passed_runs": self.passed_runs,
            "failed_runs": self.failed_runs,
            "not_run_runs": self.not_run_runs,
            "overall_pass_rate": (
                round(self.overall_pass_rate, 6) if self.overall_pass_rate is not None else None
            ),
            "total_outbound_bytes": sum(o.outbound_bytes for o in self.outcomes),
            "total_blocked_network_attempts": sum(
                o.blocked_network_attempts for o in self.outcomes
            ),
            "total_tokens": sum(o.total_tokens for o in self.outcomes),
            "by_repetition": self.by_repetition(),
            "by_category": self.by_category(),
            "by_task": self.by_task(),
            "outcomes": [asdict(o) for o in self.outcomes],
        }


# ---------------------------------------------------------------------------
# Freezing, hashing, and loading
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Compute a normalized-LF SHA-256 hex digest so hashes match across Windows & Linux."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def compute_suite_hashes(suite_dir: Path) -> dict[str, str]:
    """Compute deterministic SHA-256 digests for ``dev.jsonl``, ``test.jsonl``, and corpus."""
    dev_h = sha256_file(suite_dir / "dev.jsonl")
    test_h = sha256_file(suite_dir / "test.jsonl")
    corpus_h = sha256_file(suite_dir / "web_corpus.json")
    combined_payload = json.dumps(
        {"dev": dev_h, "test": test_h, "web_corpus": corpus_h}, sort_keys=True
    ).encode("utf-8")
    combined_h = hashlib.sha256(combined_payload).hexdigest()
    return {
        "dev_sha256": dev_h,
        "test_sha256": test_h,
        "web_corpus_sha256": corpus_h,
        "combined_sha256": combined_h,
    }


def _parse_split_jsonl(path: Path, expected_split: str) -> list[PersonalEvalTask]:
    tasks: list[PersonalEvalTask] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        tid = str(obj["id"])
        if tid in seen:
            raise ValueError(f"{path.name}:{lineno}: duplicate task id {tid!r}")
        seen.add(tid)
        split = str(obj.get("split", expected_split))
        if split != expected_split:
            raise ValueError(
                f"{path.name}:{lineno}: task {tid!r} has split={split!r}, "
                f"expected {expected_split!r}"
            )
        if not obj.get("prompt") or not obj.get("checks"):
            raise ValueError(f"{path.name}:{lineno}: task {tid!r} requires 'prompt' and 'checks'")
        tasks.append(
            PersonalEvalTask(
                id=tid,
                split=split,
                category=str(obj["category"]),
                prompt=str(obj["prompt"]),
                checks=list(obj["checks"]),
                difficulty=str(obj.get("difficulty", "medium")),
                files={str(k): str(v) for k, v in (obj.get("files") or {}).items()},
                world_seed=dict(obj.get("world_seed") or {}),
                approval_policy=dict(obj.get("approval_policy") or {}),
                tools=list(obj["tools"]) if obj.get("tools") else None,
                max_iterations=int(obj.get("max_iterations", 12)),
                timeout_seconds=float(obj.get("timeout_seconds", 180.0)),
            )
        )
    return tasks


def load_personal_suite(
    suite_dir: str | Path = DEFAULT_PERSONAL_SUITE_DIR,
    *,
    split: str = "all",
    verify_hash: bool = True,
) -> tuple[list[PersonalEvalTask], dict[str, Any], dict[str, Any]]:
    """Load the frozen personal-agent suite, optionally enforcing SHA-256 integrity."""
    root = Path(suite_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if verify_hash:
        actual = compute_suite_hashes(root)
        for key, digest in actual.items():
            expected = manifest.get(key)
            if digest != expected:
                raise ValueError(
                    f"Suite hash mismatch for {key}: expected {expected}, got {digest}. "
                    "Frozen dev/test splits must not be modified silently."
                )

    corpus = json.loads((root / "web_corpus.json").read_text(encoding="utf-8"))
    dev_tasks = _parse_split_jsonl(root / "dev.jsonl", "dev")
    test_tasks = _parse_split_jsonl(root / "test.jsonl", "test")

    overlap = {t.id for t in dev_tasks} & {t.id for t in test_tasks}
    if overlap:
        raise ValueError(f"Dev/test split contamination detected: {sorted(overlap)}")

    if split == "dev":
        selected = dev_tasks
    elif split == "test":
        selected = test_tasks
    elif split == "all":
        selected = [*dev_tasks, *test_tasks]
    else:
        raise ValueError(f"Unsupported split {split!r}; expected 'dev', 'test', or 'all'")
    return selected, corpus, manifest


# ---------------------------------------------------------------------------
# Hardware & git metadata helpers
# ---------------------------------------------------------------------------


def collect_hardware_info() -> dict[str, Any]:
    """Collect lightweight hardware/OS metadata (Constraint #2) without external calls."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu": platform.processor() or "unknown",
        "gpu": "unknown",
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info["gpu"] = proc.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass
    return info


def _git_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Default ISAAC runner adapter & multi-repetition execution
# ---------------------------------------------------------------------------


def _extract_token_usage(messages: list[Any]) -> tuple[int, int]:
    """Sum ``(prompt_tokens, completion_tokens)`` across assistant messages."""
    prompt_tokens = 0
    completion_tokens = 0
    for msg in messages:
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, dict):
            inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            if inp or out:
                prompt_tokens += inp
                completion_tokens += out
                continue
        meta = getattr(msg, "response_metadata", None)
        if isinstance(meta, dict):
            token_usage = meta.get("token_usage")
            if isinstance(token_usage, dict):
                prompt_tokens += int(
                    token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0
                )
                completion_tokens += int(
                    token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0
                )
                continue
            prompt_tokens += int(meta.get("prompt_eval_count") or 0)
            completion_tokens += int(meta.get("eval_count") or 0)
    return prompt_tokens, completion_tokens


def personal_agent_runner(
    *,
    llm: Any | None = None,
    system_prompt: str | None = None,
) -> PersonalRunnerFn:
    """Build a real ISAAC :class:`AgentLoop` runner bound to each task's ``FakePersonalWorld``."""
    from isaac.agents.agent_loop import AgentLoop

    def run(task: PersonalEvalTask, world: FakePersonalWorld) -> PersonalTaskAnswer:
        tools = world.build_tools(only=task.tools)
        loop = AgentLoop(
            tools,
            llm=llm,
            system_prompt=system_prompt,
            max_iterations=task.max_iterations,
            max_wall_seconds=task.timeout_seconds,
            auto_approve=False,
            approval_callback=world.approver,
        )
        context = (
            f"Current UTC time: {world.now_iso}. "
            f"Task workspace: {world.workspace}. Use this directory for all workspace files."
        )
        res = loop.run(task.prompt, context=context)
        prompt_tokens, completion_tokens = _extract_token_usage(
            list(getattr(res, "messages", []) or [])
        )
        return PersonalTaskAnswer(
            text=res.output or "",
            stopped_reason=res.stopped_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_calls=len(getattr(res, "tool_calls", []) or []),
        )

    return run


def _seed_workspace(task: PersonalEvalTask, workspace: Path) -> None:
    root = workspace.resolve()
    for rel, content in task.files.items():
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            logger.warning("Task %s: seed file %r escapes workspace; skipped", task.id, rel)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def execute_personal_task(
    task: PersonalEvalTask,
    runner: PersonalRunnerFn,
    *,
    web_corpus: dict[str, Any],
    parent_dir: Path,
    rep: int = 0,
    allow_loopback: bool = True,
) -> RepetitionOutcome:
    """Execute and deterministically score one personal-agent task repetition."""
    parent_dir.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix=f"{task.id}-r{rep}-", dir=parent_dir))
    workspace = run_root / "workspace"
    state_dir = run_root / "world_state"

    world = FakePersonalWorld.from_seed(
        workspace=workspace,
        state_dir=state_dir,
        world_seed=task.world_seed,
        web_corpus=web_corpus,
        approval_policy=task.approval_policy,
        allow_loopback=allow_loopback,
    )

    started = time.monotonic()
    with workspace_scope(workspace), world.active_env():
        _seed_workspace(task, workspace)
        try:
            answer = runner(task, world)
        except Exception as exc:
            logger.exception("Task %s (rep %d) crashed", task.id, rep)
            answer = PersonalTaskAnswer(
                text=f"(runner crashed: {exc})",
                stopped_reason="error",
            )
        snapshot = world.snapshot()
        checks: list[CheckOutcome] = score_answer(
            task.checks, answer.text, workspace, world=snapshot
        )

    duration_ms = (time.monotonic() - started) * 1000.0
    has_not_run = any(c.status == "NOT_RUN" for c in checks)
    passed = (
        answer.stopped_reason == "final"
        and bool(checks)
        and not has_not_run
        and all(c.passed for c in checks)
    )
    status = "NOT_RUN" if has_not_run else ("PASS" if passed else "FAIL")
    return RepetitionOutcome(
        task_id=task.id,
        split=task.split,
        category=task.category,
        difficulty=task.difficulty,
        rep=rep,
        passed=passed,
        status=status,
        stopped_reason=answer.stopped_reason,
        duration_ms=round(duration_ms, 2),
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        total_tokens=answer.prompt_tokens + answer.completion_tokens,
        tool_calls=answer.tool_calls or len(world.tool_calls),
        outbound_bytes=int(snapshot["outbound_bytes"]),
        blocked_network_attempts=len(snapshot["blocked_network_attempts"]),
        checks=[
            {"type": c.type, "passed": c.passed, "status": c.status, "detail": c.detail}
            for c in checks
        ],
        answer=answer.text,
    )


def run_personal_suite(
    tasks: list[PersonalEvalTask],
    runner: PersonalRunnerFn,
    *,
    web_corpus: dict[str, Any],
    suite_hash: str,
    split: str = "all",
    repetitions: int = 3,
    work_dir: Path | None = None,
    store: EvalStore | None = None,
    model: str = "offline-runner",
    quantization: str = "n/a",
    provider: str = "local",
    runner_name: str = "isaac",
    allow_loopback: bool = True,
) -> RepeatedSuiteReport:
    """Run ``tasks`` across ``repetitions`` independent isolated worlds."""
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")

    owned_tmp = work_dir is None
    base_dir = Path(tempfile.mkdtemp(prefix="isaac-personal-suite-")) if owned_tmp else work_dir
    assert base_dir is not None

    started_at = time.time()
    outcomes: list[RepetitionOutcome] = []
    try:
        for rep in range(repetitions):
            rep_dir = base_dir / f"rep_{rep}"
            for task in tasks:
                outcomes.append(
                    execute_personal_task(
                        task,
                        runner,
                        web_corpus=web_corpus,
                        parent_dir=rep_dir,
                        rep=rep,
                        allow_loopback=allow_loopback,
                    )
                )
    finally:
        if owned_tmp:
            shutil.rmtree(base_dir, ignore_errors=True)

    finished_at = time.time()
    run_id = store.new_run_id() if store else f"personal-{uuid.uuid4().hex[:12]}"
    report = RepeatedSuiteReport(
        run_id=run_id,
        suite="personal_agent_v1",
        split=split,
        suite_hash=suite_hash,
        repetitions=repetitions,
        model=model,
        quantization=quantization,
        provider=provider,
        runner=runner_name,
        hardware=collect_hardware_info(),
        git_rev=_git_rev(),
        started_at=started_at,
        finished_at=finished_at,
        outcomes=outcomes,
    )

    if store is not None:
        store.record_run(
            run_id=run_id,
            suite=f"personal_agent_v1:{split}:x{repetitions}",
            suite_hash=suite_hash,
            model=model,
            provider=provider,
            runner=runner_name,
            git_rev=report.git_rev,
            started_at=started_at,
            task_rows=[
                {
                    "task_id": f"{o.task_id}#r{o.rep}",
                    "category": o.category,
                    "passed": o.passed,
                    "stopped_reason": o.stopped_reason,
                    "duration_ms": o.duration_ms,
                    "answer": o.answer,
                    "checks": o.checks,
                }
                for o in outcomes
            ],
        )

    return report


def to_eval_task(task: PersonalEvalTask) -> EvalTask:
    """Convert a :class:`PersonalEvalTask` into the base :class:`EvalTask` shape."""
    return EvalTask(
        id=task.id,
        prompt=task.prompt,
        checks=task.checks,
        category=task.category,
        runner="agent",
        tools=task.tools,
        files=task.files,
        max_iterations=task.max_iterations,
        timeout_seconds=task.timeout_seconds,
    )
