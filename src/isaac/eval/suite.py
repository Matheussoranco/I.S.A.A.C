
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalTask:

    id: str
    prompt: str
    checks: list[dict] = field(default_factory=list)
    category: str = "general"
    runner: str = "agent"
    tools: list[str] | None = None
    files: dict[str, str] = field(default_factory=dict)
    file_paths: dict[str, str] = field(default_factory=dict)
    """Binary attachments: {workspace-relative dest: absolute source path}.
    Copied (not inlined) into the workspace before the run — used by dataset
    adapters (e.g. GAIA) whose tasks ship xlsx/pdf/png/mp3 files."""
    workspace: Path | None = None
    max_iterations: int = 12
    timeout_seconds: float = 300.0


def load_suite(path: str | Path) -> list[EvalTask]:
    p = Path(path)
    tasks: list[EvalTask] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p.name}:{lineno}: invalid JSON — {exc}") from exc
        if not obj.get("id") or not obj.get("prompt") or not obj.get("checks"):
            raise ValueError(f"{p.name}:{lineno}: 'id', 'prompt', and 'checks' are required")
        if obj["id"] in seen:
            raise ValueError(f"{p.name}:{lineno}: duplicate task id '{obj['id']}'")
        seen.add(obj["id"])
        tasks.append(
            EvalTask(
                id=str(obj["id"]),
                prompt=str(obj["prompt"]),
                checks=list(obj["checks"]),
                category=str(obj.get("category", "general")),
                runner=str(obj.get("runner", "agent")),
                tools=list(obj["tools"]) if obj.get("tools") else None,
                files={str(k): str(v) for k, v in (obj.get("files") or {}).items()},
                file_paths={str(k): str(v) for k, v in (obj.get("file_paths") or {}).items()},
                max_iterations=int(obj.get("max_iterations", 12)),
                timeout_seconds=float(obj.get("timeout_seconds", 300.0)),
            )
        )
    if not tasks:
        raise ValueError(f"{p}: suite contains no tasks")
    return tasks


def suite_hash(tasks: list[EvalTask]) -> str:
    entries = []
    for t in sorted(tasks, key=lambda t: t.id):
        entry: dict = {
            "id": t.id,
            "prompt": t.prompt,
            "checks": t.checks,
            "files": t.files,
        }
        if t.file_paths:
            entry["file_paths"] = sorted(t.file_paths)
        entries.append(entry)
    canonical = json.dumps(entries, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
