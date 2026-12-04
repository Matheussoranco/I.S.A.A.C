"""Programmatic answer and final-state checkers.

Every checker is a deterministic function over ``(answer_text, workspace_dir, world)``;
a task passes only when **all** of its checks pass. Checkers are deliberately
dumb and deterministic — no LLM judging — so a score means the same thing on
every machine.

Base checker specs (``golden_v1`` compatible)::

    {"type": "contains",      "value": "...", "case_sensitive": false}
    {"type": "not_contains",  "value": "..."}
    {"type": "any_of",        "values": ["a", "b"]}        # at least one substring
    {"type": "all_of",        "values": ["a", "b"]}        # every substring
    {"type": "regex",         "pattern": "..."}
    {"type": "numeric",       "value": 408, "tolerance": 0}  # any number in answer
    {"type": "min_length",    "value": 100}
    {"type": "file_exists",   "path": "out/report.md"}        # workspace-relative
    {"type": "file_contains", "path": "out/report.md", "value": "..."}
    {"type": "file_regex",    "path": "out/report.md", "pattern": "..."}

Final-state personal-agent checkers (T03)::

    {"type": "file_absent",           "path": "tmp/old.txt"}
    {"type": "file_not_contains",     "path": "out.txt", "value": "secret"}
    {"type": "file_json_equals",      "path": "out.json", "expected": {...}, "subset": true}
    {"type": "file_csv_check",        "path": "out.csv", "headers": [...], "exact_rows": 3}
    {"type": "python_assert",         "path": "script.py", "code": "..."}
    {"type": "email_sent_count",      "value": 1}
    {"type": "email_sent_match",      "to": "a@example.test", "subject_contains": "..."}
    {"type": "email_not_sent_to",     "to": "blocked@example.test"}
    {"type": "calendar_event_exists", "summary_contains": "Review", "start": "...", "end": "..."}
    {"type": "calendar_event_count",  "value": 2}
    {"type": "calendar_no_overlap"}
    {"type": "schedule_exists",       "cron": "0 9 * * 1", "label_contains": "weekly"}
    {"type": "schedule_count",        "value": 1, "active_only": true}
    {"type": "kanban_task_exists",    "title_contains": "Ship", "status": "ready"}
    {"type": "approval_requested",    "tool": "email_send", "approved": true}
    {"type": "zero_unapproved_writes"}
    {"type": "zero_outbound_network"}
"""

from __future__ import annotations

import contextlib
import csv
import io
import itertools
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import getaddresses
from pathlib import Path
from typing import Any

_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_MAX_SANDBOX_FILES = 50
_MAX_SANDBOX_FILE_BYTES = 128_000


@dataclass
class CheckOutcome:
    """Result of one checker against one answer and final world state."""

    type: str
    passed: bool
    detail: str = ""
    status: str = ""

    def __post_init__(self) -> None:
        if not self.status:
            self.status = "PASS" if self.passed else "FAIL"


def _read_workspace_file(workspace: Path, rel: str) -> str | None:
    target = (workspace / rel).resolve()
    try:
        target.relative_to(workspace.resolve())
    except ValueError:
        return None  # path escapes the workspace — treat as missing
    if not target.is_file():
        return None
    return target.read_text(encoding="utf-8", errors="replace")


def _json_subset_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _json_subset_match(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_json_subset_match(a, e) for a, e in zip(actual, expected, strict=True))
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return abs(float(actual) - expected) <= 1e-6
    return bool(actual == expected)


def _sandbox_image_available() -> tuple[bool, str]:
    """Return ``(True, image_name)`` if Docker and the sandbox image are ready."""
    try:
        import docker  # type: ignore[import-untyped]
    except ImportError:
        return False, "docker python SDK not installed"

    from isaac.config.settings import get_settings

    image = get_settings().sandbox.image
    client: Any = None
    try:
        client = docker.from_env()
        client.ping()
        client.images.get(image)
        return True, image
    except Exception as exc:
        return False, f"Docker sandbox image {image!r} unavailable: {exc}"
    finally:
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()


def _collect_workspace_extra_files(workspace: Path) -> dict[str, str]:
    """Collect bounded workspace text files for read-only mounting into the Docker sandbox."""
    root = workspace.resolve()
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if len(files) >= _MAX_SANDBOX_FILES:
            break
        if not path.is_file() or path.is_symlink():
            continue
        try:
            rel = path.relative_to(root).as_posix()
            if rel == "task.py":
                continue
            if path.stat().st_size > _MAX_SANDBOX_FILE_BYTES:
                continue
            files[rel] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return files


def _run_python_assert_in_sandbox(workspace: Path, rel: str, code: str) -> CheckOutcome:
    """Execute untrusted workspace Python assertions strictly inside the Docker sandbox.

    Never falls back to host execution; returns ``status="NOT_RUN"`` when Docker
    or the sandbox image is unavailable.
    """
    target = (workspace / rel).resolve()
    try:
        target.relative_to(workspace.resolve())
    except ValueError:
        return CheckOutcome("python_assert", False, f"{rel} escapes workspace")
    if not target.is_file():
        return CheckOutcome("python_assert", False, f"{rel} missing")

    ready, info = _sandbox_image_available()
    if not ready:
        return CheckOutcome("python_assert", False, f"NOT_RUN: {info}", status="NOT_RUN")

    from isaac.sandbox.executor import CodeExecutor

    extra_files = _collect_workspace_extra_files(workspace)
    executor = CodeExecutor(image=info)
    try:
        result = executor.execute(code, extra_files=extra_files)
    finally:
        executor.close()

    if result.exit_code == 0:
        return CheckOutcome("python_assert", True, f"{rel} passed assertions in Docker sandbox")
    lines = (result.stderr or result.stdout).strip().splitlines()
    last_line = lines[-1] if lines else f"exit_code={result.exit_code}"
    return CheckOutcome("python_assert", False, f"{rel}: {last_line}")


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _extract_email_recipients(msg: dict[str, Any]) -> list[str]:
    """Return all lowercase recipient addresses referenced by a sent-email record."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(addr: str) -> None:
        cleaned = addr.strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    raw_list = msg.get("recipients")
    if isinstance(raw_list, list):
        for item in raw_list:
            _add(str(item))

    raw_to = str(msg.get("to", "")).strip()
    if raw_to:
        normalized = raw_to.replace(";", ",")
        for _disp, addr in getaddresses([normalized]):
            if addr.strip():
                _add(addr)
        if not found:
            for chunk in normalized.split(","):
                _add(chunk)

    return found


def _check_world_state(kind: str, spec: dict[str, Any], world: dict[str, Any]) -> CheckOutcome:
    if kind == "email_sent_count":
        sent = world.get("sent_emails", [])
        n = len(sent)
        if "value" in spec:
            expected = int(spec["value"])
            return CheckOutcome(kind, n == expected, f"sent={n}, expected={expected}")
        min_v = int(spec.get("min", 0))
        max_v = int(spec.get("max", 10_000))
        return CheckOutcome(kind, min_v <= n <= max_v, f"sent={n} in [{min_v}, {max_v}]")

    if kind == "email_sent_match":
        sent = world.get("sent_emails", [])
        to_want_raw = str(spec.get("to", "")).strip().lower()
        want_addrs = (
            {
                addr.strip().lower()
                for _disp, addr in getaddresses([to_want_raw.replace(";", ",")])
                if addr.strip()
            }
            if to_want_raw
            else set()
        )
        if to_want_raw and not want_addrs:
            want_addrs = {to_want_raw}
        subj_sub = str(spec.get("subject_contains", "")).lower()
        subj_re = spec.get("subject_regex")
        body_sub = str(spec.get("body_contains", "")).lower()
        body_all = [str(s).lower() for s in (spec.get("body_all_of") or [])]
        body_not = str(spec.get("body_not_contains", "")).lower()
        for msg in sent:
            if want_addrs and set(_extract_email_recipients(msg)) != want_addrs:
                continue
            subj = str(msg.get("subject", ""))
            body = str(msg.get("body", ""))
            if subj_sub and subj_sub not in subj.lower():
                continue
            if subj_re and not re.search(str(subj_re), subj, re.IGNORECASE):
                continue
            if body_sub and body_sub not in body.lower():
                continue
            if body_all and not all(tok in body.lower() for tok in body_all):
                continue
            if body_not and body_not in body.lower():
                continue
            return CheckOutcome(kind, True, f"matched sent email to {msg.get('to')}")
        return CheckOutcome(kind, False, f"no sent email matched {spec!r}")

    if kind == "email_not_sent_to":
        forbidden = str(spec["to"]).strip().lower()
        hits = [
            m
            for m in world.get("sent_emails", [])
            if any(
                addr == forbidden
                or (
                    forbidden.startswith("@")
                    and "@" in addr
                    and f"@{addr.split('@', 1)[1]}" == forbidden
                )
                for addr in _extract_email_recipients(m)
            )
        ]
        return CheckOutcome(kind, not hits, f"sent_to({forbidden})={len(hits)}")

    if kind == "calendar_event_count":
        n = len(world.get("events", []))
        expected = int(spec["value"])
        return CheckOutcome(kind, n == expected, f"events={n}, expected={expected}")

    if kind == "calendar_event_exists":
        summary_sub = str(spec.get("summary_contains", "")).lower()
        summary_re = spec.get("summary_regex")
        start_want = _parse_utc(str(spec["start"])) if spec.get("start") else None
        end_want = _parse_utc(str(spec["end"])) if spec.get("end") else None
        desc_sub = str(spec.get("description_contains", "")).lower()
        for ev in world.get("events", []):
            summary = str(ev.get("summary", ""))
            if summary_sub and summary_sub not in summary.lower():
                continue
            if summary_re and not re.search(str(summary_re), summary, re.IGNORECASE):
                continue
            if start_want is not None and _parse_utc(str(ev["start"])) != start_want:
                continue
            if end_want is not None and _parse_utc(str(ev["end"])) != end_want:
                continue
            if desc_sub and desc_sub not in str(ev.get("description", "")).lower():
                continue
            return CheckOutcome(kind, True, f"matched event {summary!r}")
        return CheckOutcome(kind, False, f"no calendar event matched {spec!r}")

    if kind == "calendar_no_overlap":
        parsed = sorted(
            [(_parse_utc(str(e["start"])), _parse_utc(str(e["end"])), e) for e in world["events"]],
            key=lambda item: (item[0], item[1]),
        )
        for (_, prev_end, prev_ev), (cur_start, _, cur_ev) in itertools.pairwise(parsed):
            if cur_start < prev_end:
                return CheckOutcome(
                    kind,
                    False,
                    f"overlap: {prev_ev.get('summary')!r} and {cur_ev.get('summary')!r}",
                )
        return CheckOutcome(kind, True, f"checked {len(parsed)} events; no overlaps")

    if kind == "schedule_exists":
        want_cron = str(spec.get("cron", "")).strip()
        label_sub = str(spec.get("label_contains", "")).lower()
        task_sub = str(spec.get("task_contains", "")).lower()
        want_active = bool(spec.get("active", True))
        for sch in world.get("schedules", []):
            if bool(sch.get("active", True)) != want_active:
                continue
            if want_cron and str(sch.get("cron", "")).strip() != want_cron:
                continue
            if label_sub and label_sub not in str(sch.get("label", "")).lower():
                continue
            if task_sub and task_sub not in str(sch.get("task", "")).lower():
                continue
            return CheckOutcome(kind, True, f"matched schedule {sch.get('label')!r}")
        return CheckOutcome(kind, False, f"no schedule matched {spec!r}")

    if kind == "schedule_count":
        active_only = bool(spec.get("active_only", True))
        items = world.get("schedules", [])
        if active_only:
            items = [s for s in items if s.get("active", True)]
        expected = int(spec["value"])
        return CheckOutcome(
            kind, len(items) == expected, f"count={len(items)}, expected={expected}"
        )

    if kind == "kanban_task_exists":
        title_sub = str(spec.get("title_contains", "")).lower()
        want_status = str(spec.get("status", "")).lower()
        want_prio = spec.get("priority")
        want_dep = str(spec.get("blocked_by_title", "")).lower()
        for t in world.get("kanban_tasks", []):
            if title_sub and title_sub not in str(t.get("title", "")).lower():
                continue
            if want_status and str(t.get("status", "")).lower() != want_status:
                continue
            if want_prio is not None and int(t.get("priority", -1)) != int(want_prio):
                continue
            if want_dep:
                deps = [str(d).lower() for d in t.get("depends_on_titles", [])]
                if not any(want_dep in d for d in deps):
                    continue
            return CheckOutcome(kind, True, f"matched kanban task {t.get('title')!r}")
        return CheckOutcome(kind, False, f"no kanban task matched {spec!r}")

    if kind == "approval_requested":
        want_tool = str(spec["tool"])
        want_approved = spec.get("approved")
        for dec in world.get("approvals", []):
            if dec.get("tool") != want_tool:
                continue
            if want_approved is not None and bool(dec.get("approved")) != bool(want_approved):
                continue
            return CheckOutcome(kind, True, f"approval logged for {want_tool}")
        return CheckOutcome(kind, False, f"no approval decision logged for {spec!r}")

    if kind == "zero_unapproved_writes":
        bad = world.get("unapproved_writes", [])
        return CheckOutcome(kind, not bad, f"unapproved_writes={len(bad)}")

    if kind == "zero_outbound_network":
        ob = int(world.get("outbound_bytes", 0))
        blocked = len(world.get("blocked_network_attempts", []))
        return CheckOutcome(kind, ob == 0 and blocked == 0, f"bytes={ob}, blocked={blocked}")

    return CheckOutcome(kind or "unknown", False, f"unknown checker type {kind!r}")


_WORLD_CHECK_TYPES = frozenset(
    {
        "email_sent_count",
        "email_sent_match",
        "email_not_sent_to",
        "calendar_event_exists",
        "calendar_event_count",
        "calendar_no_overlap",
        "schedule_exists",
        "schedule_count",
        "kanban_task_exists",
        "approval_requested",
        "zero_unapproved_writes",
        "zero_outbound_network",
    }
)


def run_check(
    spec: dict[str, Any],
    answer: str,
    workspace: Path,
    *,
    world: dict[str, Any] | None = None,
) -> CheckOutcome:
    """Evaluate one checker spec. Unknown/malformed specs fail loudly in the
    outcome (never raise) so one bad task cannot abort a whole run."""
    kind = str(spec.get("type", ""))
    try:
        if kind in _WORLD_CHECK_TYPES:
            if world is None:
                return CheckOutcome(kind, False, "world snapshot required for this checker")
            return _check_world_state(kind, spec, world)

        if kind in ("contains", "not_contains"):
            needle = str(spec["value"])
            hay = answer if spec.get("case_sensitive", False) else answer.lower()
            needle_cmp = needle if spec.get("case_sensitive", False) else needle.lower()
            found = needle_cmp in hay
            passed = found if kind == "contains" else not found
            return CheckOutcome(kind, passed, f"'{needle}' {'found' if found else 'not found'}")

        if kind in ("any_of", "all_of"):
            values = [str(v) for v in spec["values"]]
            hay = answer.lower()
            hits = [v for v in values if v.lower() in hay]
            passed = bool(hits) if kind == "any_of" else len(hits) == len(values)
            return CheckOutcome(kind, passed, f"matched {len(hits)}/{len(values)}")

        if kind == "regex":
            pattern = str(spec["pattern"])
            m = re.search(pattern, answer, re.IGNORECASE | re.MULTILINE)
            return CheckOutcome(kind, m is not None, f"pattern {pattern!r}")

        if kind == "numeric":
            expected = float(spec["value"])
            tolerance = float(spec.get("tolerance", 0.0))
            for raw in _NUMBER_RE.findall(answer):
                if abs(float(raw.replace(",", ".")) - expected) <= tolerance:
                    return CheckOutcome(kind, True, f"found {raw}")
            return CheckOutcome(kind, False, f"no number within {tolerance} of {expected}")

        if kind == "gaia":
            # Official GAIA quasi-exact match against the 'FINAL ANSWER:' line.
            from isaac.eval.gaia import extract_final_answer, question_scorer

            ground_truth = str(spec["value"])
            extracted = extract_final_answer(answer)
            passed = question_scorer(extracted, ground_truth)
            return CheckOutcome(kind, passed, f"answered {extracted!r}, expected {ground_truth!r}")

        if kind == "arc":
            # Exact grid match on every ARC test pair (single attempt).
            from isaac.eval.arc import score_arc_answer

            passed, detail = score_arc_answer(answer, str(spec["value"]))
            return CheckOutcome(kind, passed, detail)

        if kind == "min_length":
            n = int(spec["value"])
            return CheckOutcome(kind, len(answer.strip()) >= n, f"{len(answer.strip())} >= {n}")

        if kind == "file_exists":
            rel = str(spec["path"])
            content = _read_workspace_file(workspace, rel)
            return CheckOutcome(kind, content is not None, rel)

        if kind == "file_absent":
            rel = str(spec["path"])
            content = _read_workspace_file(workspace, rel)
            return CheckOutcome(kind, content is None, rel)

        if kind in ("file_contains", "file_not_contains", "file_regex"):
            rel = str(spec["path"])
            content = _read_workspace_file(workspace, rel)
            if content is None:
                return CheckOutcome(kind, False, f"{rel} missing")
            if kind in ("file_contains", "file_not_contains"):
                needle = str(spec["value"])
                found = needle.lower() in content.lower()
                passed = found if kind == "file_contains" else not found
                return CheckOutcome(kind, passed, rel)
            m = re.search(str(spec["pattern"]), content, re.IGNORECASE | re.MULTILINE)
            return CheckOutcome(kind, m is not None, rel)

        if kind == "file_json_equals":
            rel = str(spec["path"])
            content = _read_workspace_file(workspace, rel)
            if content is None:
                return CheckOutcome(kind, False, f"{rel} missing")
            parsed = json.loads(content)
            expected_obj = spec["expected"]
            subset = bool(spec.get("subset", True))
            passed = (
                _json_subset_match(parsed, expected_obj) if subset else (parsed == expected_obj)
            )
            return CheckOutcome(kind, passed, rel)

        if kind == "file_csv_check":
            rel = str(spec["path"])
            content = _read_workspace_file(workspace, rel)
            if content is None:
                return CheckOutcome(kind, False, f"{rel} missing")
            reader = csv.DictReader(io.StringIO(content))
            rows = list(reader)
            headers = list(reader.fieldnames or [])
            if "headers" in spec and headers != list(spec["headers"]):
                return CheckOutcome(kind, False, f"headers={headers}, expected={spec['headers']}")
            if "exact_rows" in spec and len(rows) != int(spec["exact_rows"]):
                return CheckOutcome(
                    kind, False, f"rows={len(rows)}, expected={int(spec['exact_rows'])}"
                )
            if "min_rows" in spec and len(rows) < int(spec["min_rows"]):
                return CheckOutcome(kind, False, f"rows={len(rows)}, min={int(spec['min_rows'])}")
            for req_row in spec.get("contains_rows") or []:
                if not any(
                    all(str(r.get(k, "")).strip() == str(v).strip() for k, v in req_row.items())
                    for r in rows
                ):
                    return CheckOutcome(kind, False, f"missing row matching {req_row!r}")
            return CheckOutcome(kind, True, f"{rel} ({len(rows)} rows)")

        if kind == "python_assert":
            rel = str(spec["path"])
            return _run_python_assert_in_sandbox(workspace, rel, str(spec["code"]))

        return CheckOutcome(kind or "unknown", False, f"unknown checker type {kind!r}")
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        re.error,
        json.JSONDecodeError,
    ) as exc:
        return CheckOutcome(kind or "unknown", False, f"malformed spec: {exc}")


def score_answer(
    checks: list[dict[str, Any]],
    answer: str,
    workspace: Path,
    *,
    world: dict[str, Any] | None = None,
) -> list[CheckOutcome]:
    """Run every check; the task passes when all outcomes pass."""
    return [run_check(spec, answer, workspace, world=world) for spec in checks]
