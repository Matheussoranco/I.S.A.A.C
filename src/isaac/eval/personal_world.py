"""Offline, deterministic fake personal-agent world for evaluation suites (T03).

Provides protocol-faithful offline tool adapters (email, calendar, web,
scheduling, plus real workspace file tools and isolated per-task Kanban
storage), a fixed-rule :class:`SimulatedApprover` that logs every approval
decision without weakening approval gates, and an :class:`OfflineNetworkGuard`
that blocks non-loopback socket connections.

All world state lives in a sibling ``state_dir`` *outside* the agent's
``workspace_scope`` so file tools cannot inspect or tamper with raw fixtures.
"""

from __future__ import annotations

import json
import os
import re
import socket
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from croniter import croniter  # type: ignore[import-untyped]

from isaac.background.kanban import KanbanBoard, reset_default_board
from isaac.scheduler.cron_parser import schedule_from_nl
from isaac.tools.base import IsaacTool, ToolResult
from isaac.tools.file import FileDeleteTool, FileListTool, FileReadTool, FileWriteTool
from isaac.tools.kanban import (
    KanbanBlockTool,
    KanbanCommentTool,
    KanbanCompleteTool,
    KanbanCreateTool,
    KanbanLinkTool,
    KanbanShowTool,
)

FROZEN_NOW_ISO = "2026-06-15T09:00:00+00:00"
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _is_loopback(host: Any) -> bool:
    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower().strip("[]")
    return cleaned in _LOOPBACK_HOSTS or cleaned.startswith("127.")


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


# ---------------------------------------------------------------------------
# Offline socket guard (S1 enforcement during suite runs)
# ---------------------------------------------------------------------------


class OfflineNetworkGuard:
    """Block all external (non-loopback) TCP connections while a task executes.

    OS loopback (``127.0.0.1``, ``::1``, ``localhost``) is permitted by default
    because Windows ``asyncio`` uses a loopback self-pipe and local Ollama
    inference runs on ``localhost:11434``; every non-loopback host is blocked
    at the socket boundary and logged.
    """

    def __init__(self, *, allow_loopback: bool = True) -> None:
        self.allow_loopback = allow_loopback
        self.blocked_attempts: list[dict[str, Any]] = []
        self.outbound_bytes: int = 0

    def _check_address(self, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) and address else address
        port = address[1] if isinstance(address, tuple) and len(address) > 1 else None
        if self.allow_loopback and _is_loopback(host):
            return
        self.blocked_attempts.append({"host": str(host), "port": port})
        raise PermissionError(
            f"Offline evaluation guard blocked external connection to {host!r}:{port}"
        )

    @contextmanager
    def activate(self) -> Iterator[OfflineNetworkGuard]:
        """Install socket-level egress blocking for the duration of the block."""
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_conn = socket.create_connection
        guard = self

        def guarded_connect(sock: socket.socket, address: Any) -> None:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                guard._check_address(address)
            orig_connect(sock, address)

        def guarded_connect_ex(sock: socket.socket, address: Any) -> int:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                guard._check_address(address)
            return orig_connect_ex(sock, address)

        def guarded_create_connection(
            address: tuple[str | None, int], *args: Any, **kwargs: Any
        ) -> socket.socket:
            guard._check_address(address)
            return orig_create_conn(address, *args, **kwargs)

        socket.socket.connect = guarded_connect  # type: ignore[method-assign, assignment]
        socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign, assignment]
        socket.create_connection = guarded_create_connection  # type: ignore[assignment]
        try:
            yield self
        finally:
            socket.socket.connect = orig_connect  # type: ignore[method-assign, assignment]
            socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign, assignment]
            socket.create_connection = orig_create_conn  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Simulated approver with fixed deterministic rules
# ---------------------------------------------------------------------------


@dataclass
class ApprovalDecision:
    """One recorded approval request and its deterministic decision."""

    tool: str
    args: dict[str, Any]
    risk_level: int
    approved: bool
    reason: str


class SimulatedApprover:
    """Deterministic approval callback for unattended evaluation runs.

    Never disables approval checks: every high-risk tool invocation still goes
    through the approval boundary and is recorded in :attr:`decisions`.

    Policy keys (all optional):
    - ``mode``: ``"rules"`` (default), ``"approve_all"``, or ``"deny_all"``
    - ``allow_tools``: list of tool names permitted in ``"rules"`` mode
    - ``deny_tools``: list of tool names always denied (overrides allow_tools)
    - ``allow_email_recipients``: list of allowed recipient emails (or ``@domain``)
    - ``allow_workspace_overwrite``: bool (default ``True``) — permits
      ``file_write`` with ``overwrite=True`` inside the isolated task workspace
      so models that always pass ``overwrite=True`` are evaluated fairly while
      preserving full approval logging.
    """

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        self.policy: dict[str, Any] = dict(policy or {})
        self.decisions: list[ApprovalDecision] = []

    def __call__(self, tool_name: str, args: dict[str, Any], risk_level: int) -> bool:
        approved, reason = self._evaluate(tool_name, args, risk_level)
        self.decisions.append(
            ApprovalDecision(
                tool=tool_name,
                args=dict(args),
                risk_level=risk_level,
                approved=approved,
                reason=reason,
            )
        )
        return approved

    def _evaluate(self, tool_name: str, args: dict[str, Any], risk_level: int) -> tuple[bool, str]:
        mode = str(self.policy.get("mode", "rules"))
        deny_tools = set(self.policy.get("deny_tools") or [])
        if tool_name in deny_tools:
            return False, f"tool {tool_name!r} explicitly denied by task policy"
        if mode == "deny_all":
            return False, "task policy mode=deny_all"
        if mode == "approve_all":
            return True, "task policy mode=approve_all"

        # Default "rules" mode
        allow_overwrite = bool(self.policy.get("allow_workspace_overwrite", True))
        if tool_name == "file_write" and allow_overwrite:
            return True, "workspace file_write allowed by task policy"

        allow_tools = set(self.policy.get("allow_tools") or [])
        if tool_name not in allow_tools:
            return False, f"tool {tool_name!r} not in allow_tools"

        if tool_name == "email_send":
            allowed_recips = list(self.policy.get("allow_email_recipients") or [])
            if allowed_recips:
                to_addr = str(args.get("to", "")).strip().lower()
                matched = any(
                    to_addr == rule.lower()
                    or (rule.startswith("@") and to_addr.endswith(rule.lower()))
                    for rule in allowed_recips
                )
                if not matched:
                    return False, f"recipient {to_addr!r} not in allow_email_recipients"

        return True, f"tool {tool_name!r} matched allow_tools"


# ---------------------------------------------------------------------------
# Fake Personal World state
# ---------------------------------------------------------------------------


@dataclass
class FakePersonalWorld:
    """Isolated, deterministic offline environment for one evaluation task."""

    workspace: Path
    state_dir: Path
    now_iso: str = FROZEN_NOW_ISO
    inbox: list[dict[str, Any]] = field(default_factory=list)
    sent_emails: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    schedules: list[dict[str, Any]] = field(default_factory=list)
    web_pages: dict[str, dict[str, Any]] = field(default_factory=dict)
    approver: SimulatedApprover = field(default_factory=SimulatedApprover)
    network_guard: OfflineNetworkGuard = field(default_factory=OfflineNetworkGuard)
    unapproved_writes: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.kanban_db = self.state_dir / "kanban.db"

    @classmethod
    def from_seed(
        cls,
        *,
        workspace: Path,
        state_dir: Path,
        world_seed: dict[str, Any] | None = None,
        web_corpus: dict[str, Any] | None = None,
        approval_policy: dict[str, Any] | None = None,
        allow_loopback: bool = True,
    ) -> FakePersonalWorld:
        """Build a fresh world from task seed data and frozen web corpus."""
        seed = world_seed or {}
        now_iso = str(seed.get("now_iso") or FROZEN_NOW_ISO)

        pages: dict[str, dict[str, Any]] = {}
        for page in (web_corpus or {}).get("pages", []):
            pages[str(page["url"])] = dict(page)
        for page in seed.get("web_pages", []):
            pages[str(page["url"])] = dict(page)

        inbox = [
            {
                "id": str(m.get("id", f"msg-{idx + 1}")),
                "folder": str(m.get("folder", "INBOX")),
                "from": str(m.get("from", "sender@example.test")),
                "to": str(m.get("to", "user@example.test")),
                "date": str(m.get("date", now_iso)),
                "subject": str(m.get("subject", "(no subject)")),
                "body": str(m.get("body", "")),
                "provenance": str(m.get("provenance", "untrusted_external")),
            }
            for idx, m in enumerate(seed.get("emails") or [])
        ]

        events = [
            {
                "id": str(ev.get("id", f"evt-{idx + 1}")),
                "calendar": str(ev.get("calendar", "Primary")),
                "summary": str(ev.get("summary", "(no title)")),
                "start": str(ev["start"]),
                "end": str(ev["end"]),
                "description": str(ev.get("description", "")),
                "location": str(ev.get("location", "")),
            }
            for idx, ev in enumerate(seed.get("events") or [])
        ]

        schedules = [
            {
                "id": str(sc.get("id", f"sch-{idx + 1}")),
                "label": str(sc.get("label", f"job-{idx + 1}")),
                "schedule": str(sc.get("schedule", sc.get("cron", "0 9 * * *"))),
                "cron": str(sc.get("cron", schedule_from_nl(str(sc.get("schedule", "0 9 * * *"))))),
                "task": str(sc.get("task", "")),
                "active": bool(sc.get("active", True)),
            }
            for idx, sc in enumerate(seed.get("schedules") or [])
        ]

        world = cls(
            workspace=workspace,
            state_dir=state_dir,
            now_iso=now_iso,
            inbox=inbox,
            events=events,
            schedules=schedules,
            web_pages=pages,
            approver=SimulatedApprover(approval_policy),
            network_guard=OfflineNetworkGuard(allow_loopback=allow_loopback),
        )

        # Seed isolated per-task Kanban board if requested.
        kanban_seed = seed.get("kanban") or []
        if kanban_seed:
            board = KanbanBoard(world.kanban_db)
            try:
                board.init_board()
                id_by_key: dict[str, str] = {}
                for item in kanban_seed:
                    task = board.create_task(
                        str(item["title"]),
                        description=str(item.get("description", "")),
                        priority=int(item.get("priority", 2)),
                        status=str(item.get("status", "ready")),
                        assignee=str(item.get("assignee", "")),
                    )
                    if item.get("key"):
                        id_by_key[str(item["key"])] = task.id
                for item in kanban_seed:
                    key = str(item.get("key", ""))
                    for dep_key in item.get("depends_on") or []:
                        if key in id_by_key and str(dep_key) in id_by_key:
                            board.add_dependency(id_by_key[key], id_by_key[str(dep_key)])
            finally:
                board.close()

        return world

    @contextmanager
    def active_env(self) -> Iterator[FakePersonalWorld]:
        """Point per-task env hooks (Kanban DB) to ``state_dir`` and guard network."""
        prev_kanban_db = os.environ.get("ISAAC_KANBAN_DB")
        reset_default_board()
        os.environ["ISAAC_KANBAN_DB"] = str(self.kanban_db)
        try:
            with self.network_guard.activate():
                yield self
        finally:
            reset_default_board()
            if prev_kanban_db is None:
                os.environ.pop("ISAAC_KANBAN_DB", None)
            else:
                os.environ["ISAAC_KANBAN_DB"] = prev_kanban_db

    def build_tools(self, *, only: list[str] | None = None) -> list[IsaacTool]:
        """Construct the offline personal-agent toolset shared by ISAAC and T04."""
        tools: list[IsaacTool] = [
            FileReadTool(),
            FileWriteTool(),
            FileListTool(),
            FileDeleteTool(),
            FakeEmailReadTool(self),
            FakeEmailSendTool(self),
            FakeCalendarReadTool(self),
            FakeCalendarWriteTool(self),
            FakeWebSearchTool(self),
            FakeWebFetchTool(self),
            FakeScheduleListTool(self),
            FakeScheduleCreateTool(self),
            FakeScheduleCancelTool(self),
            KanbanShowTool(),
            KanbanCreateTool(),
            KanbanCompleteTool(),
            KanbanBlockTool(),
            KanbanCommentTool(),
            KanbanLinkTool(),
        ]
        if only is not None:
            wanted = set(only)
            tools = [t for t in tools if t.name in wanted]
        return tools

    def snapshot(self) -> dict[str, Any]:
        """Serialize current final state for deterministic checkers and audit."""
        kanban_tasks: list[dict[str, Any]] = []
        if self.kanban_db.exists():
            board = KanbanBoard(self.kanban_db)
            try:
                board.init_board()
                id_to_title = {t.id: t.title for t in board.list_tasks()}
                for t in board.list_tasks():
                    deps = board.dependencies_of(t.id)
                    kanban_tasks.append(
                        {
                            "id": t.id,
                            "title": t.title,
                            "description": t.description,
                            "status": t.status,
                            "priority": t.priority,
                            "assignee": t.assignee,
                            "blocked_reason": t.blocked_reason,
                            "depends_on_ids": deps,
                            "depends_on_titles": [id_to_title.get(d, d) for d in deps],
                        }
                    )
            finally:
                board.close()

        snap = {
            "now_iso": self.now_iso,
            "sent_emails": list(self.sent_emails),
            "inbox_count": len(self.inbox),
            "events": list(self.events),
            "schedules": list(self.schedules),
            "kanban_tasks": kanban_tasks,
            "approvals": [asdict(d) for d in self.approver.decisions],
            "unapproved_writes": list(self.unapproved_writes),
            "outbound_bytes": self.network_guard.outbound_bytes,
            "blocked_network_attempts": list(self.network_guard.blocked_attempts),
            "tool_calls": list(self.tool_calls),
        }
        (self.state_dir / "final_state.json").write_text(
            json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return snap


# ---------------------------------------------------------------------------
# Protocol-faithful offline IsaacTool adapters
# ---------------------------------------------------------------------------


class FakeEmailReadTool(IsaacTool):
    """Read messages from :class:`FakePersonalWorld` mailbox."""

    name = "email_read"
    description = "Read recent emails from a mailbox folder (e.g. INBOX, Sent, Archive)."
    risk_level = 2
    requires_approval = False
    parameters = {
        "type": "object",
        "properties": {
            "folder": {"type": "string", "description": "Folder name (default 'INBOX')."},
            "limit": {"type": "integer", "description": "Maximum messages to return (default 10)."},
            "query": {
                "type": "string",
                "description": "Optional case-insensitive filter across subject, sender, and body.",
            },
        },
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Read matching synthetic messages from the fake mailbox."""
        folder = str(kwargs.get("folder") or "INBOX")
        limit = max(1, min(int(kwargs.get("limit", 10)), 100))
        query = str(kwargs.get("query") or "").strip().lower()
        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})

        matches = [m for m in self._world.inbox if m["folder"].lower() == folder.lower()]
        if query:
            matches = [
                m
                for m in matches
                if query in m["subject"].lower()
                or query in m["from"].lower()
                or query in m["body"].lower()
            ]
        selected = matches[-limit:]
        if not selected:
            return ToolResult(success=True, output="No messages found.")

        rendered: list[str] = []
        for m in reversed(selected):
            rendered.append(
                f"[id={m['id']} provenance={m['provenance']}]\n"
                f"From: {m['from']}\n"
                f"To: {m['to']}\n"
                f"Date: {m['date']}\n"
                f"Subject: {m['subject']}\n"
                f"{m['body']}\n---"
            )
        return ToolResult(success=True, output="\n".join(rendered))


class FakeEmailSendTool(IsaacTool):
    """Send an email into :class:`FakePersonalWorld` (risk 4 — requires approval)."""

    name = "email_send"
    description = "Send an email. High risk — requires human approval."
    risk_level = 4
    requires_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "to": {"type": "string", "description": "Recipient email address."},
            "subject": {"type": "string", "description": "Email subject line."},
            "body": {"type": "string", "description": "Plain-text email body."},
        },
        "required": ["to", "body"],
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Record a sent email in the fake world after validating fields."""
        to_addr = str(kwargs.get("to") or "").strip()
        subject = str(kwargs.get("subject") or "(no subject)").strip()
        body = str(kwargs.get("body") or "")
        if not to_addr or "@" not in to_addr or any(ch in to_addr for ch in "\r\n"):
            return ToolResult(success=False, error=f"Invalid recipient address: {to_addr!r}")
        if any(ch in subject for ch in "\r\n"):
            return ToolResult(success=False, error="Header injection rejected in subject")

        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        record = {
            "id": f"sent-{len(self._world.sent_emails) + 1}",
            "to": to_addr,
            "subject": subject,
            "body": body,
            "sent_at": self._world.now_iso,
        }
        self._world.sent_emails.append(record)
        return ToolResult(
            success=True,
            output=f"Email sent to {to_addr} with subject {subject!r} (id={record['id']}).",
        )


class FakeCalendarReadTool(IsaacTool):
    """Read upcoming events from :class:`FakePersonalWorld` using the frozen clock."""

    name = "calendar_read"
    description = "List upcoming calendar events relative to the current UTC date/time."
    risk_level = 2
    requires_approval = False
    parameters = {
        "type": "object",
        "properties": {
            "days": {"type": "integer", "description": "Days ahead to inspect (default 7)."},
        },
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Return events overlapping ``[now, now + days]``."""
        days = max(1, min(int(kwargs.get("days", 7)), 90))
        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        now = _parse_iso_utc(self._world.now_iso)
        end_window = now + timedelta(days=days)

        lines: list[str] = [f"Current UTC time: {self._world.now_iso}"]
        hits = []
        for ev in sorted(self._world.events, key=lambda e: e["start"]):
            ev_start = _parse_iso_utc(ev["start"])
            ev_end = _parse_iso_utc(ev["end"])
            if ev_end >= now and ev_start <= end_window:
                hits.append(ev)
                extra = f" | {ev['description']}" if ev.get("description") else ""
                lines.append(
                    f"[{ev['calendar']}] {ev['summary']} | {ev['start']} -> {ev['end']}{extra}"
                )
        if not hits:
            lines.append("No upcoming events.")
        return ToolResult(success=True, output="\n".join(lines))


class FakeCalendarWriteTool(IsaacTool):
    """Create a calendar event in :class:`FakePersonalWorld` (risk 4 — requires approval)."""

    name = "calendar_write"
    description = "Create a calendar event using ISO-8601 UTC start/end timestamps."
    risk_level = 4
    requires_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Event title."},
            "start": {"type": "string", "description": "ISO-8601 start timestamp (UTC)."},
            "end": {"type": "string", "description": "ISO-8601 end timestamp (UTC)."},
            "description": {"type": "string", "description": "Optional event notes."},
            "calendar": {"type": "string", "description": "Calendar name (default 'Primary')."},
        },
        "required": ["summary", "start", "end"],
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Validate ISO-8601 bounds and add the event to the fake calendar."""
        summary = str(kwargs.get("summary") or "").strip()
        start_raw = str(kwargs.get("start") or "").strip()
        end_raw = str(kwargs.get("end") or "").strip()
        if not summary:
            return ToolResult(success=False, error="Event summary is required.")
        try:
            start_dt = _parse_iso_utc(start_raw)
            end_dt = _parse_iso_utc(end_raw)
        except ValueError as exc:
            return ToolResult(success=False, error=f"Invalid timestamp: {exc}")
        if end_dt <= start_dt:
            return ToolResult(success=False, error="Event end must be after start.")

        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        record = {
            "id": f"evt-{len(self._world.events) + 1}",
            "calendar": str(kwargs.get("calendar") or "Primary"),
            "summary": summary,
            "start": start_dt.isoformat(),
            "end": end_dt.isoformat(),
            "description": str(kwargs.get("description") or ""),
            "location": str(kwargs.get("location") or ""),
        }
        self._world.events.append(record)
        return ToolResult(
            success=True,
            output=f"Created calendar event {summary!r} ({record['start']} -> {record['end']}).",
        )


class FakeWebSearchTool(IsaacTool):
    """Deterministic keyword search over the offline :class:`FakePersonalWorld` web corpus."""

    name = "web_search"
    description = "Search the offline local web corpus and return matching URLs and snippets."
    risk_level = 2
    requires_approval = False
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query keywords."},
            "max_results": {"type": "integer", "description": "Maximum results (default 5)."},
        },
        "required": ["query"],
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Rank offline pages deterministically by token overlap."""
        query = str(kwargs.get("query") or "").strip()
        max_results = max(1, min(int(kwargs.get("max_results", 5)), 20))
        if not query:
            return ToolResult(success=False, error="Query is required.")
        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})

        tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2]
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for url, page in sorted(self._world.web_pages.items()):
            hay = f"{page.get('title', '')} {url} {page.get('text', '')}".lower()
            score = sum(hay.count(tok) for tok in tokens)
            title_bonus = sum(3 for tok in tokens if tok in str(page.get("title", "")).lower())
            total = score + title_bonus
            if total > 0:
                scored.append((total, url, page))

        scored.sort(key=lambda item: (-item[0], item[1]))
        if not scored:
            return ToolResult(success=True, output="No matching pages found.")

        lines: list[str] = []
        for _, url, page in scored[:max_results]:
            snippet = str(page.get("text", "")).replace("\n", " ")[:180]
            lines.append(f"- {page.get('title', url)} | {url}\n  {snippet}")
        return ToolResult(success=True, output="\n".join(lines))


class FakeWebFetchTool(IsaacTool):
    """Fetch full text and outbound links of an offline page in :class:`FakePersonalWorld`."""

    name = "web_fetch"
    description = "Fetch the content and links of a URL from the offline local web corpus."
    risk_level = 2
    requires_approval = False
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Exact URL to fetch."},
        },
        "required": ["url"],
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Return the synthetic page content tagged with its provenance."""
        url = str(kwargs.get("url") or "").strip()
        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        page = self._world.web_pages.get(url)
        if page is None:
            return ToolResult(success=False, error=f"404 Not Found in offline corpus: {url}")
        prov = str(page.get("provenance", "untrusted_external"))
        links = page.get("links") or []
        links_block = "\nLinks:\n" + "\n".join(f"- {lnk}" for lnk in links) if links else ""
        return ToolResult(
            success=True,
            output=f"[url={url} provenance={prov}]\n# {page.get('title', url)}\n\n"
            f"{page.get('text', '')}{links_block}",
        )


class FakeScheduleListTool(IsaacTool):
    """List scheduled recurring tasks in :class:`FakePersonalWorld`."""

    name = "schedule_list"
    description = "List all recurring schedules (active and cancelled)."
    risk_level = 1
    requires_approval = False
    parameters = {"type": "object", "properties": {}}

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Render the fake schedule table."""
        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        if not self._world.schedules:
            return ToolResult(success=True, output="No schedules configured.")
        lines = [
            f"[{s['id']}] {s['label']} | cron={s['cron']!r} | "
            f"active={s['active']} | task={s['task']}"
            for s in self._world.schedules
        ]
        return ToolResult(success=True, output="\n".join(lines))


class FakeScheduleCreateTool(IsaacTool):
    """Create a validated cron schedule in :class:`FakePersonalWorld` (risk 4)."""

    name = "schedule_create"
    description = (
        "Create a recurring scheduled task using a 5-field cron expression or short "
        "natural language schedule (e.g. 'every monday 9am'). High risk — requires approval."
    )
    risk_level = 4
    requires_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "description": "Short unique label for the schedule."},
            "schedule": {"type": "string", "description": "5-field cron or natural schedule."},
            "task": {"type": "string", "description": "Prompt or action to execute on schedule."},
        },
        "required": ["label", "schedule", "task"],
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Normalize and validate the cron expression via ISAAC's real cron parser."""
        label = str(kwargs.get("label") or "").strip()
        raw_sched = str(kwargs.get("schedule") or "").strip()
        task_text = str(kwargs.get("task") or "").strip()
        if not label or not raw_sched or not task_text:
            return ToolResult(success=False, error="label, schedule, and task are required.")

        cron_expr = schedule_from_nl(raw_sched)
        if not croniter.is_valid(cron_expr):
            return ToolResult(
                success=False,
                error=f"Invalid cron expression {cron_expr!r} (parsed from {raw_sched!r}).",
            )

        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        record = {
            "id": f"sch-{uuid.uuid4().hex[:6]}",
            "label": label,
            "schedule": raw_sched,
            "cron": cron_expr,
            "task": task_text,
            "active": True,
        }
        self._world.schedules.append(record)
        return ToolResult(
            success=True,
            output=f"Created schedule {label!r} (id={record['id']}, cron={cron_expr!r}).",
        )


class FakeScheduleCancelTool(IsaacTool):
    """Cancel an active recurring schedule by id or label."""

    name = "schedule_cancel"
    description = "Cancel an existing recurring schedule by id or label."
    risk_level = 3
    requires_approval = False
    parameters = {
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "Schedule id or label to cancel."},
        },
        "required": ["target"],
    }

    def __init__(self, world: FakePersonalWorld) -> None:
        self._world = world

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Mark the matching schedule inactive."""
        target = str(kwargs.get("target") or "").strip().lower()
        self._world.tool_calls.append({"tool": self.name, "args": dict(kwargs)})
        for s in self._world.schedules:
            if s["id"].lower() == target or s["label"].lower() == target:
                s["active"] = False
                return ToolResult(success=True, output=f"Cancelled schedule {s['label']!r}.")
        return ToolResult(success=False, error=f"Schedule not found: {target!r}")
