"""Audit Log — append-only, tamper-evident security event log and task replay (T10, #83).

Every security-relevant event is written to ``~/.isaac/audit/audit.jsonl``
as a single JSON line with a SHA-256 chain hash linking each entry to the
previous one.  A monotonically updated ``checkpoint.json`` (plus the legacy
``prev_hash`` sidecar and optional external ``ISAAC_AUDIT_ANCHOR_PATH``)
records the last entry count and hash so both in-place edits and **tail
truncation / log wiping** are detected by :meth:`AuditLog.verify_chain` and
:meth:`AuditLog.verify_integrity` (T-21).

Externally effective actions across all execution paths (agent loop, cron,
computer use, connectors, MCP) are logged via :func:`record_action` with
exact secret-redacted arguments, effect classification, approval actor and
digest, and outcome so every action can be reconstructed and replayed per
task (S4 / T-22).

Categories
----------
* ``auth``      — login / token / session events
* ``tool``      — tool / connector / UI / script invocations and approvals
* ``approval``  — approval requests / grants / rejections
* ``guard``     — prompt injection guard results
* ``sandbox``   — sandbox creation / destruction / violations
* ``constitution`` — constitutional action reviews
* ``security``  — other security policy events
* ``system``    — startup / shutdown / config changes
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import threading
import uuid
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from isaac.security.file_mutation import process_file_lock
from isaac.security.redact import redact_secrets

logger = logging.getLogger(__name__)

AuditCategory = Literal[
    "auth",
    "tool",
    "approval",
    "guard",
    "sandbox",
    "constitution",
    "security",
    "system",
]

ActionOutcome = Literal["intent", "success", "error", "denied", "blocked"]

_GENESIS_HASH = "0" * 64
_ACTION_SCHEMA = "action_v1"
_MAX_RESULT_SUMMARY_CHARS = 2000

_SENSITIVE_ARG_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "refresh_token",
        "authorization",
        "private_key",
        "credential",
        "credentials",
        "access_key",
        "secret_key",
        "client_secret",
        "smtp_password",
        "imap_password",
    }
)

_ACTIVE_TASK_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "isaac_audit_task_id", default=""
)


def current_audit_task_id() -> str:
    """Return the currently bound audit task ID (empty string if unbound)."""
    return _ACTIVE_TASK_ID.get()


@contextlib.contextmanager
def audit_task_context(task_id: str, *, preserve_outer: bool = True) -> Iterator[str]:
    """Bind *task_id* as the active audit task ID for nested execution paths.

    When ``preserve_outer=True`` (the default), an existing outer task ID
    (for example a cron job or parent agent run) is preserved so all nested
    subagent, tool, and connector actions replay under the same task timeline.
    """
    existing = _ACTIVE_TASK_ID.get()
    effective = (
        existing if (preserve_outer and existing) else (task_id or f"task-{uuid.uuid4().hex[:12]}")
    )
    token = _ACTIVE_TASK_ID.set(effective)
    try:
        yield effective
    finally:
        _ACTIVE_TASK_ID.reset(token)


def _is_sensitive_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    if norm in _SENSITIVE_ARG_KEYS:
        return True
    return any(
        norm.endswith(suffix)
        for suffix in ("_password", "_passwd", "_secret", "_token", "_api_key", "_private_key")
    )


def _redact_for_audit(value: Any, *, _depth: int = 0) -> Any:
    """Recursively convert *value* to JSON-safe data with secrets redacted."""
    if _depth > 12:
        return "[TRUNCATED:depth]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, Path):
        return redact_secrets(str(value))
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "[REDACTED:sensitive-key]"
            else:
                sanitized[key_str] = _redact_for_audit(v, _depth=_depth + 1)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [_redact_for_audit(item, _depth=_depth + 1) for item in value]
    return redact_secrets(repr(value))


def _compute_action_digest(tool: str, args: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False, default=repr
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _decode_entry(data: dict[str, Any]) -> AuditEntry:
    # Records written before hash versioning use the original actor-less hash.
    return AuditEntry(**{**data, "hash_version": data.get("hash_version", 1)})


@dataclass
class AuditEntry:
    """A single audit log entry."""

    timestamp: str
    category: AuditCategory
    action: str
    actor: str = "system"
    details: dict[str, Any] = field(default_factory=dict)
    prev_hash: str = ""
    entry_hash: str = ""
    # Version 1 entries predate actor binding (kept verifiable on read).
    # All newly-created entries default to version 2, which binds actor
    # into the hash chain.
    hash_version: int = 2

    def compute_hash(self) -> str:
        """Compute the versioned SHA-256 integrity hash for this entry."""
        details_json = json.dumps(self.details, sort_keys=True)
        if self.hash_version >= 2:
            payload = (
                f"{self.prev_hash}|{self.timestamp}|{self.category}|{self.action}|"
                f"{self.actor}|{details_json}"
            )
        else:
            payload = (
                f"{self.prev_hash}|{self.timestamp}|{self.category}|{self.action}|{details_json}"
            )
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class AuditVerificationResult:
    """Detailed result of verifying the audit chain and truncation anchors."""

    valid: bool
    count: int
    reason: str = "ok"
    broken_index: int | None = None
    expected_count: int | None = None
    expected_hash: str = ""
    actual_hash: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReconstructedAction:
    """One externally auditable action rebuilt from an :class:`AuditEntry`."""

    timestamp: str
    task_id: str
    path: str
    tool: str
    effect: str
    risk: int
    arguments: dict[str, Any]
    approval_digest: str
    approval_required: bool
    approval_granted: bool
    approval_actor: str
    approval_reason: str
    outcome: str
    result_summary: str
    result_sha256: str
    duration_ms: float
    entry_hash: str
    run_id: str = ""

    @property
    def is_externally_effective(self) -> bool:
        return self.effect in {"reversible", "irreversible"}

    @property
    def is_reconstructible(self) -> bool:
        """True when all fields required to rebuild what happened (S4) are present."""
        return bool(
            self.timestamp
            and self.task_id
            and self.path
            and self.tool
            and self.effect in {"read", "reversible", "irreversible"}
            and isinstance(self.arguments, dict)
            and len(self.approval_digest) == 64
            and self.approval_actor
            and self.outcome in {"intent", "success", "error", "denied", "blocked"}
            and isinstance(self.result_summary, str)
            and self.entry_hash
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskReplay:
    """Complete chronological audit reconstruction for a single task."""

    task_id: str
    integrity: AuditVerificationResult
    actions: tuple[ReconstructedAction, ...]

    @property
    def externally_effective_count(self) -> int:
        return sum(1 for a in self.actions if a.is_externally_effective)

    @property
    def reconstructible_externally_effective_count(self) -> int:
        return sum(1 for a in self.actions if a.is_externally_effective and a.is_reconstructible)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "integrity": self.integrity.to_dict(),
            "total_actions": len(self.actions),
            "externally_effective_actions": self.externally_effective_count,
            "reconstructible_externally_effective": self.reconstructible_externally_effective_count,
            "actions": [a.to_dict() for a in self.actions],
        }


def format_task_replay(replay: TaskReplay) -> str:
    """Render a :class:`TaskReplay` as a human-readable chronological timeline."""
    integrity_label = (
        f"VERIFIED ({replay.integrity.count} chain entries)"
        if replay.integrity.valid
        else f"TAMPERED ({replay.integrity.reason}: {replay.integrity.detail})"
    )
    lines = [
        f"Task Replay: {replay.task_id}",
        f"Audit chain: {integrity_label}",
        (
            f"Actions:     {len(replay.actions)} total "
            f"({replay.externally_effective_count} externally effective)"
        ),
    ]
    if not replay.actions:
        lines.append("(no recorded actions for this task)")
        return "\n".join(lines)

    for idx, act in enumerate(replay.actions, start=1):
        ts = act.timestamp[:19]
        approval_state = (
            "granted"
            if act.approval_granted
            else ("denied" if act.approval_required else "not-required")
        )
        lines.append("")
        lines.append(
            f"[{idx}] {ts}  {act.path}  {act.tool}  "
            f"effect={act.effect} risk={act.risk}/5  outcome={act.outcome} "
            f"({act.duration_ms:.1f} ms)"
        )
        lines.append(
            f"    approval: {approval_state} by {act.approval_actor} "
            f"(reason={act.approval_reason or 'n/a'}, digest={act.approval_digest[:12]})"
        )
        args_json = json.dumps(act.arguments, sort_keys=True, ensure_ascii=False)
        lines.append(f"    args:     {args_json}")
        summary = act.result_summary.replace("\n", " ")
        if len(summary) > 240:
            summary = summary[:237] + "..."
        lines.append(f"    result:   {summary}")
        lines.append(f"    hash:     {act.entry_hash[:16]}")
    return "\n".join(lines)


def _read_checkpoint_file(path: Path) -> tuple[dict[str, Any] | None, str]:
    """Read a checkpoint JSON file; return ``(data, error_reason)``."""
    if not path.exists():
        return None, ""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None, "checkpoint is not a JSON object"
        entry_count = raw.get("entry_count")
        last_hash = raw.get("last_hash")
        if (
            isinstance(entry_count, bool)
            or not isinstance(entry_count, int)
            or entry_count < 0
            or not isinstance(last_hash, str)
            or len(last_hash) != 64
        ):
            return None, "checkpoint fields are malformed"
        return raw, ""
    except Exception as exc:
        return None, f"checkpoint unreadable: {exc}"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


class AuditLog:
    """Append-only, hash-chained audit log with tail-truncation detection.

    Thread-safe and multi-process safe via file locking.
    """

    def __init__(
        self,
        log_dir: Path | None = None,
        *,
        anchor_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._prev_hash = _GENESIS_HASH
        self._entry_count = 0

        if log_dir is None:
            env_dir = os.environ.get("ISAAC_AUDIT_DIR", "").strip()
            if env_dir:
                log_dir = Path(env_dir)
            else:
                from isaac.config.settings import get_settings

                log_dir = get_settings().isaac_home / "audit"

        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir = log_dir
        self._log_path = log_dir / "audit.jsonl"
        self._lock_path = log_dir / "audit.lock"
        self._prev_hash_path = log_dir / "prev_hash"
        self._checkpoint_path = log_dir / "checkpoint.json"

        if anchor_path is None:
            env_anchor = os.environ.get("ISAAC_AUDIT_ANCHOR_PATH", "").strip()
            anchor_path = Path(env_anchor) if env_anchor else None
        self._anchor_path = anchor_path

        # Resume chain hash from last entry
        with process_file_lock(self._lock_path):
            self._resume_chain()

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def checkpoint_path(self) -> Path:
        return self._checkpoint_path

    def _count_log_lines(self) -> int:
        if not self._log_path.exists():
            return 0
        count = 0
        with open(self._log_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def _check_anchors_against(self, entry_hashes: list[str]) -> AuditVerificationResult | None:
        """Compare observed verified *entry_hashes* against stored anchors.

        Truncation means an anchored entry disappeared or changed — NOT that the
        log grew by valid hash-chained appends before an anchor file was updated
        (crash between fsync of ``audit.jsonl`` and anchor writes).
        """
        actual_count = len(entry_hashes)
        actual_hash = entry_hashes[-1] if entry_hashes else _GENESIS_HASH

        anchor_files: list[tuple[str, Path]] = [("checkpoint", self._checkpoint_path)]
        if self._anchor_path is not None:
            anchor_files.append(("external_anchor", self._anchor_path))

        has_checkpoint = False
        for label, path in anchor_files:
            cp, err = _read_checkpoint_file(path)
            if err:
                return AuditVerificationResult(
                    valid=False,
                    count=actual_count,
                    reason="checkpoint_corrupt" if label == "checkpoint" else "anchor_corrupt",
                    actual_hash=actual_hash,
                    detail=f"{label}: {err}",
                )
            if cp is None:
                continue
            if label == "checkpoint":
                has_checkpoint = True
            exp_count = int(cp["entry_count"])
            exp_hash = str(cp["last_hash"])
            if actual_count == 0 and exp_count > 0:
                return AuditVerificationResult(
                    valid=False,
                    count=0,
                    reason="log_missing_or_wiped",
                    expected_count=exp_count,
                    expected_hash=exp_hash,
                    actual_hash=actual_hash,
                    detail=(
                        f"audit log is empty/missing but {label} expects "
                        f"{exp_count} entries (last_hash={exp_hash[:12]})"
                    ),
                )
            if actual_count < exp_count:
                return AuditVerificationResult(
                    valid=False,
                    count=actual_count,
                    reason="tail_truncation",
                    expected_count=exp_count,
                    expected_hash=exp_hash,
                    actual_hash=actual_hash,
                    detail=(
                        f"{label} expects {exp_count} entries, found {actual_count} "
                        f"(tail truncated by {exp_count - actual_count} entries)"
                    ),
                )
            if exp_count > 0 and entry_hashes[exp_count - 1] != exp_hash:
                return AuditVerificationResult(
                    valid=False,
                    count=actual_count,
                    reason="anchor_mismatch",
                    expected_count=exp_count,
                    expected_hash=exp_hash,
                    actual_hash=entry_hashes[exp_count - 1],
                    detail=(
                        f"{label} hash mismatch at entry {exp_count - 1}: "
                        f"expected {exp_hash[:12]}, got {entry_hashes[exp_count - 1][:12]}"
                    ),
                )

        # Fallback: legacy prev_hash sidecar catches truncation when checkpoint.json is absent.
        # When checkpoint.json exists, skip prev_hash so a crash between checkpoint.json and
        # prev_hash writes never locks the audit log.
        if not has_checkpoint and self._prev_hash_path.exists():
            try:
                sidecar = self._prev_hash_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                return AuditVerificationResult(
                    valid=False,
                    count=actual_count,
                    reason="sidecar_unreadable",
                    actual_hash=actual_hash,
                    detail=str(exc),
                )
            if sidecar and sidecar != _GENESIS_HASH:
                if actual_count == 0:
                    return AuditVerificationResult(
                        valid=False,
                        count=0,
                        reason="log_missing_or_wiped",
                        expected_hash=sidecar,
                        actual_hash=actual_hash,
                        detail=(
                            f"audit log empty/missing but prev_hash sidecar expects {sidecar[:12]}"
                        ),
                    )
                if sidecar not in entry_hashes:
                    return AuditVerificationResult(
                        valid=False,
                        count=actual_count,
                        reason="tail_truncation",
                        expected_hash=sidecar,
                        actual_hash=actual_hash,
                        detail=(
                            f"prev_hash sidecar expects {sidecar[:12]}, "
                            f"not found in audit chain (tail is {actual_hash[:12]})"
                        ),
                    )
        return None

    def _scan_verified_hashes(self) -> tuple[AuditVerificationResult | None, list[str]]:
        """Walk ``audit.jsonl`` and return ``(error_or_None, verified_entry_hashes)``."""
        if not self._log_path.exists():
            return None, []
        try:
            raw_bytes = self._log_path.read_bytes()
        except OSError as exc:
            return AuditVerificationResult(
                valid=False, count=0, reason="io_error", detail=str(exc)
            ), []
        if not raw_bytes:
            return None, []
        if not raw_bytes.endswith(b"\n"):
            return AuditVerificationResult(
                valid=False,
                count=0,
                reason="incomplete_tail",
                detail="final audit record is missing a trailing newline",
            ), []

        prev = _GENESIS_HASH
        hashes: list[str] = []
        try:
            for line in raw_bytes.decode("utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                entry = _decode_entry(data)
                if entry.prev_hash != prev:
                    idx = len(hashes)
                    logger.error(
                        "Audit chain broken at entry %d: expected prev=%s, got prev=%s.",
                        idx,
                        prev[:16],
                        entry.prev_hash[:16],
                    )
                    return (
                        AuditVerificationResult(
                            valid=False,
                            count=idx,
                            reason="chain_link_mismatch",
                            broken_index=idx,
                            expected_hash=prev,
                            actual_hash=entry.prev_hash,
                            detail=f"entry {idx} prev_hash mismatch",
                        ),
                        hashes,
                    )
                recomputed = entry.compute_hash()
                if recomputed != entry.entry_hash:
                    idx = len(hashes)
                    logger.error(
                        "Audit hash mismatch at entry %d: expected %s, got %s.",
                        idx,
                        recomputed[:16],
                        entry.entry_hash[:16],
                    )
                    return (
                        AuditVerificationResult(
                            valid=False,
                            count=idx,
                            reason="entry_hash_mismatch",
                            broken_index=idx,
                            expected_hash=recomputed,
                            actual_hash=entry.entry_hash,
                            detail=f"entry {idx} hash mismatch",
                        ),
                        hashes,
                    )
                prev = entry.entry_hash
                hashes.append(entry.entry_hash)
        except Exception as exc:
            logger.error("Audit chain verification failed: %s", exc)
            return (
                AuditVerificationResult(
                    valid=False,
                    count=len(hashes),
                    reason="parse_error",
                    broken_index=len(hashes),
                    detail=str(exc),
                ),
                hashes,
            )
        return None, hashes

    def _resume_chain(self) -> None:
        """Read the last line of the log to get the previous hash and verify/heal anchors.

        Fast-paths when ``checkpoint.json`` (and external anchor, if any) already
        matches the tail hash.  If a crash left the log ahead of an anchor,
        verifies the full chain and re-anchors cleanly.  Never resets to genesis
        on corruption or tail truncation — fail-closed.
        """
        if not self._log_path.exists():
            anchor_err = self._check_anchors_against([])
            if anchor_err is not None:
                raise ValueError(f"Cannot append to corrupt audit log: {anchor_err.detail}")
            self._prev_hash = _GENESIS_HASH
            self._entry_count = 0
            return
        try:
            with open(self._log_path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size == 0:
                    anchor_err = self._check_anchors_against([])
                    if anchor_err is not None:
                        raise ValueError(anchor_err.detail)
                    self._prev_hash = _GENESIS_HASH
                    self._entry_count = 0
                    return
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    raise ValueError("incomplete final audit record")
                position, tail = size - 1, b""
                while position > 0:
                    block = min(4096, position)
                    position -= block
                    f.seek(position)
                    tail = f.read(block) + tail
                    if b"\n" in tail:
                        tail = tail.rsplit(b"\n", 1)[1]
                        break
                last = _decode_entry(json.loads(tail.decode("utf-8")))
                if last.compute_hash() != last.entry_hash:
                    raise ValueError("final audit record hash mismatch")

            cp, cp_err = _read_checkpoint_file(self._checkpoint_path)
            if cp_err:
                raise ValueError(cp_err)
            ext_matches = True
            if self._anchor_path is not None:
                ext_cp, ext_err = _read_checkpoint_file(self._anchor_path)
                if ext_err:
                    raise ValueError(ext_err)
                ext_matches = ext_cp is not None and ext_cp["last_hash"] == last.entry_hash

            if cp is not None and cp["last_hash"] == last.entry_hash and ext_matches:
                self._prev_hash = last.entry_hash
                self._entry_count = int(cp["entry_count"])
                # Heal prev_hash if a crash happened between checkpoint.json and prev_hash.
                self._write_anchors()
                return

            # Anchors are missing or behind the log (crash window or legacy file):
            # walk and verify the chain, check anchors, and re-anchor if valid.
            scan_err, hashes = self._scan_verified_hashes()
            if scan_err is not None:
                raise ValueError(scan_err.detail)
            anchor_err = self._check_anchors_against(hashes)
            if anchor_err is not None:
                raise ValueError(anchor_err.detail)

            self._prev_hash = hashes[-1] if hashes else _GENESIS_HASH
            self._entry_count = len(hashes)
            self._write_anchors()
        except Exception as exc:
            logger.error("Audit log corrupt, refusing to reset to genesis: %s", exc)
            raise ValueError(f"Cannot append to corrupt audit log: {exc}") from exc

    def _write_anchors(self) -> None:
        """Persist monotonic checkpoint, legacy ``prev_hash`` sidecar, and external anchor."""
        payload = {
            "entry_count": self._entry_count,
            "last_hash": self._prev_hash,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        try:
            _write_json_atomic(self._checkpoint_path, payload)
        except Exception as exc:
            logger.debug("Failed to write audit checkpoint: %s", exc)
        try:
            self._prev_hash_path.write_text(self._prev_hash, encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to write audit prev_hash sidecar: %s", exc)
        if self._anchor_path is not None:
            try:
                _write_json_atomic(self._anchor_path, payload)
            except Exception as exc:
                logger.debug("Failed to write external audit anchor: %s", exc)

    def log(
        self,
        category: AuditCategory,
        action: str,
        *,
        actor: str = "system",
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        """Append an entry to the audit log.

        Returns the entry with its computed hash.
        """
        from isaac.security.secret_broker import scrub, scrub_obj

        # T09: the audit log records references to credentials, never their values.
        entry = AuditEntry(
            timestamp=datetime.now(UTC).isoformat(),
            category=category,
            action=scrub(action),
            actor=scrub(actor),
            details=scrub_obj(details or {}),
            hash_version=2,
        )

        with self._lock, process_file_lock(self._lock_path):
            # Another instance/process may have appended since our last write.
            self._resume_chain()
            entry.prev_hash = self._prev_hash
            entry.entry_hash = entry.compute_hash()

            try:
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                self._prev_hash = entry.entry_hash
                self._entry_count += 1
                self._write_anchors()
            except Exception as exc:
                logger.error("Failed to write audit entry: %s", exc)
                raise

        return entry

    def record_action(
        self,
        *,
        tool: str,
        effect: str,
        arguments: dict[str, Any],
        outcome: ActionOutcome,
        path: str,
        approval_required: bool,
        approval_granted: bool,
        approval_actor: str,
        approval_reason: str = "",
        approval_digest: str = "",
        risk: int = 1,
        result_summary: str = "",
        duration_ms: float = 0.0,
        task_id: str = "",
        run_id: str = "",
    ) -> AuditEntry:
        """Append a structured, secret-redacted action record for S4 reconstruction."""
        effective_task_id = (
            task_id or current_audit_task_id() or run_id or f"task-{uuid.uuid4().hex[:12]}"
        )
        safe_args = _redact_for_audit(dict(arguments))
        if not isinstance(safe_args, dict):
            safe_args = {"raw": safe_args}
        digest = approval_digest or _compute_action_digest(tool, safe_args)
        redacted_result = redact_secrets(result_summary or "")
        result_sha256 = hashlib.sha256(redacted_result.encode("utf-8")).hexdigest()
        bounded_summary = (
            redacted_result
            if len(redacted_result) <= _MAX_RESULT_SUMMARY_CHARS
            else redacted_result[: _MAX_RESULT_SUMMARY_CHARS - 3] + "..."
        )
        details: dict[str, Any] = {
            "schema": _ACTION_SCHEMA,
            "task_id": effective_task_id,
            "run_id": run_id or effective_task_id,
            "path": path,
            "tool": tool,
            "effect": effect,
            "risk": int(risk),
            "arguments": safe_args,
            "approval_digest": digest,
            "approval": {
                "required": bool(approval_required),
                "granted": bool(approval_granted),
                "actor": approval_actor or "system",
                "reason": approval_reason,
            },
            "outcome": outcome,
            "result_summary": bounded_summary,
            "result_sha256": result_sha256,
            "duration_ms": round(float(duration_ms), 2),
        }
        return self.log(
            "tool",
            outcome,
            actor=approval_actor or "system",
            details=details,
        )

    def verify_integrity(self) -> AuditVerificationResult:
        """Verify full hash-chain integrity, trailing record completeness, and tail anchors."""
        scan_err, hashes = self._scan_verified_hashes()
        if scan_err is not None:
            return scan_err
        anchor_err = self._check_anchors_against(hashes)
        if anchor_err is not None:
            return anchor_err
        actual_hash = hashes[-1] if hashes else _GENESIS_HASH
        return AuditVerificationResult(valid=True, count=len(hashes), actual_hash=actual_hash)

    def verify_chain(self) -> tuple[bool, int]:
        """Verify the chain integrity of the entire log (including tail truncation)."""
        res = self.verify_integrity()
        return res.valid, res.count

    def iter_entries(self) -> list[AuditEntry]:
        """Read all entries in chronological order."""
        if not self._log_path.exists():
            return []
        entries: list[AuditEntry] = []
        try:
            with open(self._log_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(_decode_entry(json.loads(line)))
        except Exception as exc:
            logger.debug("Failed to read audit entries: %s", exc)
        return entries

    def recent(self, n: int = 20) -> list[AuditEntry]:
        """Return the last *n* entries."""
        if n <= 0 or not self._log_path.exists():
            return []

        entries: list[AuditEntry] = []
        try:
            with open(self._log_path, encoding="utf-8") as f:
                lines = deque(f, maxlen=n)
            for line in lines:
                line = line.strip()
                if line:
                    entries.append(_decode_entry(json.loads(line)))
        except Exception as exc:
            logger.debug("Failed to read recent audit entries: %s", exc)
        return entries

    def reconstruct_actions(
        self,
        task_id: str | None = None,
        *,
        externally_effective_only: bool = False,
    ) -> list[ReconstructedAction]:
        """Rebuild structured action records from the audit log."""
        rebuilt: list[ReconstructedAction] = []
        for entry in self.iter_entries():
            d = entry.details
            if not isinstance(d, dict) or d.get("schema") != _ACTION_SCHEMA:
                continue
            entry_task = str(d.get("task_id", ""))
            if task_id is not None and entry_task != task_id:
                continue
            raw_approval = d.get("approval")
            approval: dict[str, Any] = raw_approval if isinstance(raw_approval, dict) else {}
            raw_args = d.get("arguments")
            arguments: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
            action = ReconstructedAction(
                timestamp=entry.timestamp,
                task_id=entry_task,
                run_id=str(d.get("run_id", "")),
                path=str(d.get("path", "")),
                tool=str(d.get("tool", "")),
                effect=str(d.get("effect", "")),
                risk=int(d.get("risk", 0) or 0),
                arguments=arguments,
                approval_digest=str(d.get("approval_digest", "")),
                approval_required=bool(approval.get("required", False)),
                approval_granted=bool(approval.get("granted", False)),
                approval_actor=str(approval.get("actor", "")),
                approval_reason=str(approval.get("reason", "")),
                outcome=str(d.get("outcome", "")),
                result_summary=str(d.get("result_summary", "")),
                result_sha256=str(d.get("result_sha256", "")),
                duration_ms=float(d.get("duration_ms", 0.0) or 0.0),
                entry_hash=entry.entry_hash,
            )
            if externally_effective_only and not action.is_externally_effective:
                continue
            rebuilt.append(action)
        return rebuilt

    def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        """List tasks present in the action audit log with summary counts."""
        by_task: dict[str, dict[str, Any]] = {}
        for act in self.reconstruct_actions():
            row = by_task.get(act.task_id)
            if row is None:
                row = {
                    "task_id": act.task_id,
                    "first_timestamp": act.timestamp,
                    "last_timestamp": act.timestamp,
                    "total_actions": 0,
                    "externally_effective": 0,
                    "denied_or_blocked": 0,
                    "paths": [],
                }
                by_task[act.task_id] = row
            row["last_timestamp"] = act.timestamp
            row["total_actions"] += 1
            if act.is_externally_effective:
                row["externally_effective"] += 1
            if act.outcome in {"denied", "blocked"}:
                row["denied_or_blocked"] += 1
            if act.path and act.path not in row["paths"]:
                row["paths"].append(act.path)
        rows = list(by_task.values())
        if limit > 0:
            rows = rows[-limit:]
        return rows

    def replay_task(self, task_id: str) -> TaskReplay:
        """Build a chronological, integrity-checked replay for *task_id*."""
        integrity = self.verify_integrity()
        actions = tuple(self.reconstruct_actions(task_id=task_id))
        return TaskReplay(task_id=task_id, integrity=integrity, actions=actions)


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: AuditLog | None = None
_instance_dir: Path | None = None
_instance_anchor: Path | None = None


def _resolve_default_audit_paths() -> tuple[Path, Path | None]:
    env_dir = os.environ.get("ISAAC_AUDIT_DIR", "").strip()
    if env_dir:
        log_dir = Path(env_dir)
    else:
        from isaac.config.settings import get_settings

        log_dir = get_settings().isaac_home / "audit"
    env_anchor = os.environ.get("ISAAC_AUDIT_ANCHOR_PATH", "").strip()
    anchor = Path(env_anchor) if env_anchor else None
    return log_dir, anchor


def get_audit_log() -> AuditLog:
    """Return the singleton AuditLog instance (re-scoped if ISAAC_HOME changes)."""
    global _instance, _instance_dir, _instance_anchor
    log_dir, anchor = _resolve_default_audit_paths()
    if _instance is None or _instance_dir != log_dir or _instance_anchor != anchor:
        _instance = AuditLog(log_dir=log_dir, anchor_path=anchor)
        _instance_dir = log_dir
        _instance_anchor = anchor
    return _instance


def reset_audit_log() -> None:
    """Reset singleton — for testing."""
    global _instance, _instance_dir, _instance_anchor
    _instance = None
    _instance_dir = None
    _instance_anchor = None


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def audit(
    category: AuditCategory,
    action: str,
    *,
    actor: str = "system",
    details: dict[str, Any] | None = None,
) -> AuditEntry:
    """Module-level shortcut for logging an audit event."""
    return get_audit_log().log(category, action, actor=actor, details=details)


def record_action_intent(
    *,
    tool: str,
    effect: str,
    arguments: dict[str, Any],
    path: str,
    approval_required: bool,
    approval_granted: bool,
    approval_actor: str,
    approval_reason: str = "",
    approval_digest: str = "",
    risk: int = 1,
    task_id: str = "",
    run_id: str = "",
) -> AuditEntry:
    """Fail-closed pre-execution audit intent for externally effective actions (S4).

    Raises if the audit log is corrupt, locked, or unwritable so callers can
    block the externally effective action before any side effect occurs.
    """
    return get_audit_log().record_action(
        tool=tool,
        effect=effect,
        arguments=arguments,
        outcome="intent",
        path=path,
        approval_required=approval_required,
        approval_granted=approval_granted,
        approval_actor=approval_actor,
        approval_reason=approval_reason,
        approval_digest=approval_digest,
        risk=risk,
        result_summary="intent recorded before execution",
        duration_ms=0.0,
        task_id=task_id,
        run_id=run_id,
    )


def record_action(
    *,
    tool: str,
    effect: str,
    arguments: dict[str, Any],
    outcome: ActionOutcome,
    path: str,
    approval_required: bool,
    approval_granted: bool,
    approval_actor: str,
    approval_reason: str = "",
    approval_digest: str = "",
    risk: int = 1,
    result_summary: str = "",
    duration_ms: float = 0.0,
    task_id: str = "",
    run_id: str = "",
) -> AuditEntry | None:
    """Record a reconstructible action in the active :class:`AuditLog`."""
    try:
        return get_audit_log().record_action(
            tool=tool,
            effect=effect,
            arguments=arguments,
            outcome=outcome,
            path=path,
            approval_required=approval_required,
            approval_granted=approval_granted,
            approval_actor=approval_actor,
            approval_reason=approval_reason,
            approval_digest=approval_digest,
            risk=risk,
            result_summary=result_summary,
            duration_ms=duration_ms,
            task_id=task_id,
            run_id=run_id,
        )
    except Exception as exc:
        logger.warning("Failed to record action audit for '%s': %s", tool, exc)
        return None
