"""Host File-Operations Tools — work on the user's *real* files, safely.

The workspace :mod:`isaac.tools.file` tools are sandboxed to
``~/.isaac/workspace`` — great for scratch output, useless for "organise my
Downloads folder".  These tools operate on the host filesystem but confine
every path to :attr:`Settings.allowed_paths` (default: the user's home
directory), so the file-organizer and designer specialists can read, sort,
move, and lay out files where the user actually keeps them — without ever
touching system paths like ``C:\\Windows`` or ``/etc``.

Risk grading:
    fs_list / fs_info / fs_read   risk 1  (read-only)
    fs_mkdir                      risk 2
    fs_write / fs_move / fs_copy  risk 3
Destructive deletion is intentionally **not** offered — organisers should move
unwanted files to an archive folder, which is reversible.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

from isaac.security.approval import Effect
from isaac.security.constitution import review
from isaac.security.file_mutation import copy_file, write_text
from isaac.security.path_policy import is_sensitive_path
from isaac.security.workspace import allowed_roots, resolve_allowed, resolve_allowed_link
from isaac.tools.base import IsaacTool, ToolResult

logger = logging.getLogger(__name__)


def _constitutional_review(action_kind: str, action: str, path: str) -> ToolResult | None:
    """Run constitutional review on a file operation. Returns error ToolResult if blocked."""
    try:
        decision = review(action_kind, action, context={"path": path}, use_llm=False)
        if not decision.allow or decision.requires_approval:
            violated = ", ".join(v.rule for v in decision.violations) or decision.reason
            return ToolResult(
                success=False,
                error=f"BLOCKED by safety critic: {violated}",
                metadata={"constitution": decision.to_dict()},
            )
    except Exception as exc:
        logger.error("Constitution review unavailable — blocking operation: %s", exc)
        return ToolResult(success=False, error=f"BLOCKED: safety review unavailable ({exc})")
    return None


_MAX_READ_CHARS = 50_000
_MAX_LIST_ENTRIES = 2_000
_MAX_LIST_SCAN = _MAX_LIST_ENTRIES * 5


def _allowed_roots() -> list[Path]:
    return allowed_roots()


def _resolve(path_str: str) -> Path | None:
    return resolve_allowed(path_str)


def _replaces_existing(path_str: str) -> Effect:
    """Effect of writing to *path_str* with replacement allowed (#79)."""
    target = _resolve(path_str)
    if target is not None and target.exists():
        return Effect.IRREVERSIBLE
    return Effect.REVERSIBLE


def _denied(path_str: str) -> ToolResult:
    roots = ", ".join(str(r) for r in _allowed_roots())
    return ToolResult(
        success=False,
        error=(
            f"Path '{path_str}' is outside the allowed roots ({roots}) or is a "
            "protected location (credentials, keys, .env, browser profiles). "
            "Set ISAAC_ALLOWED_PATHS to widen non-sensitive access."
        ),
    )


def _has_sensitive_descendant(root: Path) -> Path | None:
    """Return the first protected descendant below *root*, if any.

    Recursive move/copy operations must inspect the complete source tree;
    checking only the top-level directory would allow a nested ``.env`` or
    private key to cross the host-filesystem boundary.
    """
    if not root.is_dir():
        return None
    try:
        for child in root.rglob("*"):
            if is_sensitive_path(child) or _resolve(str(child)) is None:
                return child
    except OSError:
        # An incomplete scan cannot establish that the tree is safe.
        return root
    return None


class FsListTool(IsaacTool):
    """List a directory on the host (within allowed paths)."""

    name = "fs_list"
    effect = Effect.READ
    description = (
        "List files and folders at an absolute host path (within allowed roots). "
        "Set 'recursive' to walk subdirectories and 'pattern' (glob, e.g. '*.pdf') "
        "to filter. Returns name, type, size, and modified time."
    )
    risk_level = 1
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute directory path to list."},
            "recursive": {"type": "boolean", "description": "Walk subdirectories (default false)."},
            "pattern": {"type": "string", "description": "Glob filter, e.g. '*.jpg' (optional)."},
        },
        "required": ["path"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        path_str = str(kwargs.get("path", ""))

        # Gate 1: constitutional review
        blocked = _constitutional_review("fs_list", f"list {path_str}", path_str)
        if blocked:
            return blocked

        target = _resolve(path_str)
        if target is None:
            return _denied(path_str)
        if not target.is_dir():
            return ToolResult(success=False, error=f"Not a directory: {path_str}")

        recursive = bool(kwargs.get("recursive", False))
        pattern = str(kwargs.get("pattern", "") or "")
        try:
            it = target.rglob(pattern or "*") if recursive else target.glob(pattern or "*")
            entries: list[tuple[str, str]] = []
            scanned = 0
            truncated = False
            for child in islice(it, _MAX_LIST_SCAN):
                scanned += 1
                if is_sensitive_path(child) or _resolve(str(child)) is None:
                    continue
                try:
                    st = child.stat()
                    kind = "dir " if child.is_dir() else "file"
                    size = "" if child.is_dir() else f"{st.st_size:>10}B"
                    mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
                    rel = str(child.relative_to(target))
                    entries.append((rel, f"[{kind}] {size:>12}  {mtime}  {rel}"))
                except OSError:
                    continue
                if len(entries) >= _MAX_LIST_ENTRIES:
                    truncated = True
                    break
            if scanned >= _MAX_LIST_SCAN:
                truncated = True
            entries.sort(key=lambda item: item[0])
            lines = [line for _, line in entries]
            if truncated:
                lines.append(f"... truncated at {_MAX_LIST_ENTRIES} entries ...")
            return ToolResult(success=True, output="\n".join(lines) or "(empty)")
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))


class FsInfoTool(IsaacTool):
    """Return metadata about a host path (within allowed paths)."""

    name = "fs_info"
    effect = Effect.READ
    description = (
        "Get metadata for an absolute host path: type, size, created/modified time, "
        "and (for directories) immediate child count. Use to inspect files before acting."
    )
    risk_level = 1
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Absolute path to inspect."}},
        "required": ["path"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        path_str = str(kwargs.get("path", ""))

        # Gate 1: constitutional review
        blocked = _constitutional_review("fs_list", f"list {path_str}", path_str)
        if blocked:
            return blocked

        target = _resolve(path_str)
        if target is None:
            return _denied(path_str)
        if not target.exists():
            return ToolResult(success=False, error=f"Does not exist: {path_str}")
        try:
            st = target.stat()
            info = {
                "path": str(target),
                "type": "dir" if target.is_dir() else "file",
                "size_bytes": st.st_size,
                "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                "created": datetime.fromtimestamp(st.st_ctime).isoformat(timespec="seconds"),
            }
            if target.is_dir():
                try:
                    info["children"] = sum(1 for _ in target.iterdir())
                except OSError:
                    info["children"] = -1
            else:
                info["suffix"] = target.suffix
            body = "\n".join(f"{k}: {v}" for k, v in info.items())
            return ToolResult(success=True, output=body, metadata=info)
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))


class FsReadTool(IsaacTool):
    """Read a text file from the host (within allowed paths)."""

    name = "fs_read"
    effect = Effect.READ
    description = (
        "Read the text contents of an absolute host file path (within allowed roots). "
        "Truncates to 50k characters. Use for source files, configs, notes, and data."
    )
    risk_level = 1
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute file path to read."},
            "max_chars": {"type": "integer", "description": "Truncate to N chars (default 50000)."},
        },
        "required": ["path"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        path_str = str(kwargs.get("path", ""))

        # Gate 1: constitutional review
        blocked = _constitutional_review("fs_list", f"list {path_str}", path_str)
        if blocked:
            return blocked

        target = _resolve(path_str)
        if target is None:
            return _denied(path_str)
        if not target.is_file():
            return ToolResult(success=False, error=f"File not found: {path_str}")
        try:
            try:
                limit = int(kwargs.get("max_chars", _MAX_READ_CHARS))
            except (TypeError, ValueError):
                limit = _MAX_READ_CHARS
            limit = max(0, min(limit, _MAX_READ_CHARS))
            with target.open("r", encoding="utf-8", errors="replace") as handle:
                content = handle.read(limit + 1)
            if len(content) > limit:
                content = content[:limit] + f"\n\n... truncated at {limit} chars ..."
            return ToolResult(success=True, output=content)
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))


class FsWriteTool(IsaacTool):
    """Write a text file to the host (within allowed paths)."""

    name = "fs_write"
    effect = Effect.REVERSIBLE
    description = (
        "Write text content to an absolute host file path (within allowed roots), "
        "creating parent directories. Use to save generated documents, designs, code, "
        "or reports where the user keeps their files."
    )
    risk_level = 3
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute file path to write."},
            "content": {"type": "string", "description": "Full text content."},
            "overwrite": {
                "type": "boolean",
                "description": "Explicitly replace existing content; requires approval.",
            },
            "append": {
                "type": "boolean",
                "description": "Append instead of overwrite (default false).",
            },
        },
        "required": ["path", "content"],
    }

    def classify_effect(self, **kwargs: Any) -> Effect:
        """Changing an existing file (overwrite or append) is irreversible; a new file is not."""
        if not (kwargs.get("overwrite") or kwargs.get("append")):
            return Effect.REVERSIBLE
        return _replaces_existing(str(kwargs.get("path", "")))

    async def execute(self, **kwargs: Any) -> ToolResult:
        path_str = str(kwargs.get("path", ""))
        content = str(kwargs.get("content", ""))

        # Gate 1: constitutional review
        blocked = _constitutional_review("fs_write", f"write {path_str}", path_str)
        if blocked:
            return blocked

        target = _resolve(path_str)
        if target is None:
            return _denied(path_str)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            overwrite = bool(kwargs.get("overwrite", False))
            if kwargs.get("append") and target.exists():
                content = target.read_text(encoding="utf-8") + content
                overwrite = True
            if target.exists() and not overwrite:
                return ToolResult(
                    success=False,
                    error="Destination exists; set overwrite=true and approve replacement.",
                )
            write_text(target, content, overwrite=overwrite)
            return ToolResult(success=True, output=f"Wrote {len(content)} chars to {target}")
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))


class FsMkdirTool(IsaacTool):
    """Create a directory on the host (within allowed paths)."""

    name = "fs_mkdir"
    effect = Effect.REVERSIBLE
    description = (
        "Create a directory (and parents) at an absolute host path (within allowed roots). "
        "Use to build a folder structure when organising files."
    )
    risk_level = 2
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute directory path to create."}
        },
        "required": ["path"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        path_str = str(kwargs.get("path", ""))

        # Gate 1: constitutional review
        blocked = _constitutional_review("fs_list", f"list {path_str}", path_str)
        if blocked:
            return blocked

        target = _resolve(path_str)
        if target is None:
            return _denied(path_str)
        try:
            target.mkdir(parents=True, exist_ok=True)
            return ToolResult(success=True, output=f"Created directory {target}")
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))


class FsMoveTool(IsaacTool):
    """Move or rename a file/folder on the host (within allowed paths)."""

    name = "fs_move"
    effect = Effect.REVERSIBLE
    description = (
        "Move or rename a file or folder. Both 'src' and 'dest' must be absolute "
        "paths within allowed roots. Refuses to overwrite an existing destination "
        "unless 'overwrite' is true. This is the primary tool for organising files."
    )
    risk_level = 3
    parameters = {
        "type": "object",
        "properties": {
            "src": {"type": "string", "description": "Absolute source path."},
            "dest": {"type": "string", "description": "Absolute destination path."},
            "overwrite": {
                "type": "boolean",
                "description": "Replace existing dest (default false).",
            },
        },
        "required": ["src", "dest"],
    }

    def classify_effect(self, **kwargs: Any) -> Effect:
        """Replacing an existing destination is irreversible; anything else can be undone."""
        if not kwargs.get("overwrite"):
            return Effect.REVERSIBLE
        return _replaces_existing(str(kwargs.get("dest", "")))

    async def execute(self, **kwargs: Any) -> ToolResult:
        src_str, dest_str = str(kwargs.get("src", "")), str(kwargs.get("dest", ""))

        # Gate 1: constitutional review for both source and destination
        blocked = _constitutional_review("fs_move", f"move {src_str} -> {dest_str}", src_str)
        if blocked:
            return blocked
        blocked = _constitutional_review("fs_move", f"move {src_str} -> {dest_str}", dest_str)
        if blocked:
            return blocked

        src = resolve_allowed_link(src_str)
        dest = resolve_allowed_link(dest_str)
        if src is None:
            return _denied(src_str)
        if dest is None:
            return _denied(dest_str)
        if not os.path.lexists(src):
            return ToolResult(success=False, error=f"Source does not exist: {src_str}")
        overwrite = bool(kwargs.get("overwrite", False))
        source_is_link = src.is_symlink()
        if not source_is_link and src.is_dir():
            protected = _has_sensitive_descendant(src)
            if protected is not None:
                return ToolResult(
                    success=False,
                    error=f"Recursive move refused: protected descendant '{protected}'.",
                )
            real_src = src.resolve()
            real_dest = dest.resolve()
            if any(
                candidate == real_src or candidate.is_relative_to(real_src)
                for candidate in (dest, real_dest)
            ):
                return ToolResult(
                    success=False,
                    error="Destination cannot be the source or one of its descendants.",
                )
        if os.path.lexists(dest) and not overwrite:
            return ToolResult(
                success=False,
                error=f"Destination already exists: {dest_str} (set overwrite=true to replace).",
            )
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(dest) and dest.is_dir() and not dest.is_symlink():
                return ToolResult(
                    success=False,
                    error="Destination must be the exact new path, not an existing directory.",
                )
            if src == dest:
                return ToolResult(success=False, error="Source and destination are identical.")
            if source_is_link:
                try:
                    os.replace(src, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    if os.path.lexists(dest):
                        dest.unlink()
                    shutil.move(str(src), str(dest))
            elif src.is_dir():
                if os.path.lexists(dest):
                    return ToolResult(
                        success=False, error="Directory replacement is not supported."
                    )
                try:
                    src.rename(dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.move(str(src), str(dest))
            elif overwrite:
                try:
                    os.replace(src, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.move(str(src), str(dest))
            else:
                copy_file(src, dest)
                src.unlink()
            return ToolResult(success=True, output=f"Moved {src} -> {dest}")
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))


class FsCopyTool(IsaacTool):
    """Copy a file/folder on the host (within allowed paths)."""

    name = "fs_copy"
    effect = Effect.REVERSIBLE
    description = (
        "Copy a file or folder. Both 'src' and 'dest' must be absolute paths within "
        "allowed roots. Folders are copied recursively."
    )
    risk_level = 3
    parameters = {
        "type": "object",
        "properties": {
            "src": {"type": "string", "description": "Absolute source path."},
            "overwrite": {
                "type": "boolean",
                "description": "Replace an existing file with approval. No directory merges.",
            },
            "dest": {"type": "string", "description": "Absolute destination path."},
        },
        "required": ["src", "dest"],
    }

    def classify_effect(self, **kwargs: Any) -> Effect:
        """Replacing an existing destination is irreversible; anything else can be undone."""
        if not kwargs.get("overwrite"):
            return Effect.REVERSIBLE
        return _replaces_existing(str(kwargs.get("dest", "")))

    async def execute(self, **kwargs: Any) -> ToolResult:
        src_str, dest_str = str(kwargs.get("src", "")), str(kwargs.get("dest", ""))

        # Gate 1: constitutional review for both source and destination
        blocked = _constitutional_review("fs_copy", f"copy {src_str} -> {dest_str}", src_str)
        if blocked:
            return blocked
        blocked = _constitutional_review("fs_copy", f"copy {src_str} -> {dest_str}", dest_str)
        if blocked:
            return blocked

        src, dest = _resolve(src_str), _resolve(dest_str)
        if src is None:
            return _denied(src_str)
        if dest is None:
            return _denied(dest_str)
        if not src.exists():
            return ToolResult(success=False, error=f"Source does not exist: {src_str}")
        if src.is_dir():
            protected = _has_sensitive_descendant(src)
            if protected is not None:
                return ToolResult(
                    success=False,
                    error=f"Recursive copy refused: protected descendant '{protected}'.",
                )
            if dest == src or dest.is_relative_to(src):
                return ToolResult(
                    success=False,
                    error="Destination cannot be inside the source directory.",
                )
            if dest.exists() and dest.is_dir():
                existing_protected = _has_sensitive_descendant(dest)
                if existing_protected is not None:
                    return ToolResult(
                        success=False,
                        error=(
                            "Recursive copy refused: destination contains a protected "
                            f"descendant '{existing_protected}'."
                        ),
                    )
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_dir():
                return ToolResult(
                    success=False,
                    error="Destination must be a new exact path; directory merges are refused.",
                )
            if src == dest:
                return ToolResult(success=False, error="Source and destination are identical.")
            if dest.exists() and not kwargs.get("overwrite"):
                return ToolResult(
                    success=False,
                    error="Destination exists; set overwrite=true and approve replacement.",
                )
            if src.is_dir():
                shutil.copytree(str(src), str(dest))
            else:
                copy_file(src, dest, overwrite=bool(kwargs.get("overwrite")))
            return ToolResult(success=True, output=f"Copied {src} -> {dest}")
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))
