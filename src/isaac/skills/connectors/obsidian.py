
from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from isaac.skills.connectors.base import BaseConnector

logger = logging.getLogger(__name__)

MAX_SCAN_FILES = 5_000
SCAN_TIMEOUT_SECONDS = 10.0
MAX_NOTES_RETURNED = 200
MAX_SEARCH_MATCHES = 20


class ObsidianConnector(BaseConnector):

    name = "obsidian"
    description = (
        "Access a local Obsidian vault: read, write, search, and list markdown notes. "
        "Requires ISAAC_OBSIDIAN_VAULT_PATH."
    )
    requires_env: ClassVar[list[str]] = ["ISAAC_OBSIDIAN_VAULT_PATH"]

    def _vault_root(self) -> Path:
        from isaac.config.settings import get_settings, resolve_env

        cfg = get_settings().obsidian_vault_path or resolve_env("ISAAC_OBSIDIAN_VAULT_PATH")
        raw = cfg.strip()
        if not raw:
            raise RuntimeError("Obsidian connector unavailable — missing ISAAC_OBSIDIAN_VAULT_PATH")
        return Path(raw).expanduser().resolve()

    def _validate_path(self, target: Path) -> Path:
        vault = self._vault_root()
        resolved = target.resolve()
        try:
            if hasattr(resolved, "is_relative_to"):
                if not resolved.is_relative_to(vault):
                    raise PermissionError(f"Path escapes the vault: {resolved}")
            else:
                resolved.relative_to(vault)
        except ValueError:
            raise PermissionError(f"Path escapes the vault: {resolved}") from None
        return resolved

    def _iter_markdown(
        self, base: Path, vault: Path, *, max_files: int = MAX_SCAN_FILES
    ) -> list[Path]:
        out: list[Path] = []
        deadline = time.monotonic() + SCAN_TIMEOUT_SECONDS
        scanned = 0
        for p in sorted(base.rglob("*.md")):
            scanned += 1
            if scanned > max_files or time.monotonic() > deadline:
                logger.warning("Obsidian scan truncated at %d files (vault=%s)", scanned, vault)
                break
            try:
                parts = p.relative_to(vault).parts
            except ValueError:
                continue
            if any(part.startswith(".") for part in parts):
                continue
            out.append(p)
            if len(out) >= MAX_NOTES_RETURNED and max_files >= MAX_NOTES_RETURNED:
                pass
        return out

    def run(self, **kwargs: Any) -> dict[str, Any]:
        action: str = kwargs.get("action", "list")

        try:
            handlers = {
                "list": self._list_notes,
                "read": self._read_note,
                "write": self._write_note,
                "search": self._search_notes,
            }
            handler = handlers.get(action)
            if handler is None:
                return {"error": f"Unknown action: {action}"}
            return handler(**kwargs)
        except PermissionError as exc:
            return {"error": str(exc)}
        except Exception as exc:
            logger.error("Obsidian %s failed: %s", action, exc)
            return {"error": str(exc)}

    def _list_notes(self, **kwargs: Any) -> dict[str, Any]:
        vault = self._vault_root()
        folder = kwargs.get("folder", "")
        base = self._validate_path(vault / folder) if folder else vault

        notes: list[str] = []
        for p in self._iter_markdown(base, vault):
            notes.append(str(p.relative_to(vault)))
        return {"vault": str(vault), "notes": notes[:MAX_NOTES_RETURNED]}

    def _read_note(self, **kwargs: Any) -> dict[str, Any]:
        vault = self._vault_root()
        rel_path = kwargs.get("path", "")
        if not rel_path:
            return {"error": "Missing 'path'"}

        target = self._validate_path(vault / rel_path)
        if not target.exists():
            return {"error": f"Note not found: {rel_path}"}

        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "path": rel_path,
            "content": content[:20_000],
            "size_bytes": target.stat().st_size,
        }

    def _write_note(self, **kwargs: Any) -> dict[str, Any]:
        vault = self._vault_root()
        rel_path = kwargs.get("path", "")
        content = kwargs.get("content", "")
        if not rel_path:
            return {"error": "Missing 'path'"}

        target = self._validate_path(vault / rel_path)
        existed = target.exists()

        backup_path = ""
        if existed:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup = target.with_name(f"{target.name}.{stamp}.isaac_backup.md")
            backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
            backup_path = str(backup.relative_to(vault))

        target.parent.mkdir(parents=True, exist_ok=True)
        target = self._validate_path((vault / rel_path).resolve())
        target.write_text(content, encoding="utf-8")

        result: dict[str, Any] = {
            "status": "updated" if existed else "created",
            "path": rel_path,
            "size_bytes": len(content.encode("utf-8")),
        }
        if backup_path:
            result["backup"] = backup_path
        return result

    def _search_notes(self, **kwargs: Any) -> dict[str, Any]:
        vault = self._vault_root()
        query = kwargs.get("query", "").lower()
        folder = kwargs.get("folder", "")
        if not query:
            return {"error": "Missing 'query'"}

        base = self._validate_path(vault / folder) if folder else vault

        matches: list[dict[str, Any]] = []
        for p in self._iter_markdown(base, vault):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if query in text.lower():
                idx = text.lower().index(query)
                start = max(0, idx - 80)
                end = min(len(text), idx + len(query) + 80)
                snippet = text[start:end].replace("\n", " ")
                matches.append(
                    {
                        "path": str(p.relative_to(vault)),
                        "snippet": snippet,
                    }
                )
            if len(matches) >= MAX_SEARCH_MATCHES:
                break

        return {"query": query, "matches": matches}
