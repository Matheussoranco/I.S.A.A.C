
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_workspace: ContextVar[Path | None] = ContextVar("isaac_workspace", default=None)


def current_workspace() -> Path | None:
    return _workspace.get()


@contextmanager
def workspace_scope(root: Path) -> Iterator[Path]:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = _workspace.set(root)
    try:
        yield root
    finally:
        _workspace.reset(token)


def allowed_roots() -> list[Path]:
    scoped = current_workspace()
    if scoped is not None:
        return [scoped]
    from isaac.config.settings import get_settings

    return [Path(p).expanduser().resolve() for p in get_settings().allowed_paths]


def is_isaac_private(target: Path) -> bool:
    from isaac.config.profiles import isaac_root
    from isaac.config.settings import get_settings

    home = Path(get_settings().isaac_home).expanduser().resolve()
    shared = [home / "workspace"]
    scoped = current_workspace()
    if scoped is not None:
        shared.append(scoped)
    if any(target.is_relative_to(root) for root in shared):
        return False
    private = {home, isaac_root().expanduser().resolve()}
    return any(target.is_relative_to(root) for root in private)


def resolve_allowed(path: str | Path) -> Path | None:
    from isaac.security.path_policy import is_sensitive_path

    try:
        raw = Path(path).expanduser()
        if not str(path) or not raw.is_absolute():
            return None
        target = raw.resolve()
        if is_sensitive_path(raw) or is_sensitive_path(target) or is_isaac_private(target):
            return None
        if any(target.is_relative_to(root) for root in allowed_roots()):
            return target
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def resolve_allowed_link(path: str | Path) -> Path | None:
    from isaac.security.path_policy import is_sensitive_path

    try:
        raw = Path(path).expanduser()
        if not str(path) or not raw.is_absolute() or raw.name in ("", ".", ".."):
            return None
        candidate = raw.parent.resolve() / raw.name
        if is_sensitive_path(raw) or is_sensitive_path(candidate) or is_isaac_private(candidate):
            return None
        if any(candidate.parent.is_relative_to(root) for root in allowed_roots()):
            return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    return None
