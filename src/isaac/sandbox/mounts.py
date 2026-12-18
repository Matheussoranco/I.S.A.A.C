
from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SELINUX_ENFORCE = Path("/sys/fs/selinux/enforce")


def selinux_enforcing() -> bool:
    try:
        return SELINUX_ENFORCE.read_text(encoding="ascii").strip() == "1"
    except OSError:
        return False


def input_mount_mode(base: str = "ro") -> str:
    return f"{base},Z" if selinux_enforcing() else base


def make_container_readable(root: Path) -> None:
    if os.name == "nt":
        return
    root.chmod(0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            (Path(dirpath) / name).chmod(0o755)
        for name in filenames:
            (Path(dirpath) / name).chmod(0o644)


@contextmanager
def staged_input(prefix: str = "isaac_sandbox_") -> Iterator[Path]:
    parent = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
    inner = parent / "input"
    inner.mkdir()
    try:
        yield inner
    finally:
        shutil.rmtree(parent, ignore_errors=True)
