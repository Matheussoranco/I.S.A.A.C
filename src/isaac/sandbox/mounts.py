"""Stage files for the sandbox's read-only ``/input`` mount (#128).

The container runs as ``nobody`` with every capability dropped, so on a Linux
host it can read the mounted directory only if the plain permission bits let
"other" read it, and, on SELinux-enforcing hosts, only if the directory carries
a container label. ``tempfile.mkdtemp`` gives 0700 and no label, which works on
Docker Desktop for Windows (its file sharing ignores both) and fails on Linux.

The fix keeps the staged files away from other local users: they live in an
inner directory (0755, files 0644) inside a private 0700 parent. Other users
cannot reach the inner directory; the container only ever sees the mount.
Nothing about the container itself changes: still ``nobody``, read-only, no
network.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

#: Kernel flag that reads "1" when SELinux is enforcing.
SELINUX_ENFORCE = Path("/sys/fs/selinux/enforce")


def selinux_enforcing() -> bool:
    try:
        return SELINUX_ENFORCE.read_text(encoding="ascii").strip() == "1"
    except OSError:
        return False


def input_mount_mode(base: str = "ro") -> str:
    """Bind-mount mode for ``/input``: add a private SELinux label when needed."""
    return f"{base},Z" if selinux_enforcing() else base


def make_container_readable(root: Path) -> None:
    """Directories 0755 and files 0644 under *root* (no-op on Windows)."""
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
    """Yield an inner staging directory inside a private parent; remove both after."""
    parent = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
    inner = parent / "input"
    inner.mkdir()
    try:
        yield inner
    finally:
        shutil.rmtree(parent, ignore_errors=True)
