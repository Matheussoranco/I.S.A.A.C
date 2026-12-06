"""#128: the sandbox's ``nobody`` user must be able to read its /input mount on Linux."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from isaac.sandbox import mounts
from isaac.sandbox.executor import CodeExecutor

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")


@posix_only
def test_staged_input_is_readable_inside_but_parent_is_private() -> None:
    with mounts.staged_input(prefix="isaac-test-") as inner:
        (inner / "task.py").write_text("print(1)", encoding="utf-8")
        (inner / "sub").mkdir()
        (inner / "sub" / "data.txt").write_text("x", encoding="utf-8")
        mounts.make_container_readable(inner)

        assert stat.S_IMODE(inner.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(inner.stat().st_mode) == 0o755
        assert stat.S_IMODE((inner / "sub").stat().st_mode) == 0o755
        assert stat.S_IMODE((inner / "task.py").stat().st_mode) == 0o644
        assert stat.S_IMODE((inner / "sub" / "data.txt").stat().st_mode) == 0o644
        parent = inner.parent
    assert not parent.exists()


def test_mount_mode_adds_private_selinux_label_only_when_enforcing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    flag = tmp_path / "enforce"
    monkeypatch.setattr(mounts, "SELINUX_ENFORCE", flag)
    assert mounts.input_mount_mode() == "ro"
    flag.write_text("0", encoding="utf-8")
    assert mounts.input_mount_mode() == "ro"
    flag.write_text("1", encoding="utf-8")
    assert mounts.input_mount_mode() == "ro,Z"


@posix_only
def test_executor_mounts_a_readable_dir_with_the_mount_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    class FakeManager:
        def create_container(self, *, command: list[str], volumes: dict) -> str:
            ((src, spec),) = volumes.items()
            seen["mode"] = spec["mode"]
            seen["dir_mode"] = stat.S_IMODE(os.stat(src).st_mode)
            seen["file_mode"] = stat.S_IMODE(os.stat(Path(src) / "task.py").st_mode)
            seen["src"] = src
            return "c"

        def start(self, _c: str) -> None: ...

        def wait(self, _c: str) -> int:
            return 0

        def logs(self, _c: str) -> tuple[str, str]:
            return ("ok", "")

        def destroy(self, _c: str) -> None: ...

    flag = tmp_path / "enforce"
    flag.write_text("1", encoding="utf-8")
    monkeypatch.setattr(mounts, "SELINUX_ENFORCE", flag)
    executor = CodeExecutor.__new__(CodeExecutor)
    executor._manager = FakeManager()  # type: ignore[attr-defined]

    result = executor.execute("print('ok')")

    assert result.exit_code == 0
    assert seen["mode"] == "ro,Z"
    assert seen["dir_mode"] == 0o755
    assert seen["file_mode"] == 0o644
    assert not Path(seen["src"]).exists()
