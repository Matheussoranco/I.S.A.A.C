
from __future__ import annotations

import logging
import time
from pathlib import Path

from isaac.core.state import ExecutionResult
from isaac.sandbox.manager import SandboxManager
from isaac.sandbox.mounts import input_mount_mode, make_container_readable, staged_input
from isaac.sandbox.security import SecurityPolicy, default_policy

logger = logging.getLogger(__name__)


class CodeExecutor:

    def __init__(
        self,
        image: str | None = None,
        policy: SecurityPolicy | None = None,
    ) -> None:
        from isaac.config.settings import settings

        self._image = image or settings.sandbox.image
        self._policy = policy or default_policy()
        self._manager = SandboxManager(self._image, self._policy)

    def execute(
        self,
        code: str,
        *,
        extra_files: dict[str, str] | None = None,
    ) -> ExecutionResult:
        import ast

        try:
            tree = ast.parse(code)
            _BLOCKED_MODULES = frozenset(
                {
                    "os",
                    "socket",
                    "subprocess",
                    "ctypes",
                    "importlib",
                    "sys",
                    "multiprocessing",
                    "pty",
                    "fcntl",
                    "signal",
                    "resource",
                    "platform",
                    "shutil",
                    "tempfile",
                    "glob",
                    "builtins",
                    "imp",
                    "runpy",
                    "code",
                    "codeop",
                    "posix",
                    "nt",
                    "mmap",
                    "select",
                    "selectors",
                    "threading",
                    "_thread",
                    "concurrent",
                }
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in _BLOCKED_MODULES:
                            return ExecutionResult(
                                stdout="",
                                stderr=(
                                    f"SecurityError: Import of module '{alias.name}' is blocked."
                                ),
                                exit_code=1,
                                duration_ms=0.0,
                            )
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    if top in _BLOCKED_MODULES:
                        return ExecutionResult(
                            stdout="",
                            stderr=f"SecurityError: Import from module '{node.module}' is blocked.",
                            exit_code=1,
                            duration_ms=0.0,
                        )
        except SyntaxError as e:
            return ExecutionResult(
                stdout="",
                stderr=f"SyntaxError: {e.msg} at line {e.lineno}",
                exit_code=1,
                duration_ms=0.0,
            )

        with staged_input(prefix="isaac_sandbox_") as root:
            return self._run_staged(root, code, extra_files)

    def _run_staged(
        self, root: Path, code: str, extra_files: dict[str, str] | None
    ) -> ExecutionResult:
        task_file = root / "task.py"
        task_file.write_text(code, encoding="utf-8")

        for relative, content in (extra_files or {}).items():
            target = (root / relative).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                return ExecutionResult(
                    stdout="",
                    stderr=f"SecurityError: extra file path escapes sandbox: {relative!r}",
                    exit_code=1,
                    duration_ms=0.0,
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        make_container_readable(root)
        volumes = {
            str(root): {"bind": "/input", "mode": input_mount_mode("ro")},
        }

        t0 = time.perf_counter()
        container = None
        try:
            container = self._manager.create_container(
                command=["python", "/input/task.py"],
                volumes=volumes,
            )
            self._manager.start(container)
            exit_code = self._manager.wait(container)
            stdout, stderr = self._manager.logs(container)
            duration_ms = (time.perf_counter() - t0) * 1000
        finally:
            if container is not None:
                self._manager.destroy(container)

        result = ExecutionResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_ms=round(duration_ms, 2),
        )
        logger.info(
            "Sandbox execution finished: exit=%d  duration=%.1fms",
            exit_code,
            duration_ms,
        )
        return result

    def close(self) -> None:
        self._manager.close()
