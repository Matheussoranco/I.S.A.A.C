"""Shared CLI logging and isolated command execution helpers."""

from __future__ import annotations

import logging


def setup_logging(verbose: bool = False) -> None:
    """Configure standard CLI logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(name)-30s  %(levelname)-7s  %(message)s",
    )


def run_command(command: str, *, timeout: float = 60.0) -> str:
    """Run a CLI command in an isolated subprocess and return its output.

    Avoids ``typer.testing.CliRunner`` which mutates process-global
    ``sys.stdout``/``sys.stderr`` and is not thread-safe in FastAPI workers.
    """
    import os
    import shlex
    import subprocess
    import sys

    parts = shlex.split(command, posix=os.name != "nt")
    args = [
        part[1:-1] if len(part) > 1 and part[0] == part[-1] and part[0] in {"'", '"'} else part
        for part in parts
    ]
    if not args:
        raise ValueError("Empty command.")
    completed = subprocess.run(
        [sys.executable, "-m", "isaac", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        detail = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or f"Command exited with status {completed.returncode}"
        )
        raise RuntimeError(detail)
    return completed.stdout
