"""The sandbox entrypoints must be checked out with LF endings, on Windows too."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    not shutil.which("git") or not (ROOT / ".git").exists(), reason="needs a git checkout"
)
@pytest.mark.parametrize(
    "script", ["sandbox_image/entrypoint.sh", "sandbox_image_ui/entrypoint_ui.sh"]
)
def test_entrypoint_is_checked_out_with_lf(script: str) -> None:
    out = subprocess.run(
        ["git", "check-attr", "eol", "--", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip().endswith("eol: lf")
    assert b"\r\n" not in (ROOT / script).read_bytes()
