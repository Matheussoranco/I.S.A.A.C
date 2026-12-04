"""Regression tests keeping user-facing documentation in sync with the codebase (T01 / #74)."""

from __future__ import annotations

import re
from pathlib import Path

from isaac import __version__
from isaac.mcp import server as mcp_server

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mcp_server_reports_package_version() -> None:
    """MCP server handshake must advertise the installed package version, not a stale literal."""
    assert __version__ == mcp_server.SERVER_VERSION
    response = mcp_server._handle_initialize({"id": 1, "method": "initialize", "params": {}})
    assert response["result"]["serverInfo"]["version"] == __version__


def test_limitations_heading_matches_package_version() -> None:
    """LIMITATIONS.md header must stay aligned with isaac.__version__."""
    first_line = (REPO_ROOT / "LIMITATIONS.md").read_text(encoding="utf-8").splitlines()[0]
    assert f"({__version__})" in first_line, f"Expected ({__version__}) in {first_line!r}"


def test_changelog_has_single_unreleased_heading() -> None:
    """CHANGELOG.md must contain exactly one [Unreleased] heading."""
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## \[Unreleased\]", changelog, flags=re.MULTILINE)
    assert len(headings) == 1, f"Expected 1 [Unreleased] heading, found {len(headings)}"


def test_readme_directory_structure_paths_exist() -> None:
    """Every src/isaac/<dir>/ entry listed in README.md's directory tree must exist."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Directory Structure", 1)[1].split("## Contributing", 1)[0]
    isaac_block = section.split("└── isaac/", 1)[1].split("├── tests/", 1)[0]
    subdirs = re.findall(r"│\s+[├└]── ([a-z_]+)/", isaac_block)
    assert len(subdirs) >= 15, f"Expected src/isaac/ subdirectories, parsed only: {subdirs}"
    missing = [d for d in subdirs if not (REPO_ROOT / "src" / "isaac" / d).is_dir()]
    assert not missing, f"README.md lists nonexistent src/isaac/ directories: {missing}"


def test_readme_audit_log_and_replay_claims_match_code() -> None:
    """README.md must not describe the JSONL audit log as SQLite or claim missing checkpointing."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "CREATE TABLE audit_log" not in readme
    assert "audit.jsonl" in readme
    assert "exact replay** and **time-travel debugging**" not in readme


def test_capabilities_browser_and_mcp_match_code() -> None:
    """docs/CAPABILITIES.md must describe Playwright (not CDP) and distinguish MCP server/client."""
    caps = (REPO_ROOT / "docs" / "CAPABILITIES.md").read_text(encoding="utf-8")
    assert "Playwright" in caps
    assert "Chrome DevTools Protocol" not in caps
    assert "isaac mcp-serve" in caps


def test_single_main_branch_workflow() -> None:
    """CONTRIBUTING.md, README.md, and CI workflow must agree on a single `main` branch model."""
    contributing = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "git checkout dev" not in contributing
    assert "| `dev` |" not in contributing
    assert "based on `dev`" not in contributing
    assert "← `dev`" not in readme
    assert "branches: [main, dev]" not in ci
    assert "branches: [main]" in ci
