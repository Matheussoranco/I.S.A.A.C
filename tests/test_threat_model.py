"""Keep docs/THREAT_MODEL.md linked to real tests and issues (T02 / #75).

Every threat row must cite a test that exists, or an issue that tracks the gap.
A renamed or deleted test fails here instead of leaving a dead link.
"""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
THREAT_MODEL = REPO_ROOT / "docs" / "THREAT_MODEL.md"
CONTEXT = REPO_ROOT / "CONTEXT.md"
ADR_DIR = REPO_ROOT / "docs" / "adr"

TEST_REF = re.compile(r"`(tests/[\w/]+\.py)::([\w:]+)`")
ISSUE_REF = re.compile(r"#(\d+)\b")
STATUSES = {"Mitigated", "Partial", "Open"}


def _table(heading: str, id_prefix: str) -> list[list[str]]:
    text = THREAT_MODEL.read_text(encoding="utf-8")
    section = text.split(f"## {heading}", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        if line.startswith(f"| {id_prefix}"):
            # Split on unescaped pipes only: threat text may contain `curl \| sh`.
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
            rows.append(cells)
    return rows


def _ids(heading: str, prefix: str) -> set[str]:
    return {row[0] for row in _table(heading, prefix)}


def _threats() -> list[list[str]]:
    return _table("Threats", "T-")


@cache
def _defined_tests(path: str) -> set[str]:
    """Return ``func`` and ``Class::func`` names for every test in *path*."""
    tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(f"{node.name}::{item.name}")
    return names


def test_threat_table_is_not_empty_and_ids_are_unique() -> None:
    ids = [row[0] for row in _threats()]
    assert len(ids) >= 20, f"expected a full threat table, parsed {len(ids)} rows"
    assert len(ids) == len(set(ids)), "duplicate threat IDs"


def test_assets_attackers_and_boundaries_are_defined() -> None:
    assert _ids("Assets", "A"), "no assets defined"
    assert _ids("Attackers", "X"), "no attackers defined"
    assert _ids("Trust boundaries", "B"), "no trust boundaries defined"


@pytest.mark.parametrize("row", _threats(), ids=lambda row: row[0])
def test_threat_row_uses_defined_ids_and_known_status(row: list[str]) -> None:
    assert len(row) == 8, f"{row[0]}: expected 8 columns, got {len(row)}"
    tid, _threat, assets, attackers, boundary, _target, status, _evidence = row
    for column, heading, prefix in (
        (assets, "Assets", "A"),
        (attackers, "Attackers", "X"),
        (boundary, "Trust boundaries", "B"),
    ):
        used = {x.strip() for x in column.split(",")}
        unknown = used - _ids(heading, prefix)
        assert not unknown, f"{tid}: undefined {heading.lower()} {sorted(unknown)}"
    assert status in STATUSES, f"{tid}: unknown status {status!r}"


@pytest.mark.parametrize("row", _threats(), ids=lambda row: row[0])
def test_every_threat_links_to_a_test_or_issue(row: list[str]) -> None:
    tid, status, evidence = row[0], row[6], row[7]
    tests = TEST_REF.findall(evidence)
    issues = ISSUE_REF.findall(evidence)
    assert tests or issues, f"{tid}: no linked test or issue"
    if status == "Mitigated":
        assert tests, f"{tid}: a Mitigated threat must cite at least one test"
    else:
        assert issues, f"{tid}: a {status} threat must cite the issue that owns the gap"


def test_linked_tests_exist() -> None:
    missing = []
    for row in _threats():
        for path, name in TEST_REF.findall(row[7]):
            if not (REPO_ROOT / path).is_file():
                missing.append(f"{row[0]}: {path} (file missing)")
            elif name not in _defined_tests(path):
                missing.append(f"{row[0]}: {path}::{name}")
    assert not missing, "threat model links to tests that do not exist:\n" + "\n".join(missing)


def test_summary_counts_match_the_table() -> None:
    by_status: dict[str, set[str]] = {s: set() for s in STATUSES}
    for row in _threats():
        by_status[row[6]].add(row[0])
    for summary in _table("Summary", ""):
        if summary[0] not in STATUSES:
            continue
        status, count, listed = summary[0], int(summary[1]), summary[2]
        listed_ids = {x.strip() for x in listed.split(",")}
        assert listed_ids == by_status[status], f"summary for {status} is out of date"
        assert count == len(by_status[status]), f"summary count for {status} is out of date"


def test_context_glossary_and_adrs_exist() -> None:
    glossary = CONTEXT.read_text(encoding="utf-8")
    for term in ("**Approval**", "**External content**", "**Provenance**", "**Sandbox**"):
        assert term in glossary, f"CONTEXT.md is missing {term}"
    adrs = sorted(p.name for p in ADR_DIR.glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert adrs, "docs/adr/ has no ADRs"
    numbers = [int(name[:4]) for name in adrs]
    assert numbers == list(range(1, len(numbers) + 1)), f"ADR numbers have gaps: {adrs}"


def test_adr_links_in_threat_model_resolve() -> None:
    text = THREAT_MODEL.read_text(encoding="utf-8")
    for link in re.findall(r"\]\((adr/[^)]+\.md)\)", text):
        assert (THREAT_MODEL.parent / link).is_file(), f"broken ADR link: {link}"
