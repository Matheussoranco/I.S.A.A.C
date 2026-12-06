"""T05 (#78): a Skill becomes stable only on behavioral evidence independent of its code.

A doctest, ``_selftest()`` or example call written by the same model in the same
source proves only that the code agrees with itself. These tests pin the rule
that promotion needs **behavior tests** whose expected values come from outside
the generated code: the observed output of the run that succeeded, or a User or
curated case.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from isaac.core.state import ExecutionResult, SkillCandidate
from isaac.memory.skill_library import SkillLibrary
from isaac.memory.skill_verification import SkillVerifier

VERIFY_TIMEOUT = 15

# Wrong on purpose: rounds half-way values down, and its own doctest agrees.
WRONG_ROUND_WITH_MATCHING_DOCTEST = '''
def round_half_up(x: float) -> int:
    """Round to the nearest integer, halves away from zero.

    >>> round_half_up(2.5)
    2
    """
    return int(x)
'''

RIGHT_ROUND = '''
import math


def round_half_up(x: float) -> int:
    """Round to the nearest integer, halves away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))
'''

INDEPENDENT_ROUND_TESTS = [
    {"function": "round_half_up", "args": {"x": 2.5}, "expected": 3, "source": "curated"},
    {"function": "round_half_up", "args": {"x": -2.5}, "expected": -3, "source": "curated"},
]


@pytest.fixture(autouse=True)
def host_verifier(monkeypatch: pytest.MonkeyPatch) -> SkillVerifier:
    """Host fallback, explicitly opted in for this unit module only."""
    from isaac.memory import skill_verification

    verifier = SkillVerifier(timeout=VERIFY_TIMEOUT, require_sandbox=False)
    monkeypatch.setattr(skill_verification, "_verifier", verifier)
    return verifier


def _candidate(name: str, code: str, **kw: Any) -> SkillCandidate:
    return SkillCandidate(name=name, code=code, task_context="test", **kw)


class TestIndependence:
    def test_wrong_skill_with_passing_self_doctest_is_not_promoted(
        self, host_verifier: SkillVerifier, tmp_path: Path
    ) -> None:
        candidate = _candidate(
            "round_half_up",
            WRONG_ROUND_WITH_MATCHING_DOCTEST,
            behavior_tests=INDEPENDENT_ROUND_TESTS,
        )
        outcome = host_verifier.verify(candidate)
        assert not outcome.verified
        failed = {c.name for c in outcome.checks if c.status == "failed"}
        assert "behavior_test" in failed

        lib = SkillLibrary(tmp_path)
        assert not lib.commit(candidate).promoted
        assert lib.list_names() == []

    def test_self_written_doctest_alone_is_not_stable(self, host_verifier: SkillVerifier) -> None:
        outcome = host_verifier.verify(
            _candidate("round_half_up", WRONG_ROUND_WITH_MATCHING_DOCTEST)
        )
        assert not outcome.verified
        assert outcome.evidence == "self_test"
        assert "independent" in outcome.reason

    def test_example_without_expected_value_is_not_behavioral(
        self, host_verifier: SkillVerifier
    ) -> None:
        outcome = host_verifier.verify(
            _candidate(
                "scale",
                "def scale(v, k):\n    return v * k\n",
                input_schema={"example": {"v": 2, "k": 3}},
            )
        )
        assert not outcome.verified
        assert outcome.evidence == "self_test"

    def test_passing_independent_tests_promote_to_stable(self, tmp_path: Path) -> None:
        lib = SkillLibrary(tmp_path)
        outcome = lib.commit(
            _candidate("round_half_up", RIGHT_ROUND, behavior_tests=INDEPENDENT_ROUND_TESTS)
        )
        assert outcome.promoted, outcome.reason
        assert outcome.evidence == "behaviour"
        meta = lib.get_metadata("round_half_up")
        assert meta is not None
        assert meta["status"] == "stable"
        assert meta["behavior_tests"] == INDEPENDENT_ROUND_TESTS
        assert lib.list_names() == ["round_half_up"]

    def test_expected_stdout_compares_printed_output(self, host_verifier: SkillVerifier) -> None:
        code = "def shout(word):\n    print(word.upper() + '!')\n"
        ok = host_verifier.verify(
            _candidate(
                "shout",
                code,
                behavior_tests=[{"args": {"word": "hi"}, "expected_stdout": "HI!"}],
            )
        )
        bad = host_verifier.verify(
            _candidate(
                "shout",
                code,
                behavior_tests=[{"args": {"word": "hi"}, "expected_stdout": "hi"}],
            )
        )
        assert ok.verified, ok.reason
        assert not bad.verified

    def test_expected_stdout_matches_a_returned_value_printed_by_the_original(
        self, host_verifier: SkillVerifier
    ) -> None:
        """The concrete run printed ``[[3, 1], [4, 2]]``; the skill returns the list."""
        code = "def rotate(grid):\n    return [list(r) for r in zip(*grid[::-1])]\n"
        outcome = host_verifier.verify(
            _candidate(
                "rotate",
                code,
                behavior_tests=[
                    {"args": {"grid": [[1, 2], [3, 4]]}, "expected_stdout": "[[3, 1], [4, 2]]"}
                ],
            )
        )
        assert outcome.verified, outcome.reason

    def test_file_fixtures_and_final_file_state(self, host_verifier: SkillVerifier) -> None:
        code = (
            "import os\n\n"
            "def rename(directory='.', old='.txt', new='.md'):\n"
            "    for f in os.listdir(directory):\n"
            "        if f.endswith(old):\n"
            "            os.rename(os.path.join(directory, f),"
            " os.path.join(directory, f[: -len(old)] + new))\n"
        )
        case = {
            "args": {},
            "files": {"a.txt": "alpha", "b.csv": "keep"},
            "expected_files": {"a.md": "alpha", "b.csv": "keep"},
            "absent_files": ["a.txt"],
        }
        ok = host_verifier.verify(_candidate("rename", code, behavior_tests=[case]))
        assert ok.verified, ok.reason

        broken = code.replace("f[: -len(old)] + new", "f + new")  # a.txt -> a.txt.md
        bad = host_verifier.verify(_candidate("rename", broken, behavior_tests=[case]))
        assert not bad.verified

    def test_file_fixture_paths_cannot_escape(self, host_verifier: SkillVerifier) -> None:
        outcome = host_verifier.verify(
            _candidate(
                "f",
                "def f():\n    return 1\n",
                behavior_tests=[{"args": {}, "expected": 1, "files": {"../evil.txt": "x"}}],
            )
        )
        assert not outcome.verified

    def test_a_test_naming_a_missing_function_fails(self, host_verifier: SkillVerifier) -> None:
        outcome = host_verifier.verify(
            _candidate(
                "round_half_up",
                RIGHT_ROUND,
                behavior_tests=[{"function": "nope", "args": {}, "expected": 1}],
            )
        )
        assert not outcome.verified


class TestLibraryStatus:
    def test_gate_disabled_commit_is_a_candidate_not_stable(self, tmp_path: Path) -> None:
        lib = SkillLibrary(tmp_path)
        lib.commit(_candidate("unchecked", "def f():\n    return 1\n"), verify=False)

        assert lib.get_metadata("unchecked")["status"] == "candidate"  # type: ignore[index]
        assert lib.list_names() == []
        assert lib.search("unchecked") == []
        assert lib.get_code("unchecked") is None
        assert lib.list_names(include_candidates=True) == ["unchecked"]
        assert lib.get_code("unchecked", include_candidates=True) is not None

    def test_stats_count_stable_and_candidate(self, tmp_path: Path) -> None:
        lib = SkillLibrary(tmp_path)
        lib.commit(_candidate("round_half_up", RIGHT_ROUND, behavior_tests=INDEPENDENT_ROUND_TESTS))
        lib.commit(_candidate("unchecked", "def f():\n    return 1\n"), verify=False)
        stats = lib.promotion_stats()
        assert stats["status_breakdown"] == {"stable": 1, "candidate": 1}


class TestReclassification:
    def _legacy_library(self, root: Path) -> None:
        """A 0.2.0 manifest as written before T05: doctest and import evidence."""
        (root / "doubler.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
        (root / "adder.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        manifest = {
            "version": "0.2.0",
            "skills": {
                "doubler": {
                    "name": "doubler",
                    "file": "doubler.py",
                    "verified": True,
                    "verification_evidence": "behaviour",
                    "verification": {"checks": [{"name": "doctest", "status": "passed"}]},
                },
                "adder": {
                    "name": "adder",
                    "file": "adder.py",
                    "verified": False,
                    "verification_evidence": "import",
                },
            },
            "rejected": [],
        }
        (root / "_index.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_legacy_skills_become_candidates_on_load(self, tmp_path: Path) -> None:
        self._legacy_library(tmp_path)
        lib = SkillLibrary(tmp_path)

        assert lib.list_names() == []
        assert sorted(lib.list_names(include_candidates=True)) == ["adder", "doubler"]
        doubler = lib.get_metadata("doubler")
        assert doubler is not None
        assert doubler["status"] == "candidate"
        assert doubler["verified"] is False
        assert "independent" in doubler["reclassified_reason"]
        assert doubler["reclassified_from"] == "behaviour"

    def test_reclassification_is_persisted_once(self, tmp_path: Path) -> None:
        self._legacy_library(tmp_path)
        SkillLibrary(tmp_path)
        manifest = json.loads((tmp_path / "_index.json").read_text(encoding="utf-8"))
        assert manifest["version"] == "0.3.0"
        assert {m["status"] for m in manifest["skills"].values()} == {"candidate"}


class TestAbstractionNode:
    def test_reference_test_uses_observed_stdout_not_model_text(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from isaac.nodes import skill_abstraction

        reply = (
            "```python\ndef rotate(grid):\n    return [list(r) for r in zip(*grid[::-1])]\n```\n"
            "```json\n"
            '{"reference_call": {"function": "rotate", "args": {"grid": [[1, 2], [3, 4]]}},'
            ' "expected": "made up by the model"}\n'
            "```"
        )
        fake_llm = SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(content=reply))
        committed: list[SkillCandidate] = []

        class _Lib:
            def __init__(self, _path: Path) -> None:
                pass

            def commit(self, candidate: SkillCandidate, **_kw: Any) -> Any:
                committed.append(candidate)
                return SimpleNamespace(promoted=True, evidence="behaviour", reason="")

        monkeypatch.setattr("isaac.llm.provider.get_llm", lambda *_a, **_k: fake_llm)
        monkeypatch.setattr("isaac.memory.skill_library.SkillLibrary", _Lib)

        state = {
            "skill_candidate": SkillCandidate(
                name="rotate",
                code="grid = [[1,2],[3,4]]\nprint([list(r) for r in zip(*grid[::-1])])",
                task_context="rotate a grid",
            ),
            "plan": [],
            "execution_logs": [ExecutionResult(stdout="[[3, 1], [4, 2]]\n", exit_code=0)],
        }
        skill_abstraction.skill_abstraction_node(state)  # type: ignore[arg-type]

        assert len(committed) == 1
        tests = committed[0].behavior_tests
        assert tests == [
            {
                "function": "rotate",
                "args": {"grid": [[1, 2], [3, 4]]},
                "expected_stdout": "[[3, 1], [4, 2]]",
                "source": "observed_run",
            }
        ]

    def test_no_successful_run_means_no_reference_test(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from isaac.nodes import skill_abstraction

        reply = (
            "```python\ndef f(x):\n    return x\n```\n"
            '```json\n{"reference_call": {"function": "f", "args": {"x": 1}}}\n```'
        )
        fake_llm = SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(content=reply))
        committed: list[SkillCandidate] = []

        class _Lib:
            def __init__(self, _path: Path) -> None:
                pass

            def commit(self, candidate: SkillCandidate, **_kw: Any) -> Any:
                committed.append(candidate)
                return SimpleNamespace(promoted=False, evidence="self_test", reason="")

        monkeypatch.setattr("isaac.llm.provider.get_llm", lambda *_a, **_k: fake_llm)
        monkeypatch.setattr("isaac.memory.skill_library.SkillLibrary", _Lib)
        state = {
            "skill_candidate": SkillCandidate(name="f", code="print(1)", task_context="t"),
            "plan": [],
            "execution_logs": [ExecutionResult(stdout="1\n", exit_code=1)],
        }
        skill_abstraction.skill_abstraction_node(state)  # type: ignore[arg-type]
        assert committed[0].behavior_tests == []
