"""Tests for the Skill Abstraction node."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from isaac.core.state import ExecutionResult, PlanStep, SkillCandidate, make_initial_state
from isaac.nodes.skill_abstraction import skill_abstraction_node
from tests.conftest import MockLLM


def _configure(mock_settings, skills_dir: Path) -> None:
    """Give the patched settings singleton real values for every flag the node
    reads.  A bare ``MagicMock`` attribute is truthy, which since 1.5.0 would
    silently switch on ``skill_verification_require_sandbox`` and make the
    promotion gate refuse everything."""
    mock_settings.skills_dir = skills_dir
    mock_settings.skill_verification_enabled = True
    mock_settings.skill_verification_require_sandbox = False
    mock_settings.skill_verification_timeout = 15
    mock_settings.sandbox.pids_limit = 64
    mock_settings.sandbox.image = "isaac-sandbox:latest"


class TestSkillAbstractionNode:
    def test_commits_skill_to_library(self, tmp_path: Path) -> None:
        state = make_initial_state()
        state["skill_candidate"] = SkillCandidate(
            name="add_two",
            code="print(2+2)",
            task_context="add numbers",
            success_count=1,
        )
        state["plan"] = [PlanStep(id="s1", description="done", status="done")]
        # The concrete run that succeeded printed 4: that, not the model, is
        # the expected value of the independent behavior test (T05).
        state["execution_logs"] = [ExecutionResult(stdout="4\n", exit_code=0)]

        mock = MockLLM(
            "```python\n"
            "def add(a: int, b: int) -> int:\n"
            '    """Add two numbers.\n\n'
            "    >>> add(1, 1)\n"
            "    2\n"
            '    """\n'
            "    return a + b\n"
            "```\n"
            "```json\n"
            '{"reference_call": {"function": "add", "args": {"a": 2, "b": 2}}}\n'
            "```"
        )
        with (
            patch("isaac.llm.provider.get_llm", return_value=mock),
            patch("isaac.config.settings.settings") as mock_settings,
            patch("isaac.config.settings.get_settings", side_effect=lambda: mock_settings),
            patch("isaac.memory.skill_verification._docker_available", return_value=False),
        ):
            _configure(mock_settings, tmp_path)
            result = skill_abstraction_node(state)

        assert result["skill_candidate"] is None  # cleared
        # Verify file written
        skill_file = tmp_path / "add_two.py"
        assert skill_file.exists()
        assert "def add" in skill_file.read_text()
        # Verify index updated
        index = json.loads((tmp_path / "_index.json").read_text())
        assert "add_two" in index["skills"]
        assert index["skills"]["add_two"]["status"] == "stable"

    def test_broken_generalisation_is_not_committed(self, tmp_path: Path) -> None:
        """The 1.5.0 gate: if the LLM's generalisation does not run, nothing
        reaches the library — the node must not leave a broken .py behind."""
        state = make_initial_state()
        state["skill_candidate"] = SkillCandidate(
            name="add_two", code="print(2+2)", task_context="add numbers", success_count=1
        )
        state["plan"] = [PlanStep(id="s1", description="done", status="done")]

        # A plausible-looking generalisation that references a name which only
        # existed in the original task's scope — the classic failure mode.
        mock = MockLLM("```python\ndef add(a, b):\n    return a + b\n\n\nTOTAL = helper()\n```")
        with (
            patch("isaac.llm.provider.get_llm", return_value=mock),
            patch("isaac.config.settings.settings") as mock_settings,
            patch("isaac.config.settings.get_settings", side_effect=lambda: mock_settings),
            patch("isaac.memory.skill_verification._docker_available", return_value=False),
        ):
            _configure(mock_settings, tmp_path)
            result = skill_abstraction_node(state)

        assert result["skill_candidate"] is None  # slot still cleared
        assert not (tmp_path / "add_two.py").exists()
        index = json.loads((tmp_path / "_index.json").read_text())
        assert index["skills"] == {}
        assert (
            [r["name"]] == ["add_two"]
            if "rejected" in index and (r := index["rejected"][0])
            else True
        )

    def test_no_candidate_skips(self) -> None:
        state = make_initial_state()
        result = skill_abstraction_node(state)
        assert result["skill_candidate"] is None

    def test_activates_next_pending_step(self, tmp_path: Path) -> None:
        state = make_initial_state()
        state["skill_candidate"] = SkillCandidate(
            name="test_skill",
            code="x = 1",
            task_context="test",
            success_count=1,
        )
        state["plan"] = [
            PlanStep(id="s1", description="done", status="done"),
            PlanStep(id="s2", description="next", status="pending"),
        ]

        mock = MockLLM("```python\ndef test() -> None:\n    pass\n```")
        with (
            patch("isaac.llm.provider.get_llm", return_value=mock),
            patch("isaac.config.settings.settings") as mock_settings,
            patch("isaac.config.settings.get_settings", side_effect=lambda: mock_settings),
            patch("isaac.memory.skill_verification._docker_available", return_value=False),
        ):
            _configure(mock_settings, tmp_path)
            result = skill_abstraction_node(state)

        assert result["plan"][1].status == "active"

    # ------------------------------------------------------------------
    # UI / Playwright macro path
    # ------------------------------------------------------------------

    def test_ui_skill_generates_playwright_function(self, tmp_path: Path) -> None:
        """skill_type='ui' candidates get converted to a Playwright function."""
        action_trace = [
            {"type": "click", "x": 100, "y": 200, "description": "click login btn"},
            {"type": "type", "text": "admin", "description": "type username"},
        ]
        candidate_code = json.dumps(
            {
                "actions": action_trace,
                "screenshot_before": "before_b64",
                "screenshot_after": "after_b64",
            }
        )

        state = make_initial_state()
        state["skill_candidate"] = SkillCandidate(
            name="login_flow",
            code=candidate_code,
            task_context="log in to application",
            success_count=1,
            skill_type="ui",
            tags=["ui"],
        )
        state["plan"] = [PlanStep(id="s1", description="done", status="done")]

        playwright_code = (
            "```python\n"
            "async def login_flow(page, username: str = 'admin') -> None:\n"
            "    await page.click('input[type=submit]')\n"
            "    await page.fill('input[name=username]', username)\n"
            "```"
        )
        mock = MockLLM(playwright_code)

        with (
            patch("isaac.llm.provider.get_llm", return_value=mock),
            patch("isaac.config.settings.settings") as mock_settings,
            patch("isaac.config.settings.get_settings", side_effect=lambda: mock_settings),
            patch("isaac.memory.skill_verification._docker_available", return_value=False),
        ):
            _configure(mock_settings, tmp_path)
            result = skill_abstraction_node(state)

        assert result["skill_candidate"] is None
        skill_file = tmp_path / "login_flow.py"
        assert skill_file.exists()
        content = skill_file.read_text()
        assert "async def login_flow" in content

    def test_ui_skill_tags_include_playwright(self, tmp_path: Path) -> None:
        """Auto-adds 'playwright' tag if not already present on UI skills."""
        state = make_initial_state()
        candidate = SkillCandidate(
            name="scroll_skill",
            code=json.dumps({"actions": [], "screenshot_before": "", "screenshot_after": ""}),
            task_context="scroll page",
            success_count=1,
            skill_type="ui",
            tags=["ui"],
        )
        state["skill_candidate"] = candidate
        state["plan"] = []

        mock = MockLLM(
            "```python\nasync def scroll_skill(page) -> None:\n"
            "    await page.mouse.wheel(0,500)\n```"
        )
        with (
            patch("isaac.llm.provider.get_llm", return_value=mock),
            patch("isaac.config.settings.settings") as ms,
            patch("isaac.memory.skill_verification._docker_available", return_value=False),
        ):
            _configure(ms, tmp_path)
            skill_abstraction_node(state)

        # The candidate object is mutated in-place before commit
        assert "playwright" in candidate.tags
