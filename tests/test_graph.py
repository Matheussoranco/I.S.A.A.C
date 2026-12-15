"""Tests for transition/routing logic."""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.messages import AIMessage

from isaac.core.graph import _prepare_turn_messages, _retain_turn_messages
from isaac.core.state import ErrorEntry, PlanStep, SkillCandidate, make_initial_state
from isaac.core.transitions import (
    after_guard,
    after_planner,
    after_reflection,
    after_skill_abstraction,
)


def test_interactive_turn_retains_prior_exchange() -> None:
    first = _prepare_turn_messages([], "My name is Ada")
    prior = _retain_turn_messages(first, [AIMessage(content="Hello Ada")])
    second = _prepare_turn_messages(prior, "What is my name?")
    assert [message.content for message in second] == [
        "My name is Ada",
        "Hello Ada",
        "What is my name?",
    ]


def test_build_and_run_fails_closed_when_sanitizer_raises(monkeypatch, caplog, capsys) -> None:
    from unittest.mock import MagicMock

    from isaac.core import graph as graph_module

    inputs = iter(["malicious payload", "quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    fake_compiled = MagicMock()
    monkeypatch.setattr(graph_module, "build_graph", lambda: fake_compiled)
    monkeypatch.setattr(graph_module, "shutdown_ui_executor", lambda: None)
    monkeypatch.setattr("isaac.tools.register_all_tools", lambda: None)
    monkeypatch.setattr("isaac.background.heartbeat.start_scheduler", lambda: None)
    monkeypatch.setattr("isaac.background.heartbeat.stop_scheduler", lambda: None)
    monkeypatch.setattr("isaac.security.audit.audit", lambda *a, **k: None)

    def boom(_text: str) -> str:
        raise RuntimeError("sanitizer broken")

    monkeypatch.setattr(graph_module, "_sanitize_user_input", boom)

    with caplog.at_level("ERROR"):
        rc = graph_module.build_and_run()

    assert rc == 0
    fake_compiled.stream.assert_not_called()
    assert "fail-closed" in caplog.text
    assert "blocked" in capsys.readouterr().out.lower()


def test_build_graph_accepts_checkpointer() -> None:
    from langgraph.checkpoint.memory import MemorySaver

    from isaac.core.graph import build_graph

    saver = MemorySaver()
    compiled = build_graph(checkpointer=saver)
    assert compiled.checkpointer is saver


class TestAfterGuard:
    def test_clean_input_routes_to_perception(self) -> None:
        state = make_initial_state()
        state["guard_blocked"] = False
        assert after_guard(state) == "perception"

    def test_blocked_input_routes_to_end(self) -> None:
        state = make_initial_state()
        state["guard_blocked"] = True
        assert after_guard(state) == "__end__"

    def test_missing_guard_blocked_defaults_to_perception(self) -> None:
        state = make_initial_state()
        state.pop("guard_blocked", None)  # type: ignore[misc]
        assert after_guard(state) == "perception"


class TestAfterPlanner:
    def test_parallel_enabled_routes_active_frontier_to_parallel(self) -> None:
        state = make_initial_state()
        state["plan"] = [
            PlanStep(id="s1", description="one", status="active"),
            PlanStep(id="s2", description="two", status="active"),
        ]
        with (
            patch("isaac.config.settings.settings.parallel_synthesis_enabled", True),
            patch("isaac.config.settings.settings.parallel_synthesis_min_steps", 2),
        ):
            assert after_planner(state) == "parallel_synthesis"

    def test_parallel_disabled_routes_to_sequential(self) -> None:
        state = make_initial_state()
        state["plan"] = [
            PlanStep(id="s1", description="one", status="active"),
            PlanStep(id="s2", description="two", status="active"),
        ]
        with patch("isaac.config.settings.settings.parallel_synthesis_enabled", False):
            assert after_planner(state) == "synthesis"


class TestAfterReflection:
    def test_success_routes_to_skill_abstraction(self) -> None:
        state = make_initial_state()
        state["skill_candidate"] = SkillCandidate(name="x", code="pass", success_count=1)
        state["iteration"] = 1

        result = after_reflection(state)
        assert result == "skill_abstraction"

    def test_failure_within_retries_routes_to_planner(self) -> None:
        state = make_initial_state()
        state["skill_candidate"] = None
        state["errors"] = [
            ErrorEntry(node="reflection", message="fail", attempt=1),
        ]
        state["iteration"] = 1

        with patch("isaac.config.settings.settings") as cfg:
            cfg.graph.max_retries = 3
            cfg.graph.max_iterations = 10
            result = after_reflection(state)

        assert result == "planner"

    def test_failure_at_max_retries_routes_to_end(self) -> None:
        state = make_initial_state()
        state["skill_candidate"] = None
        state["errors"] = [
            ErrorEntry(node="reflection", message="fail", attempt=i) for i in range(3)
        ]
        state["iteration"] = 3

        with patch("isaac.config.settings.settings") as cfg:
            cfg.graph.max_retries = 3
            cfg.graph.max_iterations = 10
            result = after_reflection(state)

        assert result == "__end__"

    def test_iteration_cap_terminates(self) -> None:
        state = make_initial_state()
        state["skill_candidate"] = SkillCandidate(name="x", code="pass", success_count=1)
        state["iteration"] = 10

        with patch("isaac.config.settings.settings") as cfg:
            cfg.graph.max_retries = 3
            cfg.graph.max_iterations = 10
            result = after_reflection(state)

        assert result == "__end__"


class TestAfterSkillAbstraction:
    def test_pending_steps_routes_to_planner(self) -> None:
        state = make_initial_state()
        state["plan"] = [
            PlanStep(id="s1", description="done", status="done"),
            PlanStep(id="s2", description="pending", status="pending"),
        ]
        state["iteration"] = 1

        with patch("isaac.config.settings.settings") as cfg:
            cfg.graph.max_iterations = 10
            result = after_skill_abstraction(state)

        assert result == "planner"

    def test_all_done_routes_to_end(self) -> None:
        state = make_initial_state()
        state["plan"] = [
            PlanStep(id="s1", description="done", status="done"),
        ]
        state["iteration"] = 1

        with patch("isaac.config.settings.settings") as cfg:
            cfg.graph.max_iterations = 10
            result = after_skill_abstraction(state)

        assert result == "__end__"
