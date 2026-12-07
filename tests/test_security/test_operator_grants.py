"""T06 (#79, ADR 0004): an operator token stands in for a human approval only when it is
scoped to the named tool, use-limited and expiring; it is spent only when approval is needed."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from isaac.agents.agent_loop import AgentLoop
from isaac.security.approval import Effect
from isaac.security.capabilities import get_token_store, reset_token_store
from isaac.tools.base import IsaacTool, ToolResult


@pytest.fixture(autouse=True)
def _fresh_token_store():
    """Bind the singleton store to this test's temporary ISAAC home."""
    reset_token_store()
    yield
    reset_token_store()


class Spy(IsaacTool):
    name = "spy"
    description = "records calls"
    risk_level = 1

    def __init__(self, effect: Effect) -> None:
        self.effect = effect
        self.calls: list[dict[str, Any]] = []

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="done")


class ScriptedLLM:
    def __init__(self, n: int) -> None:
        self._msgs = [
            AIMessage(content="", tool_calls=[{"name": "spy", "args": {"i": i}, "id": f"c{i}"}])
            for i in range(n)
        ] + [AIMessage(content="final")]
        self._i = 0

    def bind_tools(self, _schemas: Any) -> ScriptedLLM:
        return self

    def invoke(self, *_a: Any, **_k: Any) -> AIMessage:
        msg = self._msgs[min(self._i, len(self._msgs) - 1)]
        self._i += 1
        return msg


def _run(spy: Spy, n: int = 1) -> None:
    AgentLoop(
        [spy],
        llm=ScriptedLLM(n),
        max_iterations=n + 2,
        repair_tool_calls=False,
        reflexion_retries=0,
    ).run("go")


def test_scoped_single_use_token_authorizes_exactly_one_irreversible_call() -> None:
    get_token_store().issue("spy", action="execute", ttl_hours=1, max_uses=1)
    spy = Spy(Effect.IRREVERSIBLE)
    _run(spy, n=2)
    assert spy.calls == [{"i": 0}]


def test_wildcard_token_does_not_stand_in_for_approval() -> None:
    get_token_store().issue("*", action="*", ttl_hours=1, max_uses=1)
    spy = Spy(Effect.IRREVERSIBLE)
    _run(spy)
    assert spy.calls == []


def test_unlimited_token_does_not_stand_in_for_approval() -> None:
    get_token_store().issue("spy", action="execute", ttl_hours=1, max_uses=0)
    spy = Spy(Effect.IRREVERSIBLE)
    _run(spy)
    assert spy.calls == []


def test_token_is_not_spent_on_a_call_that_needs_no_approval() -> None:
    token = get_token_store().issue("spy", action="execute", ttl_hours=1, max_uses=1)
    spy = Spy(Effect.READ)
    _run(spy)
    assert spy.calls == [{"i": 0}]
    active = {t.token_id for t in get_token_store().list_active()}
    assert token.token_id in active


def test_cli_refuses_wildcard_and_unlimited_tokens() -> None:
    from typer.testing import CliRunner

    from isaac.cli.legacy import app

    runner = CliRunner()
    wildcard = runner.invoke(app, ["tokens", "issue"])
    assert wildcard.exit_code != 0
    ok = runner.invoke(app, ["tokens", "issue", "--tool", "email_send"])
    assert ok.exit_code == 0, ok.output
    [token] = [t for t in get_token_store().list_active() if t.tool_name == "email_send"]
    assert token.max_uses == 1
    assert token.expires_at
