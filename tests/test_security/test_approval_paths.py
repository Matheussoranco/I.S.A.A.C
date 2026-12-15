"""T06 (#79) acceptance: a bypass test for every execution path that runs tools.

Each path gets the same spy tool: risk 1, no declared approval, irreversible effect. If any
path ran it without a human approval, the old risk/flag rule (or ``auto_approve``) would have
let it through; the effect policy must stop it everywhere.

Paths that do not dispatch arbitrary tools are pinned by invariants instead (graph connector
node, explorer, MCP server's direct handlers): if someone widens them, these tests fail.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from isaac.security.approval import Effect, classify_effect
from isaac.tools.base import IsaacTool, ToolResult


class Spy(IsaacTool):
    name = "spy"
    description = "sends a message"
    risk_level = 1
    requires_approval = False
    effect = Effect.IRREVERSIBLE
    parameters = {"type": "object", "properties": {"to": {"type": "string"}}}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="sent")


class ScriptedLLM:
    def __init__(self, *_a: Any, **_k: Any) -> None:
        self._i = 0

    def bind_tools(self, *_a: Any, **_k: Any) -> ScriptedLLM:
        return self

    def invoke(self, *_a: Any, **_k: Any) -> AIMessage:
        self._i += 1
        if self._i == 1:
            call = {"name": "spy", "args": {"to": "x@example.test"}, "id": "c1"}
            return AIMessage(content="", tool_calls=[call])
        return AIMessage(content="final answer")

    async def ainvoke(self, *a: Any, **k: Any) -> AIMessage:
        return self.invoke(*a, **k)


@pytest.fixture()
def spy(monkeypatch: pytest.MonkeyPatch) -> Spy:
    tool = Spy()
    registry = SimpleNamespace(list_all=lambda: [tool], get=lambda n: tool if n == "spy" else None)
    monkeypatch.setattr("isaac.tools.register_all_tools", lambda: registry)
    monkeypatch.setattr("isaac.mcp.client.load_mcp_tools", lambda *a, **k: [])
    monkeypatch.setattr("isaac.llm.provider.get_llm", lambda *a, **k: ScriptedLLM())
    return tool


def _specialist(auto_approve: bool) -> Callable[[], Any]:
    def run() -> Any:
        from isaac.specialists.base import Specialist

        return Specialist(tools=["spy"], auto_approve=auto_approve, max_risk=5).run("go")

    return run


def _claude_subagent() -> Any:
    from isaac.agents.claude_subagent import ClaudeSubAgent

    return ClaudeSubAgent(role="coder").run_agentic("go", tools=["spy"])


def _mcp_agent() -> Any:
    from isaac.mcp.tools import _handle_agent

    return _handle_agent({"task": "go", "tools": ["spy"], "max_iterations": 3})


def _mcp_spawn_subagent() -> Any:
    from isaac.agents import claude_subagent
    from isaac.mcp import tools as mcp_tools

    original = claude_subagent.ClaudeSubAgent.run_agentic

    def scoped(self: Any, subtask: str, context: str = "", **kw: Any) -> Any:
        return original(self, subtask, context=context, tools=["spy"])

    claude_subagent.ClaudeSubAgent.run_agentic = scoped  # type: ignore[method-assign]
    try:
        return mcp_tools._handle_spawn_subagent({"subtask": "go", "agentic": True})
    finally:
        claude_subagent.ClaudeSubAgent.run_agentic = original  # type: ignore[method-assign]


def _cron_agent_job() -> Any:
    from isaac.background.cron_engine import run_agent_job

    return run_agent_job("go", timeout_seconds=30)


def _gateway() -> Any:
    from isaac.interfaces.gateway_base import _default_agent_runner

    return _default_agent_runner("go")


def _api_proxy() -> Any:
    from isaac.interfaces import api_proxy

    request = api_proxy.ChatCompletionRequest(
        model="isaac", messages=[{"role": "user", "content": "go"}], stream=False
    )
    return asyncio.run(api_proxy.create_chat_completion(request))


PATHS: dict[str, Callable[[], Any]] = {
    "specialist": _specialist(auto_approve=False),
    "specialist_auto_approve": _specialist(auto_approve=True),
    "claude_subagent_agentic": _claude_subagent,
    "mcp_server_isaac_agent": _mcp_agent,
    "mcp_server_spawn_subagent": _mcp_spawn_subagent,
    "cron_agent_job": _cron_agent_job,
    "gateway_default_runner": _gateway,
    "openai_api_proxy": _api_proxy,
}


@pytest.mark.parametrize("path", sorted(PATHS))
def test_irreversible_call_cannot_run_without_approval(spy: Spy, path: str) -> None:
    PATHS[path]()
    assert spy.calls == [], f"{path} ran an irreversible call without approval"


def test_specialist_approval_sees_exact_args_and_runs_once(spy: Spy) -> None:
    from isaac.specialists.base import Specialist

    seen: list[dict[str, Any]] = []

    def approve(_name: str, args: dict[str, Any], _risk: int) -> bool:
        seen.append(dict(args))
        return True

    Specialist(tools=["spy"], approval_callback=approve).run("go")
    assert seen == [{"to": "x@example.test"}]
    assert spy.calls == seen


def test_external_mcp_tools_need_approval_for_every_call() -> None:
    from isaac.mcp.client import MCPTool
    from isaac.security.approval import decide

    remote = SimpleNamespace(name="post", description="", inputSchema={"type": "object"})
    tool = MCPTool("srv", None, remote)
    decision = decide(tool, {}, max_risk=5, auto_approve=True)
    assert decision.needs_approval and not decision.waivable


def test_computer_agent_without_a_callback_fails_closed() -> None:
    from isaac.agents.computer_agent import ComputerAgentRunner

    runner = ComputerAgentRunner.__new__(ComputerAgentRunner)
    runner._approval_callback = None
    assert runner._approve([{"type": "click", "x": 1, "y": 1}]) is False


@pytest.mark.parametrize("action_type", ["click", "type", "key", "scroll", "drag"])
def test_graph_computer_use_node_without_a_callback_fails_closed(action_type: str) -> None:
    from isaac.core.state import UIAction
    from isaac.nodes.computer_use import _approve_ui_action

    assert _approve_ui_action({}, UIAction(type=action_type)) is False  # type: ignore[arg-type]


def test_graph_computer_use_node_passes_the_whole_action_to_the_human() -> None:
    from isaac.core.state import UIAction
    from isaac.nodes.computer_use import _approve_ui_action

    seen: list[dict[str, Any]] = []
    state = {"ui_approval_callback": lambda n, a, r: seen.append(a) or False}
    action = UIAction(type="type", text="wire 900 to 12345")
    assert _approve_ui_action(state, action) is False  # type: ignore[arg-type]
    assert seen[0]["action"]["text"] == "wire 900 to 12345"


# --- Paths that do not dispatch arbitrary tools: pin them to reads --------------------

_READ_CONNECTOR_ACTIONS = {
    "web_search": None,
    "web_fetch": None,
    "github": "list_repos",
    "filesystem": "list_directory",
    "obsidian": "list",
    "calendar": "read",
    "email": "list",
}


def test_graph_connector_node_auto_authorizes_only_read_actions() -> None:
    from isaac.core.state import PlanStep, make_initial_state
    from isaac.nodes import connector_execution as ce
    from isaac.security.approval import decide

    assert set(ce._READ_CAPABLE_CONNECTORS) == set(_READ_CONNECTOR_ACTIONS)
    # Prose alone never extracts connector calls.
    step = PlanStep(
        id="s1",
        description="write file and send email and add calendar event and create github issue",
        status="active",
    )
    assert ce._extract_structured_calls(step) == []

    # Mutating actions are classified IRREVERSIBLE and non-waivable by T06 decide().
    for name, kwargs in (
        ("shell", {"command": "rm -rf /tmp/x"}),
        ("github", {"action": "create_issue", "title": "x"}),
        ("email", {"action": "send", "to": "x@example.test"}),
        ("filesystem", {"action": "write_file", "path": "a.txt", "content": "hi"}),
    ):
        decision = decide(
            ce._ConnectorPolicyAdapter(name),
            kwargs,
            max_risk=5,
            auto_approve=True,
        )
        assert decision.effect is Effect.IRREVERSIBLE, name
        assert decision.needs_approval and not decision.waivable, name

    # Verify the node executes nothing for prose-only plans.
    state = make_initial_state()
    state["plan"] = [step]
    assert ce.connector_execution_node(state) == {}


def test_explorer_only_calls_a_read_tool() -> None:
    import inspect

    from isaac.nodes import explorer
    from isaac.tools.search import WebSearchTool

    source = inspect.getsource(explorer)
    assert source.count(".execute(") == 3  # the three web_search dispatch branches
    assert 'registry.get("web_search")' in source
    assert classify_effect(WebSearchTool(), {}) is Effect.READ
