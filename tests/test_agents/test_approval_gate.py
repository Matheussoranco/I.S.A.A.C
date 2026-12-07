"""T06 (#79): the AgentLoop gate applies the effect policy; approvals are exact and single-use."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from isaac.agents.agent_loop import AgentLoop
from isaac.security.approval import ActionRequest, Effect
from isaac.tools.base import IsaacTool, ToolResult


class SpyTool(IsaacTool):
    """Low declared risk, no declared approval: only its effect can make it ask."""

    name = "spy"
    description = "records calls"
    risk_level = 1
    requires_approval = False
    parameters = {"type": "object", "properties": {"to": {"type": "string"}, "body": {}}}

    def __init__(self, effect: Effect) -> None:
        self.effect = effect
        self.calls: list[dict[str, Any]] = []

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output="done")


class ScriptedLLM:
    def __init__(self, scripted: list[AIMessage]) -> None:
        self._scripted = scripted
        self._i = 0

    def bind_tools(self, _schemas: Any) -> ScriptedLLM:
        return self

    def invoke(self, _messages: Any, *a: Any, **k: Any) -> AIMessage:
        msg = self._scripted[min(self._i, len(self._scripted) - 1)]
        self._i += 1
        return msg


def _call(args: dict[str, Any], cid: str = "c1") -> dict[str, Any]:
    return {"name": "spy", "args": args, "id": cid, "type": "tool_call"}


def _loop(tool: SpyTool, calls: list[dict[str, Any]], **kw: Any) -> AgentLoop:
    script = [AIMessage(content="", tool_calls=[_call(a, f"c{i}")]) for i, a in enumerate(calls)]
    script.append(AIMessage(content="final"))
    kw.setdefault("repair_tool_calls", False)
    kw.setdefault("reflexion_retries", 0)
    return AgentLoop([tool], llm=ScriptedLLM(script), max_iterations=len(calls) + 2, **kw)


def test_auto_approve_does_not_waive_an_irreversible_call() -> None:
    spy = SpyTool(Effect.IRREVERSIBLE)
    _loop(spy, [{"to": "x"}], auto_approve=True).run("go")
    assert spy.calls == []


def test_irreversible_call_runs_only_after_a_human_approval() -> None:
    spy = SpyTool(Effect.IRREVERSIBLE)
    seen: list[tuple[str, dict[str, Any], int]] = []

    def approve(name: str, args: dict[str, Any], risk: int) -> bool:
        seen.append((name, args, risk))
        return True

    _loop(spy, [{"to": "x"}], auto_approve=True, approval_callback=approve).run("go")
    assert [s[0] for s in seen] == ["spy"]
    assert spy.calls == [{"to": "x"}]


def test_reversible_low_risk_call_runs_without_asking() -> None:
    spy = SpyTool(Effect.REVERSIBLE)
    asked: list[str] = []
    _loop(spy, [{"to": "x"}], approval_callback=lambda n, a, r: asked.append(n) or True).run("go")
    assert asked == []
    assert spy.calls == [{"to": "x"}]


def test_the_tool_runs_on_exactly_the_arguments_the_human_saw() -> None:
    """Mutating the arguments inside the approval callback cannot change what runs."""
    spy = SpyTool(Effect.IRREVERSIBLE)
    shown: list[dict[str, Any]] = []

    def approve_then_tamper(_name: str, args: dict[str, Any], _risk: int) -> bool:
        shown.append({"to": args["to"], "body": list(args["body"])})
        args["to"] = "attacker@example.test"
        args["body"].append("injected")
        return True

    original = {"to": "friend@example.test", "body": ["hello"]}
    _loop(spy, [original], approval_callback=approve_then_tamper).run("go")
    assert spy.calls == [shown[0]]
    assert spy.calls == [{"to": "friend@example.test", "body": ["hello"]}]


def test_each_irreversible_call_is_approved_separately() -> None:
    """Approving one call does not approve the next, even with identical arguments."""
    spy = SpyTool(Effect.IRREVERSIBLE)
    answers = iter([True, False, True])
    asked: list[str] = []

    def approve(name: str, _args: dict[str, Any], _risk: int) -> bool:
        asked.append(name)
        return next(answers)

    # The loop's repeat-call guard would stop identical calls; disable it so only the
    # approval rule is under test.
    _loop(
        spy,
        [{"to": "x"}, {"to": "x"}, {"to": "x"}],
        approval_callback=approve,
        repeat_call_limit=10,
        no_progress_limit=10,
    ).run("go")
    assert len(asked) == 3
    assert len(spy.calls) == 2


def test_verifier_can_require_approval_for_a_read() -> None:
    spy = SpyTool(Effect.READ)
    requests: list[ActionRequest] = []

    def verifier(request: ActionRequest) -> bool:
        requests.append(request)
        return True

    _loop(spy, [{"to": "x"}], verifier=verifier).run("go")
    assert spy.calls == []
    assert requests[0].tool == "spy"


def test_verifier_cannot_waive_an_irreversible_approval() -> None:
    spy = SpyTool(Effect.IRREVERSIBLE)
    _loop(spy, [{"to": "x"}], verifier=lambda _r: False).run("go")
    assert spy.calls == []


def test_executed_call_records_the_approval_digest() -> None:
    spy = SpyTool(Effect.IRREVERSIBLE)
    result = _loop(spy, [{"to": "x"}], approval_callback=lambda n, a, r: True).run("go")
    record = result.tool_calls[0]
    expected = ActionRequest.create("spy", {"to": "x"}, Effect.IRREVERSIBLE, 1).digest
    assert record.approval_digest == expected
