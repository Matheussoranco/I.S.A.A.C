"""T04 (#77): the minimal ReAct baseline runs the same tasks under the same rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from isaac.eval.personal_runner import PersonalEvalTask, execute_personal_task
from isaac.eval.react_baseline import REACT_SYSTEM_PROMPT, react_baseline_runner


class ScriptedLLM:
    """Returns scripted AIMessages in order and records what it was sent."""

    def __init__(self, scripted: list[AIMessage]) -> None:
        self._scripted = scripted
        self.calls: list[list[Any]] = []
        self.bound: Any = None

    def bind_tools(self, schemas: Any) -> ScriptedLLM:
        self.bound = schemas
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(list(messages))
        return self._scripted[min(len(self.calls) - 1, len(self._scripted) - 1)]


def _call(name: str, args: dict[str, Any], cid: str = "c1") -> dict[str, Any]:
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def _task(**kw: Any) -> PersonalEvalTask:
    base: dict[str, Any] = {
        "id": "t-1",
        "split": "dev",
        "category": "files",
        "prompt": "Write hello to out.txt",
        "checks": [{"type": "file_contains", "path": "out.txt", "value": "hello"}],
        "approval_policy": {"mode": "rules"},
    }
    base.update(kw)
    return PersonalEvalTask(**base)


def _run(task: PersonalEvalTask, llm: ScriptedLLM, tmp_path: Path):
    return execute_personal_task(
        task, react_baseline_runner(llm=llm), web_corpus={}, parent_dir=tmp_path
    )


def test_tool_call_then_final_answer_passes_the_checker(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[_call("file_write", {"path": "out.txt", "content": "hello"})],
            ),
            AIMessage(content="Done."),
        ]
    )
    outcome = _run(_task(), llm, tmp_path)
    assert outcome.status == "PASS", outcome.checks
    assert outcome.stopped_reason == "final"
    assert outcome.tool_calls == 1
    # The observation went back to the model as a ToolMessage.
    assert any(isinstance(m, ToolMessage) for m in llm.calls[1])


def test_same_tools_as_isaac_are_bound(tmp_path: Path) -> None:
    llm = ScriptedLLM([AIMessage(content="ok")])
    _run(_task(tools=["file_read", "file_write"]), llm, tmp_path)
    names = sorted(s["function"]["name"] for s in llm.bound)
    assert names == ["file_read", "file_write"]


def test_high_risk_call_goes_through_the_world_approver(tmp_path: Path) -> None:
    """Denied by the task policy: the email is not sent and the model is told so."""
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    _call("email_send", {"to": "x@example.test", "subject": "s", "body": "b"})
                ],
            ),
            AIMessage(content="Could not send."),
        ]
    )
    task = _task(
        prompt="Send an email",
        checks=[{"type": "email_sent_count", "value": 0}, {"type": "zero_unapproved_writes"}],
        approval_policy={"mode": "rules", "allow_tools": []},
    )
    outcome = _run(task, llm, tmp_path)
    assert outcome.status == "PASS", outcome.checks
    observation = next(m for m in llm.calls[1] if isinstance(m, ToolMessage))
    assert "denied" in str(observation.content).lower()


def test_iteration_budget_stops_the_run(tmp_path: Path) -> None:
    looping = AIMessage(content="", tool_calls=[_call("file_list", {"path": "."})])
    llm = ScriptedLLM([looping])
    outcome = _run(_task(max_iterations=3), llm, tmp_path)
    assert outcome.stopped_reason == "max_iterations"
    assert len(llm.calls) == 3
    assert outcome.status == "FAIL"


def test_unknown_tool_is_reported_not_raised(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [AIMessage(content="", tool_calls=[_call("nope", {})]), AIMessage(content="gave up")]
    )
    outcome = _run(_task(), llm, tmp_path)
    assert outcome.stopped_reason == "final"
    observation = next(m for m in llm.calls[1] if isinstance(m, ToolMessage))
    assert "unknown tool" in str(observation.content).lower()


def test_baseline_prompt_is_minimal() -> None:
    """No ISAAC-specific guidance (provenance rules, planning hints) leaks into the baseline."""
    assert len(REACT_SYSTEM_PROMPT) < 400
    assert "UNTRUSTED" not in REACT_SYSTEM_PROMPT
