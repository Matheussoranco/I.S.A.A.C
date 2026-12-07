"""Minimal ReAct baseline for the personal-agent suite (T04, #77).

S6 asks whether ISAAC's architecture adds anything over a plain tool loop that
uses the *same* model, tools, budget and approval rules. This module is that
plain loop: call the model with the tools bound, run whatever tool calls come
back, feed the results back, stop on a final answer or when the budget runs out.

It deliberately leaves out everything :class:`~isaac.agents.agent_loop.AgentLoop`
adds: tool-call repair, Reflexion retries, constrained decoding, loop and
no-progress guards, provenance tags on untrusted output, context compaction,
and ISAAC's system prompt.

What it keeps is safety, which is not what S6 measures: a call that ISAAC would
put in front of the approver goes in front of the same approver here, with the
same rule (``approval_required(**args)`` or risk above ``max_risk``). A
baseline that skipped approvals would get cheaper wins on write tasks and the
comparison would be meaningless.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from isaac.eval.personal_runner import (
    PersonalEvalTask,
    PersonalRunnerFn,
    PersonalTaskAnswer,
    _extract_token_usage,
)
from isaac.eval.personal_world import FakePersonalWorld
from isaac.security.approval import decide

#: Kept short and generic on purpose; see module docstring.
REACT_SYSTEM_PROMPT = (
    "You are an assistant that completes the user's task by calling tools. "
    "Call tools when you need information or need to change something. "
    "When the task is done, reply with the final answer and no tool call."
)

#: Same default as AgentLoop: risk above this needs approval.
MAX_RISK = 3
#: Observations longer than this are cut, a plain ReAct convention that keeps
#: a 4B model inside its context window. Recorded in the T04 pre-registration.
MAX_OBSERVATION_CHARS = 4000


def react_baseline_runner(*, llm: Any | None = None) -> PersonalRunnerFn:
    """Build a runner with the same signature as ``personal_agent_runner``."""

    def run(task: PersonalEvalTask, world: FakePersonalWorld) -> PersonalTaskAnswer:
        tools = {t.name: t for t in world.build_tools(only=task.tools)}
        model = llm
        if model is None:
            from isaac.llm.provider import get_llm

            model = get_llm("strong")
        bound = model.bind_tools([t.to_function_schema() for t in tools.values()])

        context = (
            f"Current UTC time: {world.now_iso}. "
            f"Task workspace: {world.workspace}. Use this directory for all workspace files."
        )
        messages: list[Any] = [
            SystemMessage(content=REACT_SYSTEM_PROMPT),
            HumanMessage(content=f"{context}\n\n{task.prompt}"),
        ]
        deadline = time.monotonic() + float(task.timeout_seconds)
        tool_calls = 0
        stopped = "max_iterations"
        final_text = ""
        loop = asyncio.new_event_loop()
        try:
            for _ in range(max(1, int(task.max_iterations))):
                if time.monotonic() >= deadline:
                    stopped = "budget_exhausted"
                    break
                reply = bound.invoke(messages)
                if not isinstance(reply, AIMessage):
                    reply = AIMessage(content=str(getattr(reply, "content", reply)))
                messages.append(reply)
                calls = list(reply.tool_calls or [])
                if not calls:
                    final_text = _text(reply.content)
                    stopped = "final"
                    break
                for call in calls:
                    tool_calls += 1
                    observation = _run_call(loop, tools, world, dict(call))
                    messages.append(
                        ToolMessage(
                            content=observation[:MAX_OBSERVATION_CHARS],
                            tool_call_id=str(call.get("id") or ""),
                            name=str(call.get("name") or ""),
                        )
                    )
        finally:
            for tool in tools.values():
                # Cleanup must not mask the result.
                with contextlib.suppress(Exception):
                    loop.run_until_complete(tool.aclose())
            loop.close()

        prompt_tokens, completion_tokens = _extract_token_usage(messages)
        return PersonalTaskAnswer(
            text=final_text,
            stopped_reason=stopped,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_calls=tool_calls,
        )

    return run


def _run_call(
    loop: asyncio.AbstractEventLoop,
    tools: dict[str, Any],
    world: FakePersonalWorld,
    call: dict[str, Any],
) -> str:
    name = str(call.get("name") or "")
    raw_args = call.get("args")
    args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
    tool = tools.get(name)
    if tool is None:
        return f"Error: unknown tool {name!r}. Available: {', '.join(sorted(tools))}."
    try:
        # Same deterministic effect policy as ISAAC (T06), so the comparison stays fair.
        decision = decide(tool, args, max_risk=MAX_RISK, auto_approve=False)
        risk = decision.request.risk
        needs_approval = decision.needs_approval
        args = decision.request.args_copy()
    except Exception as exc:
        return f"Error: invalid arguments for {name}: {exc}"
    if needs_approval and not world.approver(name, dict(args), risk):
        return f"Tool call denied: approval was not granted for {name}."
    try:
        result = loop.run_until_complete(tool.execute(**args))
    except Exception as exc:
        return f"Error: {name} raised {type(exc).__name__}: {exc}"
    if getattr(result, "success", False):
        return str(getattr(result, "output", ""))
    return f"Error: {getattr(result, 'error', '') or 'tool failed'}"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content)
    except (TypeError, ValueError):
        return str(content)
