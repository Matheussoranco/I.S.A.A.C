
from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, Literal

logger = logging.getLogger(__name__)

Role = Literal["researcher", "coder", "analyst", "planner", "critic"]

_ROLE_PROMPTS: dict[str, str] = {
    "researcher": (
        "You are a research specialist. Given a subtask, synthesise precise, "
        "evidence-based information. Prefer concise structured answers with sources where possible."
    ),
    "coder": (
        "You are a senior software engineer. Given a subtask, produce clean, correct, "
        "well-structured Python code. Include a brief explanation of your approach."
    ),
    "analyst": (
        "You are a data and logic analyst. Given a subtask, apply rigorous reasoning, "
        "identify patterns, and produce structured analysis with clear conclusions."
    ),
    "planner": (
        "You are a task decomposition expert. Given a complex goal, break it into "
        "discrete, ordered steps with explicit dependencies. Output as a structured plan."
    ),
    "critic": (
        "You are a code reviewer and error analyst. Given code or a result, identify "
        "bugs, edge cases, security issues, and improvements. Be specific and actionable."
    ),
}

_ROLE_TOOLS: dict[str, list[str]] = {
    "researcher": ["web_search", "browser", "file_write"],
    "coder": ["code", "file_read", "file_write", "file_list"],
    "analyst": ["code", "web_search", "file_read"],
    "planner": [],
    "critic": ["file_read", "code"],
}


class ClaudeSubAgent:

    def __init__(
        self, role: Role = "coder", model: str | None = None, tier: str = "strong"
    ) -> None:
        self.role = role
        self._model = model
        self.tier = tier

    def run(self, subtask: str, context: str = "", max_tokens: int = 2048) -> dict[str, Any]:
        start = time.monotonic()
        system_prompt = _ROLE_PROMPTS.get(self.role, _ROLE_PROMPTS["coder"])

        user_message = subtask
        if context:
            user_message = f"{subtask}\n\n<context>\n{context}\n</context>"

        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            from isaac.agents.agent_loop import _content_text

            llm = self._resolve_chat_model()
            with contextlib.suppress(Exception):  # pragma: no cover
                llm = llm.bind(max_tokens=max_tokens)

            response = llm.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
            )
            content = _content_text(response)
            usage = getattr(response, "usage_metadata", None) or {}
            duration_ms = (time.monotonic() - start) * 1000

            return {
                "role": self.role,
                "subtask": subtask,
                "result": content,
                "model": (
                    getattr(llm, "model", None)
                    or getattr(llm, "model_name", None)
                    or self._model
                    or "local"
                ),
                "input_tokens": int(usage.get("input_tokens", 0)) if isinstance(usage, dict) else 0,
                "output_tokens": (
                    int(usage.get("output_tokens", 0)) if isinstance(usage, dict) else 0
                ),
                "duration_ms": round(duration_ms, 1),
                "success": True,
            }
        except Exception as exc:
            logger.exception("ClaudeSubAgent(%s) failed: %s", self.role, exc)
            return {
                "role": self.role,
                "subtask": subtask,
                "result": "",
                "error": str(exc),
                "duration_ms": round((time.monotonic() - start) * 1000, 1),
                "success": False,
            }

    def run_agentic(
        self,
        subtask: str,
        context: str = "",
        max_iterations: int = 8,
        tools: list[str] | None = None,
    ) -> dict[str, Any]:
        start = time.monotonic()
        from isaac.agents.agent_loop import build_default_agent

        role_tools = tools if tools is not None else _ROLE_TOOLS.get(self.role, [])
        base_prompt = _ROLE_PROMPTS.get(self.role, _ROLE_PROMPTS["coder"])
        system_prompt = (
            f"{base_prompt}\n\nYou have real tools available; use them to gather "
            "evidence and take actions instead of guessing. When finished, reply "
            "with a clear, self-contained final answer."
        )
        try:
            llm = self._resolve_chat_model()
            agent = build_default_agent(
                llm=llm,
                system_prompt=system_prompt,
                max_iterations=max_iterations,
                only=role_tools or [],
            )
            result = agent.run(subtask, context=context)
            return {
                "role": self.role,
                "subtask": subtask,
                "result": result.output,
                "iterations": result.iterations,
                "tool_calls": [{"name": c.name, "success": c.success} for c in result.tool_calls],
                "stopped_reason": result.stopped_reason,
                "duration_ms": round((time.monotonic() - start) * 1000, 1),
                "success": result.success,
            }
        except Exception as exc:
            logger.exception("ClaudeSubAgent(%s) agentic run failed: %s", self.role, exc)
            return {
                "role": self.role,
                "subtask": subtask,
                "result": "",
                "error": str(exc),
                "duration_ms": round((time.monotonic() - start) * 1000, 1),
                "success": False,
            }

    def _resolve_chat_model(self) -> Any:
        from isaac.llm.provider import get_llm

        return get_llm(self.tier)  # type: ignore[arg-type]


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


class ParallelSubAgentPool:

    def __init__(self, max_workers: int = 4) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.max_workers = max_workers

    @staticmethod
    def _error(task: Any, message: str) -> dict[str, Any]:
        subtask = task.get("subtask", "") if isinstance(task, dict) else ""
        role = task.get("role", "coder") if isinstance(task, dict) else "coder"
        return {
            "role": role,
            "subtask": subtask,
            "result": "",
            "error": message,
            "duration_ms": 0.0,
            "success": False,
        }

    def run_all(self, tasks: list[dict[str, Any]], agentic: bool = False) -> list[dict[str, Any]]:
        import concurrent.futures

        def _run_one(task: Any) -> dict[str, Any]:
            if not isinstance(task, dict):
                return self._error(task, "task must be an object")
            subtask = task.get("subtask")
            if not isinstance(subtask, str) or not subtask.strip():
                return self._error(task, "task is missing a non-empty 'subtask'")
            role = task.get("role", "coder")
            if role not in _ROLE_PROMPTS:
                return self._error(task, f"unknown sub-agent role: {role!r}")
            context = task.get("context", "")
            if not isinstance(context, str):
                return self._error(task, "'context' must be a string")
            agent = ClaudeSubAgent(role=role)
            try:
                if agentic:
                    return agent.run_agentic(subtask, context=context)
                return agent.run(subtask, context=context)
            except Exception as exc:
                return self._error(task, str(exc))

        if not tasks:
            return []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(_run_one, t) for t in tasks]
            return [f.result() for f in futures]
