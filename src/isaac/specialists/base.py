
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from isaac.agents.agent_loop import ApprovalCallback, StopCallback, _active_boundary

logger = logging.getLogger(__name__)

EventCallback = Callable[[str, dict[str, Any]], None]


@dataclass
class SpecialistResult:

    specialist: str
    task: str
    output: str
    success: bool
    iterations: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stopped_reason: str = "final"
    duration_ms: float = 0.0
    error: str = ""
    verified_success: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "specialist": self.specialist,
            "task": self.task,
            "output": self.output,
            "success": self.success,
            "verified_success": self.verified_success,
            "iterations": self.iterations,
            "tool_calls": self.tool_calls,
            "stopped_reason": self.stopped_reason,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


_OPERATING_RULES = (
    "\n\nOperating rules:\n"
    "1. Break the task into steps and use your tools to gather facts and take "
    "actions — never fabricate something you could verify with a tool.\n"
    "2. After each tool result, decide the next step; if a tool errors, read it "
    "and adapt rather than repeating the same call.\n"
    "3. Stay within your remit and your allowed tools. If the task needs a "
    "capability you lack, say so clearly in your final answer.\n"
    "4. When finished, stop calling tools and reply with a concise, "
    "self-contained final answer describing what you did and the result."
)


class Specialist:

    name: str = "specialist"
    title: str = "Generalist"
    domain: str = "general problem solving"
    description: str = "A general-purpose problem solver."

    tools: list[str] | None = None
    role_prompt: str = ""
    tier: str = "strong"
    default_max_iterations: int = 12
    max_risk: int = 3
    auto_approve: bool = False

    def __init__(
        self,
        *,
        llm: Any | None = None,
        tools: list[str] | None = None,
        tier: str | None = None,
        max_iterations: int | None = None,
        max_risk: int | None = None,
        auto_approve: bool | None = None,
        persona: str | None = None,
        on_event: EventCallback | None = None,
        max_wall_seconds: float = 600.0,
        should_stop: StopCallback | None = None,
        approval_callback: ApprovalCallback | None = None,
    ) -> None:
        self._llm = llm
        self._tools_override = tools
        self._tools_overridden = tools is not None
        self.tier = tier or self.tier
        self.max_iterations = max_iterations or self.default_max_iterations
        self.max_risk = max_risk if max_risk is not None else self.max_risk
        self.auto_approve = auto_approve if auto_approve is not None else self.auto_approve
        self._persona = persona
        self._on_event = on_event
        self.max_wall_seconds = max(0.0, float(max_wall_seconds))
        self._should_stop = should_stop
        self._approval_callback = approval_callback

    @property
    def tool_names(self) -> list[str] | None:
        return self._tools_override if self._tools_overridden else self.tools

    def role_instructions(self) -> str:
        return self.role_prompt or self.description

    def system_prompt(self) -> str:
        preamble = self._persona if self._persona is not None else _soul_preamble()
        identity = (
            f"You are acting as the **{self.title}** on the I.S.A.A.C. team — "
            f"your specialism is {self.domain}."
        )
        return (
            "\n\n".join(part for part in (preamble, identity, self.role_instructions()) if part)
            + _OPERATING_RULES
        )

    def card(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "domain": self.domain,
            "description": self.description,
            "tools": self.tool_names,
            "max_risk": self.max_risk,
        }

    def _resolve_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from isaac.llm.provider import get_llm

        return get_llm(self.tier)  # type: ignore[arg-type]

    def _build_loop(self) -> Any:
        from isaac.agents.agent_loop import build_default_agent

        boundary = _active_boundary.get()
        remaining = boundary.remaining() if boundary is not None else 0.0
        limits = [limit for limit in (remaining, self.max_wall_seconds) if limit > 0]
        return build_default_agent(
            llm=self._resolve_llm(),
            system_prompt=self.system_prompt(),
            max_iterations=self.max_iterations,
            max_risk=self.max_risk,
            auto_approve=self.auto_approve,
            on_event=self._on_event,
            only=self.tool_names,
            max_wall_seconds=min(limits) if limits else 0.0,
            should_stop=self._should_stop,
            approval_callback=self._approval_callback,
        )

    def run(self, task: str, context: str = "") -> SpecialistResult:
        start = time.monotonic()
        try:
            loop = self._build_loop()
            result = loop.run(task, context=context)
            return SpecialistResult(
                specialist=self.name,
                task=task,
                output=result.output,
                success=result.success,
                verified_success=result.verified_success,
                iterations=result.iterations,
                tool_calls=[{"name": c.name, "success": c.success} for c in result.tool_calls],
                stopped_reason=result.stopped_reason,
                duration_ms=round((time.monotonic() - start) * 1000, 1),
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Specialist(%s) failed", self.name)
            return SpecialistResult(
                specialist=self.name,
                task=task,
                output="",
                success=False,
                stopped_reason="error",
                duration_ms=round((time.monotonic() - start) * 1000, 1),
                error=str(exc),
            )

    async def arun(self, task: str, context: str = "") -> SpecialistResult:
        start = time.monotonic()
        try:
            loop = self._build_loop()
            result = await loop.arun(task, context=context)
            return SpecialistResult(
                specialist=self.name,
                task=task,
                output=result.output,
                success=result.success,
                verified_success=result.verified_success,
                iterations=result.iterations,
                tool_calls=[{"name": c.name, "success": c.success} for c in result.tool_calls],
                stopped_reason=result.stopped_reason,
                duration_ms=round((time.monotonic() - start) * 1000, 1),
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Specialist(%s) failed", self.name)
            return SpecialistResult(
                specialist=self.name,
                task=task,
                output="",
                success=False,
                stopped_reason="error",
                duration_ms=round((time.monotonic() - start) * 1000, 1),
                error=str(exc),
            )


def _soul_preamble() -> str:
    try:
        from isaac.identity.soul import soul_system_prompt

        return soul_system_prompt()
    except Exception:  # pragma: no cover - identity layer is optional
        return ""
