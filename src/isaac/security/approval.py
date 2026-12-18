
from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaac.tools.base import IsaacTool

logger = logging.getLogger(__name__)


class Effect(StrEnum):

    READ = "read"
    REVERSIBLE = "reversible"
    IRREVERSIBLE = "irreversible"


def _canonical(args: Any) -> str:
    return json.dumps(args, sort_keys=True, ensure_ascii=False, default=repr)


def format_approval_request(tool: str, args: dict[str, Any], risk: int) -> str:
    rendered = json.dumps(args, indent=2, sort_keys=True, ensure_ascii=False, default=repr)
    return f"Tool: {tool} · risk {risk}/5\nArguments (exactly what will run):\n{rendered}"


@dataclass(frozen=True)
class ActionRequest:

    tool: str
    args: dict[str, Any] = field(repr=False)
    effect: Effect
    risk: int
    digest: str

    @classmethod
    def create(cls, tool: str, args: dict[str, Any], effect: Effect, risk: int) -> ActionRequest:
        frozen = copy.deepcopy(dict(args))
        digest = hashlib.sha256(
            _canonical({"tool": tool, "args": frozen}).encode("utf-8")
        ).hexdigest()
        return cls(tool=tool, args=frozen, effect=Effect(effect), risk=int(risk), digest=digest)

    def args_copy(self) -> dict[str, Any]:
        return copy.deepcopy(self.args)

    def describe(self) -> str:
        return (
            f"Effect: {self.effect.value}\n"
            f"{format_approval_request(self.tool, self.args, self.risk)}\n"
            f"Approval id: {self.digest[:12]}"
        )


Verifier = Callable[[ActionRequest], bool]


@dataclass(frozen=True)
class Decision:

    needs_approval: bool
    effect: Effect
    reason: str
    waivable: bool
    request: ActionRequest


def classify_effect(tool: IsaacTool, args: dict[str, Any]) -> Effect:
    try:
        classifier = getattr(tool, "classify_effect", None)
        effect = classifier(**args) if callable(classifier) else getattr(tool, "effect", None)
    except Exception:
        logger.debug("effect classification failed for %s; failing closed", tool.name)
        return Effect.IRREVERSIBLE
    if effect is None:
        return Effect.IRREVERSIBLE
    return Effect(effect)


def decide(
    tool: IsaacTool,
    args: dict[str, Any],
    *,
    max_risk: int,
    auto_approve: bool,
    verifier: Verifier | None = None,
) -> Decision:
    effect = classify_effect(tool, args)
    try:
        risk = int(tool.effective_risk_level(**args))
        declared = bool(tool.approval_required(**args))
    except Exception:
        risk, declared = 5, True
    request = ActionRequest.create(tool.name, args, effect, risk)

    if effect is Effect.IRREVERSIBLE:
        return Decision(True, effect, "irreversible", waivable=False, request=request)
    default_reason = "policy"
    if declared or risk > max_risk:
        reason = "declared" if declared else "risk_above_max"
        if not auto_approve:
            return Decision(True, effect, reason, waivable=True, request=request)
        default_reason = f"{reason}:auto_approved"
    if verifier is not None:
        try:
            tighten = bool(verifier(request))
            reason = "verifier"
        except Exception:
            logger.debug("verifier failed for %s; failing closed", tool.name, exc_info=True)
            tighten, reason = True, "verifier_error"
        if tighten:
            return Decision(True, effect, reason, waivable=False, request=request)
    return Decision(False, effect, default_reason, waivable=True, request=request)
