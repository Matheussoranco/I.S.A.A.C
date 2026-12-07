"""Deterministic, effect-based approval policy (T06, #79; ADR 0004).

Every tool call is classified by its **effect** on the world:

- ``read``: observes only;
- ``reversible``: changes something that can be put back (a new file, a board card);
- ``irreversible``: cannot be taken back (a sent message, a deleted or replaced file, a submitted
  web form, a published post, a changed credential).

The rule is fixed and lives here, so every execution path that runs tools applies the same one:

1. An **irreversible** call always needs a human approval. Neither ``auto_approve`` nor the risk
   threshold can waive it; only a live approval or a scoped operator token can.
2. Any call the tool itself marks ``approval_required`` or whose risk is above ``max_risk``
   needs approval; for read and reversible calls ``auto_approve`` may waive that.
3. A **verifier** (for example a model) is consulted only when the rules above did not already
   ask. It may add a requirement, never remove one, and any failure counts as "ask".

An approval is bound to an :class:`ActionRequest`: a frozen deep copy of the exact arguments with
a SHA-256 digest. The human is shown :meth:`ActionRequest.describe` (every argument, in full) and
the tool runs on a fresh copy of the same frozen arguments, so what was approved is what runs.
Tools without a declared effect are treated as irreversible (fail closed).
"""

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
    """What a tool call does to the world."""

    READ = "read"
    REVERSIBLE = "reversible"
    IRREVERSIBLE = "irreversible"


def _canonical(args: Any) -> str:
    return json.dumps(args, sort_keys=True, ensure_ascii=False, default=repr)


def format_approval_request(tool: str, args: dict[str, Any], risk: int) -> str:
    """Text for a human approval prompt: the tool and every argument, in full.

    Every approval channel (CLI, computer-use prompt, web UI) uses this so nothing is
    summarised or truncated between what is shown and what runs.
    """
    rendered = json.dumps(args, indent=2, sort_keys=True, ensure_ascii=False, default=repr)
    return f"Tool: {tool} · risk {risk}/5\nArguments (exactly what will run):\n{rendered}"


@dataclass(frozen=True)
class ActionRequest:
    """One tool call exactly as it will run, frozen so it cannot change after approval."""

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
        """An independent copy; mutating it never changes what runs."""
        return copy.deepcopy(self.args)

    def describe(self) -> str:
        """Human-facing text with every argument in full (no truncation)."""
        return (
            f"Effect: {self.effect.value}\n"
            f"{format_approval_request(self.tool, self.args, self.risk)}\n"
            f"Approval id: {self.digest[:12]}"
        )


#: A verifier returns True to require approval. It can only tighten the decision.
Verifier = Callable[[ActionRequest], bool]


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`decide` for one call."""

    needs_approval: bool
    effect: Effect
    reason: str
    #: False when only a live human approval (or a scoped operator token) may satisfy it.
    waivable: bool
    request: ActionRequest


def classify_effect(tool: IsaacTool, args: dict[str, Any]) -> Effect:
    """The call's effect; undeclared or failing classifications are irreversible."""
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
    """Apply the fixed approval rule (module docstring) to one call."""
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
