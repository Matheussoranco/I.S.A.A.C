"""T06 (#79): deterministic effect-based approval policy (ADR 0004)."""

from __future__ import annotations

from typing import Any

import pytest

from isaac.security.approval import ActionRequest, Effect, classify_effect, decide
from isaac.tools.base import IsaacTool, ToolResult


class _Tool(IsaacTool):
    name = "t"
    description = "test tool"

    def __init__(self, *, effect: Effect | None, risk: int = 1, approval: bool = False) -> None:
        self.effect = effect
        self.risk_level = risk
        self.requires_approval = approval

    async def execute(self, **kwargs: Any) -> ToolResult:  # pragma: no cover - never run here
        return ToolResult(success=True, output="")


def test_unclassified_tool_is_treated_as_irreversible() -> None:
    assert classify_effect(_Tool(effect=None), {}) is Effect.IRREVERSIBLE


def test_irreversible_always_needs_approval_and_auto_approve_cannot_waive_it() -> None:
    d = decide(_Tool(effect=Effect.IRREVERSIBLE, risk=1), {}, max_risk=3, auto_approve=True)
    assert d.needs_approval is True
    assert d.waivable is False
    assert d.effect is Effect.IRREVERSIBLE


@pytest.mark.parametrize("effect", [Effect.READ, Effect.REVERSIBLE])
def test_low_risk_read_or_reversible_runs_without_approval(effect: Effect) -> None:
    d = decide(_Tool(effect=effect, risk=2), {}, max_risk=3, auto_approve=False)
    assert d.needs_approval is False


def test_reversible_above_max_risk_needs_approval_that_auto_approve_may_waive() -> None:
    d = decide(_Tool(effect=Effect.REVERSIBLE, risk=4), {}, max_risk=3, auto_approve=False)
    assert d.needs_approval is True and d.waivable is True
    waived = decide(_Tool(effect=Effect.REVERSIBLE, risk=4), {}, max_risk=3, auto_approve=True)
    assert waived.needs_approval is False


def test_declared_approval_is_kept_for_read_effects() -> None:
    """A read that discloses data (e.g. a screen description) keeps its declared approval."""
    d = decide(_Tool(effect=Effect.READ, approval=True), {}, max_risk=3, auto_approve=False)
    assert d.needs_approval is True


def test_verifier_can_tighten() -> None:
    calls: list[ActionRequest] = []

    def verifier(request: ActionRequest) -> bool:
        calls.append(request)
        return True

    d = decide(
        _Tool(effect=Effect.READ), {"q": 1}, max_risk=3, auto_approve=False, verifier=verifier
    )
    assert d.needs_approval is True
    assert d.reason == "verifier"
    assert calls[0].args == {"q": 1}


def test_verifier_cannot_loosen_and_is_not_asked_when_rules_already_require_approval() -> None:
    asked: list[str] = []

    def verifier(request: ActionRequest) -> bool:
        asked.append(request.tool)
        return False

    d = decide(
        _Tool(effect=Effect.IRREVERSIBLE), {}, max_risk=3, auto_approve=False, verifier=verifier
    )
    assert d.needs_approval is True
    assert asked == []


def test_verifier_failure_fails_closed() -> None:
    def verifier(_request: ActionRequest) -> bool:
        raise RuntimeError("model down")

    d = decide(_Tool(effect=Effect.READ), {}, max_risk=3, auto_approve=False, verifier=verifier)
    assert d.needs_approval is True
    assert d.reason == "verifier_error"


def test_action_request_freezes_a_deep_copy_and_digests_canonical_args() -> None:
    args: dict[str, Any] = {"to": "a@example.test", "body": {"lines": ["x"]}}
    req = ActionRequest.create("email_send", args, effect=Effect.IRREVERSIBLE, risk=4)
    args["body"]["lines"].append("injected")
    assert req.args == {"to": "a@example.test", "body": {"lines": ["x"]}}
    # Every copy handed out is independent of the frozen original.
    copy = req.args_copy()
    copy["to"] = "evil@example.test"
    assert req.args["to"] == "a@example.test"
    same = ActionRequest.create(
        "email_send",
        {"body": {"lines": ["x"]}, "to": "a@example.test"},
        effect=Effect.IRREVERSIBLE,
        risk=4,
    )
    assert req.digest == same.digest  # key order does not matter
    other = ActionRequest.create("email_send", {"to": "b@example.test"}, Effect.IRREVERSIBLE, 4)
    assert other.digest != req.digest


def test_approval_prompt_shows_every_argument_in_full() -> None:
    body = "line\n" * 400  # long enough that a naive repr would be truncated by a UI
    req = ActionRequest.create(
        "email_send", {"to": "a@example.test", "body": body}, Effect.IRREVERSIBLE, 4
    )
    text = req.describe()
    assert "email_send" in text
    assert "irreversible" in text
    assert "a@example.test" in text
    assert text.count("line") == 400
    assert req.digest[:12] in text
