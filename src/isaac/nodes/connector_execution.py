"""ConnectorExecution Node — runs host-side connectors between Planner and Synthesis.

This node executes **only explicit structured connector calls** declared on the
active :class:`~isaac.core.state.PlanStep` (``step.connector_calls``). Free-text
prose in ``step.description`` never triggers connectors or auto-issues tokens.

Every structured call is evaluated through the shared T06 effect-based approval
policy (:func:`isaac.security.approval.decide` / :func:`classify_effect`).
Irreversible or non-read calls require an operator-issued capability token (or
explicit live human approval callback); they are never auto-authorized.
"""

from __future__ import annotations

import logging
from typing import Any

from isaac.core.state import IsaacState, PlanStep
from isaac.security.approval import Effect, decide
from isaac.skills.connectors.registry import _connector_effect
from isaac.tools.base import IsaacTool, ToolResult

logger = logging.getLogger(__name__)

# Connectors that may be classified as read-only when invoked with read actions.
_READ_CAPABLE_CONNECTORS = frozenset(
    {"web_search", "web_fetch", "github", "filesystem", "obsidian", "calendar", "email"}
)


class _ConnectorPolicyAdapter(IsaacTool):
    """Lightweight adapter so connector calls pass through T06 ``decide()``."""

    parameters: dict[str, Any] = {"type": "object", "properties": {}}
    risk_level = 2
    requires_approval = False

    def __init__(self, connector_name: str) -> None:
        self.name = f"connector:{connector_name}"
        self.description = f"Connector {connector_name}"
        self._connector_name = connector_name

    def classify_effect(self, **kwargs: Any) -> Effect:
        if self._connector_name not in _READ_CAPABLE_CONNECTORS:
            return Effect.IRREVERSIBLE
        raw = _connector_effect(self._connector_name, kwargs)
        return Effect.READ if raw == "read" else Effect.IRREVERSIBLE

    def effective_risk_level(self, **kwargs: Any) -> int:
        return 1 if self.classify_effect(**kwargs) is Effect.READ else 4

    def approval_required(self, **kwargs: Any) -> bool:
        return self.classify_effect(**kwargs) is not Effect.READ

    async def execute(self, **kwargs: Any) -> ToolResult:  # pragma: no cover - policy adapter only
        raise NotImplementedError


def _extract_structured_calls(step: PlanStep) -> list[tuple[str, dict[str, Any]]]:
    """Return validated ``(connector_name, kwargs)`` pairs declared on *step*."""
    raw_calls = getattr(step, "connector_calls", None)
    if not isinstance(raw_calls, list):
        return []
    calls: list[tuple[str, dict[str, Any]]] = []
    for entry in raw_calls:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("connector") or "").strip()
        kwargs = entry.get("kwargs")
        if not name:
            continue
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, dict):
            logger.warning("ConnectorExecution: ignoring call for %r with non-dict kwargs.", name)
            continue
        calls.append((name, dict(kwargs)))
    return calls


def connector_execution_node(state: IsaacState) -> dict[str, Any]:
    """LangGraph node: ConnectorExecution."""
    from isaac.skills.connectors.registry import get_available_connectors, run_connector

    plan: list[PlanStep] = state.get("plan", [])
    active = next((s for s in plan if s.status == "active"), None)
    if active is None:
        logger.debug("ConnectorExecution: no active step — skipping.")
        return {}

    available = get_available_connectors()
    if not available:
        logger.debug("ConnectorExecution: no connectors available — skipping.")
        return {}

    structured_calls = _extract_structured_calls(active)
    if not structured_calls:
        logger.debug("ConnectorExecution: no structured connector calls on step '%s'.", active.id)
        return {}

    approval_callback = state.get("ui_approval_callback")
    results: list[dict[str, Any]] = []

    for connector_name, kwargs in structured_calls:
        if connector_name not in available:
            logger.debug(
                "ConnectorExecution: '%s' requested but not available.",
                connector_name,
            )
            continue

        adapter = _ConnectorPolicyAdapter(connector_name)
        decision = decide(adapter, kwargs, max_risk=2, auto_approve=False)
        frozen_kwargs = decision.request.args_copy()

        capability_token = ""
        try:
            from isaac.security.capabilities import get_token_store

            store = get_token_store()
            matching = next(
                (t for t in store.list_active() if t.matches(connector_name, "execute")),
                None,
            )
            if matching is not None:
                capability_token = matching.token_id
            elif not decision.needs_approval and decision.effect is Effect.READ:
                token = store.issue(
                    connector_name,
                    action="execute",
                    ttl_hours=1 / 60,
                    issued_by="connector_execution:policy_read",
                    max_uses=1,
                )
                capability_token = token.token_id
            elif callable(approval_callback) and approval_callback(
                adapter.name, frozen_kwargs, decision.request.risk
            ):
                token = store.issue(
                    connector_name,
                    action="execute",
                    ttl_hours=1 / 60,
                    issued_by="connector_execution:human_approved",
                    max_uses=1,
                )
                capability_token = token.token_id
            else:
                results.append(
                    {
                        "connector": connector_name,
                        "step_id": active.id,
                        "kwargs": frozen_kwargs,
                        "result": {
                            "error": (
                                f"Connector '{connector_name}' ({decision.effect.value}) requires "
                                "an operator-issued capability token or live approval."
                            )
                        },
                    }
                )
                continue
        except Exception as cap_exc:
            logger.error("ConnectorExecution: capability authorization failed: %s", cap_exc)
            results.append(
                {
                    "connector": connector_name,
                    "step_id": active.id,
                    "kwargs": frozen_kwargs,
                    "result": {"error": "Connector authorization failed."},
                }
            )
            continue

        logger.info("ConnectorExecution: invoking '%s' with %s", connector_name, frozen_kwargs)
        result = run_connector(connector_name, capability_token=capability_token, **frozen_kwargs)
        results.append(
            {
                "connector": connector_name,
                "step_id": active.id,
                "kwargs": frozen_kwargs,
                "result": result,
            }
        )

    if results:
        logger.info("ConnectorExecution: %d connector(s) returned results.", len(results))

        world_model = state.get("world_model")
        if world_model is not None:
            for item in results[-5:]:
                world_model.observations.append(
                    f"[UNTRUSTED CONNECTOR {item['connector']}] {str(item['result'])[:1000]}"
                )
            return {"connector_results": results, "world_model": world_model}

    return {"connector_results": results}
