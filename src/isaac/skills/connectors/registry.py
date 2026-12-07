"""Connector Registry — auto-discover, manage, and audit connectors.

Provides :func:`get_registry` which lazily imports every
:class:`~isaac.skills.connectors.base.BaseConnector` subclass from the
``isaac.skills.connectors`` package, checks availability, and exposes
them as a dict keyed by connector name.

Audit logging goes to ``~/.isaac/connector_audit.log``.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from isaac.security.secret_broker import scrub, scrub_obj
from isaac.skills.connectors.base import BaseConnector

logger = logging.getLogger(__name__)

_AUDIT_LOG: Path | None = None
_registry: dict[str, BaseConnector] | None = None


def _audit_path() -> Path:
    from isaac.config.settings import get_settings

    path = get_settings().isaac_home / "connector_audit.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def audit_connector(connector_name: str, action: str, detail: str = "") -> None:
    """Append a timestamped entry to the connector audit log."""
    try:
        path = _audit_path()
        ts = datetime.now(UTC).isoformat()
        line = f"{ts}  connector={connector_name}  action={action}"
        if detail:
            line += f"  detail={detail}"
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as exc:
        logger.debug("Audit write failed: %s", exc)


def _discover_connectors() -> dict[str, BaseConnector]:
    """Import all modules in ``isaac.skills.connectors`` and collect subclasses."""
    import isaac.skills.connectors as pkg

    registry: dict[str, BaseConnector] = {}

    for _finder, mod_name, _is_pkg in pkgutil.iter_modules(pkg.__path__):
        if mod_name in ("base", "registry", "__init__"):
            continue
        try:
            module = importlib.import_module(f"isaac.skills.connectors.{mod_name}")
        except Exception as exc:
            logger.warning("Could not import connector module %s: %s", mod_name, exc)
            continue

        for _attr_name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseConnector) and obj is not BaseConnector:
                instance = obj()
                registry[instance.name] = instance

    return registry


def get_registry() -> dict[str, BaseConnector]:
    """Return the connector registry (lazily discovered)."""
    global _registry
    if _registry is None:
        _registry = _discover_connectors()
    return _registry


def reset_registry() -> None:
    """Force re-discovery on next :func:`get_registry` call."""
    global _registry
    _registry = None


def get_available_connectors() -> dict[str, BaseConnector]:
    """Return only connectors whose env requirements are satisfied."""
    return {k: v for k, v in get_registry().items() if v.is_available()}


def list_connector_schemas() -> list[dict[str, Any]]:
    """Return JSON-serialisable schemas for all registered connectors."""
    return [c.to_schema() for c in get_registry().values()]


_CONNECTOR_READ_ACTIONS = frozenset(
    {"list", "list_repos", "list_directory", "read", "search", "get", "status", "info"}
)


def _connector_effect(name: str, kwargs: dict[str, Any]) -> str:
    if name in {"web_search", "web_fetch"}:
        return "read"
    action = str(kwargs.get("action", "")).strip().lower()
    if action in _CONNECTOR_READ_ACTIONS:
        return "read"
    return "irreversible"


def run_connector(
    name: str,
    *,
    capability_token: str = "",
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a connector by name with structured, reconstructible audit logging.

    Returns the connector result dict, or an error dict if the connector
    is not found / not available.
    """
    import json
    import time

    from isaac.security.audit import record_action

    reg = get_registry()
    connector = reg.get(name)
    if connector is None:
        return {"error": f"Unknown connector: {name}. Available: {sorted(reg)}"}
    if not connector.is_available():
        try:
            from isaac.config.settings import env_is_set

            missing = [e for e in connector.requires_env if not env_is_set(e)]
        except Exception:
            import os as _os

            missing = [e for e in connector.requires_env if not _os.environ.get(e)]
        return {"error": f"Connector '{name}' unavailable — missing env: {missing}"}

    effect = _connector_effect(name, kwargs)
    tool_label = f"connector:{name}"
    started = time.monotonic()
    token_actor = "capability_token"

    # Connector calls reach the host outside AgentLoop, so authorization is
    # consumed here rather than trusting every caller to remember a policy
    # check.  Unknown/unavailable connectors return their clearer errors first.
    try:
        from isaac.security.capabilities import get_token_store

        store = get_token_store()
        if capability_token:
            tok = store._tokens.get(capability_token)
            if tok is not None and tok.issued_by:
                token_actor = f"capability_token:{tok.issued_by}"
        if not capability_token or not store.check(capability_token, name, "execute"):
            audit_connector(name, "denied", "missing or invalid capability token")
            record_action(
                tool=tool_label,
                effect=effect,
                arguments=kwargs,
                outcome="denied",
                path="connector",
                approval_required=True,
                approval_granted=False,
                approval_actor="denied:missing_or_invalid_token",
                approval_reason="capability_token",
                risk=4 if effect == "irreversible" else 2,
                result_summary=f"Connector '{name}' requires a valid capability token.",
                duration_ms=(time.monotonic() - started) * 1000,
            )
            return {"error": f"Connector '{name}' requires a valid capability token."}
    except Exception as exc:
        logger.error("Capability validation failed for connector %s: %s", name, exc)
        return {"error": f"Connector '{name}' authorization failed."}

    from isaac.security.audit import record_action_intent

    if effect != "read":
        try:
            record_action_intent(
                tool=tool_label,
                effect=effect,
                arguments=kwargs,
                path="connector",
                approval_required=True,
                approval_granted=True,
                approval_actor=token_actor,
                approval_reason="capability_token",
                risk=4 if effect == "irreversible" else 2,
            )
        except Exception as exc:
            return {"error": f"BLOCKED: audit log unavailable for connector '{name}' ({exc})."}

    audit_connector(name, "invoke", str(kwargs)[:200])
    try:
        # T09: connector output reaches the model and memory; scrub credentials first.
        result = scrub_obj(connector.run(**kwargs))
        audit_connector(name, "success", str(result)[:200])
        is_error = isinstance(result, dict) and bool(result.get("error"))
        record_action(
            tool=tool_label,
            effect=effect,
            arguments=kwargs,
            outcome="error" if is_error else "success",
            path="connector",
            approval_required=True,
            approval_granted=True,
            approval_actor=token_actor,
            approval_reason="capability_token",
            risk=4 if effect == "irreversible" else 2,
            result_summary=json.dumps(result, ensure_ascii=False, default=repr),
            duration_ms=(time.monotonic() - started) * 1000,
        )
        return result
    except Exception as exc:
        message = scrub(str(exc))
        audit_connector(name, "error", message[:200])
        record_action(
            tool=tool_label,
            effect=effect,
            arguments=kwargs,
            outcome="error",
            path="connector",
            approval_required=True,
            approval_granted=True,
            approval_actor=token_actor,
            approval_reason="capability_token",
            risk=4 if effect == "irreversible" else 2,
            result_summary=message,
            duration_ms=(time.monotonic() - started) * 1000,
        )
        return {"error": message}
