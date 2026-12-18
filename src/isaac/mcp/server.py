
from __future__ import annotations

import json
import logging
import sys
from typing import Any

from isaac import __version__
from isaac.mcp.tools import TOOL_SCHEMAS, call_tool

logger = logging.getLogger(__name__)

MCP_VERSION = "2024-11-05"
SERVER_NAME = "I.S.A.A.C."
SERVER_VERSION = __version__


def _ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _send(obj: dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _handle_initialize(req: dict[str, Any]) -> dict[str, Any]:
    return _ok(
        req.get("id"),
        {
            "protocolVersion": MCP_VERSION,
            "capabilities": {
                "tools": {"listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        },
    )


def _handle_tools_list(req: dict[str, Any]) -> dict[str, Any]:
    return _ok(req.get("id"), {"tools": TOOL_SCHEMAS})


def _handle_tools_call(req: dict[str, Any]) -> dict[str, Any]:
    params = req.get("params", {})
    name: str = params.get("name", "")
    arguments: dict[str, Any] = params.get("arguments", {})

    if not name:
        return _err(req.get("id"), -32602, "Missing tool name")

    try:
        result = call_tool(name, arguments)
        content = [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]
        return _ok(req.get("id"), {"content": content, "isError": "error" in result})
    except ValueError as exc:
        return _err(req.get("id"), -32601, str(exc))
    except Exception as exc:
        logger.exception("Tool call failed: %s", exc)
        return _err(req.get("id"), -32603, "Internal error", str(exc))


def _handle_ping(req: dict[str, Any]) -> dict[str, Any]:
    return _ok(req.get("id"), {})


_DISPATCH = {
    "initialize": _handle_initialize,
    "tools/list": _handle_tools_list,
    "tools/call": _handle_tools_call,
    "ping": _handle_ping,
    "notifications/initialized": None,
    "notifications/cancelled": None,
}


def run_server() -> None:
    from isaac.security.egress import activate_runtime_egress_guard

    activate_runtime_egress_guard()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    if sys.platform == "win32":
        import io

        sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )

    logger.info("I.S.A.A.C. MCP server started (protocol %s)", MCP_VERSION)

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            _send(_err(None, -32700, f"Parse error: {exc}"))
            continue

        method: str = req.get("method", "")
        handler = _DISPATCH.get(method)

        if handler is None:
            if method in _DISPATCH:
                continue
            _send(_err(req.get("id"), -32601, f"Method not found: {method!r}"))
            continue

        try:
            response = handler(req)
            _send(response)
        except Exception as exc:
            logger.exception("Handler for %r raised: %s", method, exc)
            _send(_err(req.get("id"), -32603, "Internal error", str(exc)))
