"""MCP client: gives the agent the tools of the user's MCP servers.

Servers are listed in ``mcp.json`` in the ISAAC data directory. A ``.mcp.json`` in the
current directory is ignored, because it could start programs from a project the user
only opened.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from concurrent.futures import Future
from typing import Any

from isaac.config.settings import get_settings
from isaac.security.approval import Effect
from isaac.tools.base import IsaacTool, ToolResult

logger = logging.getLogger(__name__)

_CONNECT_SECONDS = 60

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_connected: dict[str, list[IsaacTool]] = {}


class MCPTool(IsaacTool):
    """A tool on an MCP server. Its effects are unknown, so every call needs approval."""

    risk_level = 4
    effect = Effect.IRREVERSIBLE

    def __init__(self, server: str, session: Any, tool: Any) -> None:
        self._session = session
        self._remote_name = tool.name
        # The prefix stops a server from replacing a built-in tool.
        self.name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp_{server}_{tool.name}")[:64]
        self.description = tool.description or ""
        self.parameters = tool.inputSchema

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Call the tool on the event loop that owns the connection."""
        assert _loop is not None
        call = self._session.call_tool(self._remote_name, kwargs)
        result = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(call, _loop))
        text = "\n".join(getattr(item, "text", f"[{item.type}]") for item in result.content)
        if result.isError:
            return ToolResult(success=False, error=text)
        return ToolResult(success=True, output=text)


async def _serve(name: str, config: dict[str, Any], ready: Future[list[IsaacTool]]) -> None:
    """Connect to a server and keep the connection open."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client

        from isaac.security.egress import check_egress, prepare_subprocess_egress

        if "url" in config:
            check_egress(
                str(config["url"]),
                surface="mcp",
                protocol="sse",
                detail=f"mcp:{name}",
            )
            transport = sse_client(config["url"])
        else:
            stdio_cfg = dict(config)
            cmd = [str(stdio_cfg["command"]), *(str(a) for a in stdio_cfg.get("args") or ())]
            runtime_dir = get_settings().isaac_home / "egress_runtime"
            hardened_cmd, hardened_env, _mode = prepare_subprocess_egress(
                cmd,
                stdio_cfg.get("env"),
                surface="mcp",
                sitecustomize_dir=runtime_dir,
            )
            stdio_cfg["command"] = hardened_cmd[0]
            stdio_cfg["args"] = hardened_cmd[1:]
            stdio_cfg["env"] = hardened_env
            transport = stdio_client(StdioServerParameters(**stdio_cfg))
        async with transport as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            ready.set_result([MCPTool(name, session, tool) for tool in listed.tools])
            await asyncio.Event().wait()
    except BaseException as exc:
        if not ready.done():
            ready.set_exception(exc)
        raise


def load_mcp_tools() -> list[IsaacTool]:
    """Return the tools of every configured server, connecting on first use."""
    global _loop
    path = get_settings().isaac_home / "mcp.json"
    if not path.exists():
        return []
    try:
        servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Could not read %s: %r", path, exc)
        return []

    tools: list[IsaacTool] = []
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="isaac-mcp", daemon=True).start()
        for name, config in servers.items():
            key = json.dumps([name, config], sort_keys=True)
            if key not in _connected:
                ready: Future[list[IsaacTool]] = Future()
                task = asyncio.run_coroutine_threadsafe(_serve(name, config, ready), _loop)
                try:
                    _connected[key] = ready.result(_CONNECT_SECONDS)
                except Exception as exc:
                    task.cancel()
                    logger.error("MCP server %r is unavailable until restart: %r", name, exc)
                    _connected[key] = []
            tools += _connected[key]
    return tools
