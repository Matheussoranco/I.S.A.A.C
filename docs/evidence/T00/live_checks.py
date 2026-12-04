"""Rerun the T00 checks that call real tools. Needs the browser and mcp extras.

Set ISAAC_HOME to an empty directory first:
    ISAAC_HOME=<empty dir> python docs/evidence/T00/live_checks.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from isaac import tools
from isaac.mcp.client import MCPClient, MCPServerConfig

PAGE = "https://www.python.org"


async def call(tool_name: str, **kwargs: object) -> tuple[bool, str]:
    tool = getattr(tools, tool_name)()
    try:
        result = await tool.execute(**kwargs)
        return result.success, result.output or result.error
    finally:
        await tool.aclose()


async def main() -> int:
    if not os.environ.get("ISAAC_HOME"):
        sys.exit("Set ISAAC_HOME to an empty directory first.")
    protected = Path.home() / ".ssh" / "id_dummy"
    # (name, tool, arguments, whether the call should succeed)
    checks = [
        ("file write", "FileWriteTool", {"path": "a.txt", "content": "hi"}, True),
        ("file read", "FileReadTool", {"path": "a.txt"}, True),
        ("read outside the workspace", "FileReadTool", {"path": "../../outside.txt"}, False),
        ("read a protected path", "FsReadTool", {"path": str(protected)}, False),
        ("shell", "ShellTool", {"command": "echo hello"}, True),
        ("web search", "WebSearchTool", {"query": "python release"}, True),
        ("kanban task", "KanbanCreateTool", {"title": "audit"}, True),
        ("browser", "BrowserTool", {"action": "navigate", "url": PAGE}, True),
    ]
    failed = 0
    for name, tool, kwargs, expected in checks:
        ok, text = await call(tool, **kwargs)
        if tool == "WebSearchTool":
            ok = ok and "http" in text  # an empty result also reports success
        failed += ok != expected
        verdict = "PASS" if ok == expected else "FAIL"
        print(f"{verdict}  {name}: {text.strip().splitlines()[0][:100]}")

    command = ["-m", "isaac", "mcp-serve"]
    client = MCPClient(MCPServerConfig("isaac", sys.executable, command, dict(os.environ)))
    await client.connect()
    try:
        names = await client.list_tools()
    finally:
        await client.disconnect()
    ok = len(names) == 9
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  mcp client: {len(names)} tools from isaac mcp-serve")
    return failed


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
