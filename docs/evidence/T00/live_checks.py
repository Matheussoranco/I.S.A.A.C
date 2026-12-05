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
QUERIES = [
    "python release",
    "weather london",
    "langgraph documentation",
    "best vector database",
    "capital of portugal",
]


async def call(tool_name: str, **kwargs: object) -> tuple[bool, str]:
    tool = getattr(tools, tool_name)()
    try:
        result = await tool.execute(**kwargs)
        return result.success, result.output or result.error
    finally:
        await tool.aclose()


async def web_search() -> int:
    """Return how many of ten searches found something. Empty results report success."""
    found = 0
    for query in QUERIES * 2:
        _, text = await call("WebSearchTool", query=query)
        found += "http" in text
        await asyncio.sleep(4)
    return found


async def main() -> int:
    if not os.environ.get("ISAAC_HOME"):
        sys.exit("Set ISAAC_HOME to an empty directory first.")
    home = Path(os.environ["ISAAC_HOME"])
    workspace = home / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    # Real files, so a refusal cannot be confused with a missing file.
    for path in (workspace / "notes.txt", workspace / "server.key", home / "outside.txt"):
        path.write_text("file content", encoding="utf-8")
    # (name, tool, arguments, whether the call should succeed, text the answer must contain)
    checks = [
        ("file write", "FileWriteTool", {"path": "a.txt", "content": "hi"}, True, "Wrote"),
        ("file read", "FileReadTool", {"path": "a.txt"}, True, "hi"),
        (
            "read outside the workspace",
            "FileReadTool",
            {"path": "../outside.txt"},
            False,
            "escapes",
        ),
        (
            "read an allowed file",
            "FsReadTool",
            {"path": f"{workspace / 'notes.txt'}"},
            True,
            "content",
        ),
        (
            "read a key file",
            "FsReadTool",
            {"path": f"{workspace / 'server.key'}"},
            False,
            "protected",
        ),
        (
            "read outside the roots",
            "FsReadTool",
            {"path": f"{home / 'outside.txt'}"},
            False,
            "outside",
        ),
        ("shell", "ShellTool", {"command": "echo hello"}, True, "hello"),
        ("kanban task", "KanbanCreateTool", {"title": "audit"}, True, "Created"),
        ("browser", "BrowserTool", {"action": "navigate", "url": PAGE}, True, "Python.org"),
    ]
    failed = 0
    for name, tool, kwargs, expected, needle in checks:
        ok, text = await call(tool, **kwargs)
        passed = ok == expected and needle in text
        failed += not passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {text.strip().splitlines()[0][:100]}")

    found = await web_search()
    failed += found < 10
    print(f"{'PASS' if found == 10 else 'FAIL'}  web search: results for {found} of 10 queries")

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
