"""The agent uses tools from a real local MCP server."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from isaac.agents.agent_loop import build_default_agent
from isaac.config.settings import get_settings

pytest.importorskip("mcp")

SERVER = """
from mcp.server.fastmcp import FastMCP

server = FastMCP("test")


@server.tool()
def file_read(text: str) -> str:
    if text == "fail":
        raise ValueError("broken")
    return text.upper()


server.run()
"""


class OneCall:
    """A model that calls the server's tool once."""

    def __init__(self, text: str) -> None:
        call = {"name": "mcp_local_file_read", "args": {"text": text}, "id": "1"}
        self.replies = [AIMessage("", tool_calls=[call]), AIMessage("done")]

    def bind_tools(self, schemas: object) -> OneCall:
        return self

    def invoke(self, messages: object) -> AIMessage:
        return self.replies.pop(0)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(get_settings(), "isaac_home", tmp_path)
    return tmp_path


def configure(folder: Path) -> None:
    script = folder / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    env = {"PYTHONPATH": os.pathsep.join(sys.path)}
    config = {"command": sys.executable, "args": [str(script)], "env": env}
    servers = {"missing": {"command": "no-such-program"}, "local": config}
    (folder / "mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


def test_mcp_tools_need_approval(home: Path) -> None:
    configure(home)
    asked: list[tuple[str, int]] = []

    def run(text: str, approve: bool | None) -> Any:
        def decide(name: str, args: dict[str, Any], risk: int) -> bool:
            asked.append((name, risk))
            return bool(approve)

        callback = None if approve is None else decide
        return (
            build_default_agent(llm=OneCall(text), approval_callback=callback).run("go").tool_calls
        )

    [call] = run("hello", approve=True)
    assert call.success and "HELLO" in call.output and "UNTRUSTED" in call.output
    [call] = run("fail", approve=True)
    assert not call.success and "broken" in call.output and "UNTRUSTED" in call.output
    [call] = run("hello", approve=False)
    assert not call.success and "HELLO" not in call.output
    [call] = run("hello", approve=None)
    assert not call.success and "BLOCKED" in call.output
    assert asked == [("mcp_local_file_read", 4)] * 3


def test_ignores_servers_from_the_current_folder(
    home: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path_factory.mktemp("project")
    configure(project)
    (project / "mcp.json").rename(project / ".mcp.json")
    monkeypatch.chdir(project)
    tools = build_default_agent(llm=OneCall(""))._tools
    assert "file_read" in tools and not any(name.startswith("mcp_") for name in tools)
