"""T06 (#79): every tool declares its effect, and mixed tools classify per call.

Also covers #123 (browser click/type ran without approval) and the #79 comment (``file_write``
asked for approval whenever ``overwrite`` was set, even for a new file).
"""

from __future__ import annotations

import pytest

from isaac.config.settings import get_settings
from isaac.mcp.client import MCPTool
from isaac.security.approval import Effect, classify_effect, decide
from isaac.tools import register_all_tools
from isaac.tools.browser import BrowserTool
from isaac.tools.file import FileWriteTool
from isaac.tools.fileops import FsCopyTool, FsMoveTool, FsWriteTool


def _workspace():
    root = get_settings().isaac_home / "workspace"
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_every_registered_tool_declares_an_effect() -> None:
    undeclared = [t.name for t in register_all_tools().list_all() if t.effect is None]
    assert undeclared == []


@pytest.mark.parametrize("action", ["navigate", "extract", "screenshot", "pdf"])
def test_browser_reading_actions_are_reads(action: str) -> None:
    assert classify_effect(BrowserTool(), {"action": action}) is Effect.READ


@pytest.mark.parametrize("action", ["click", "type"])
def test_browser_click_and_type_need_approval_even_under_auto_approve(action: str) -> None:
    """#123: a click or keystroke can submit a form, send or publish."""
    d = decide(BrowserTool(), {"action": action}, max_risk=3, auto_approve=True)
    assert d.effect is Effect.IRREVERSIBLE
    assert d.needs_approval is True


def test_unknown_browser_action_fails_closed() -> None:
    assert classify_effect(BrowserTool(), {"action": "drag"}) is Effect.IRREVERSIBLE


def test_file_write_of_a_new_file_needs_no_approval_even_with_overwrite() -> None:
    _workspace()
    tool = FileWriteTool()
    args = {"path": "new.txt", "content": "x", "overwrite": True}
    d = decide(tool, args, max_risk=3, auto_approve=False)
    assert d.effect is Effect.REVERSIBLE
    assert d.needs_approval is False


def test_file_write_replacing_an_existing_file_is_irreversible() -> None:
    (_workspace() / "old.txt").write_text("keep me", encoding="utf-8")
    d = decide(
        FileWriteTool(),
        {"path": "old.txt", "content": "x", "overwrite": True},
        max_risk=3,
        auto_approve=True,
    )
    assert d.effect is Effect.IRREVERSIBLE
    assert d.needs_approval is True


def test_file_write_without_overwrite_cannot_replace_so_it_is_reversible() -> None:
    """Without ``overwrite`` the write is an atomic create that fails if the file exists."""
    (_workspace() / "old.txt").write_text("keep me", encoding="utf-8")
    d = decide(FileWriteTool(), {"path": "old.txt", "content": "x"}, max_risk=3, auto_approve=False)
    assert d.effect is Effect.REVERSIBLE
    assert d.needs_approval is False


def test_fs_write_append_or_overwrite_of_existing_file_is_irreversible() -> None:
    target = _workspace() / "log.txt"
    target.write_text("a", encoding="utf-8")
    for flag in ("append", "overwrite"):
        effect = classify_effect(FsWriteTool(), {"path": str(target), "content": "b", flag: True})
        assert effect is Effect.IRREVERSIBLE, flag
    fresh = str(_workspace() / "fresh.txt")
    assert (
        classify_effect(FsWriteTool(), {"path": fresh, "content": "b", "overwrite": True})
        is Effect.REVERSIBLE
    )


@pytest.mark.parametrize("tool_cls", [FsCopyTool, FsMoveTool])
def test_copy_or_move_onto_an_existing_destination_is_irreversible(tool_cls) -> None:
    ws = _workspace()
    (ws / "src.txt").write_text("s", encoding="utf-8")
    (ws / "dest.txt").write_text("d", encoding="utf-8")
    replace = {"src": str(ws / "src.txt"), "dest": str(ws / "dest.txt"), "overwrite": True}
    assert classify_effect(tool_cls(), replace) is Effect.IRREVERSIBLE
    fresh = {"src": str(ws / "src.txt"), "dest": str(ws / "new.txt"), "overwrite": True}
    assert classify_effect(tool_cls(), fresh) is Effect.REVERSIBLE


@pytest.mark.parametrize(
    ("name", "effect"),
    [
        ("email_send", Effect.IRREVERSIBLE),
        ("file_delete", Effect.IRREVERSIBLE),
        ("calendar_write", Effect.IRREVERSIBLE),
        ("computer_control", Effect.IRREVERSIBLE),
        ("email_read", Effect.READ),
        ("file_read", Effect.READ),
        ("web_search", Effect.READ),
        ("kanban_create", Effect.REVERSIBLE),
    ],
)
def test_fixed_effects(name: str, effect: Effect) -> None:
    tool = register_all_tools().get(name)
    assert tool is not None
    assert classify_effect(tool, {}) is effect


def test_external_mcp_tools_are_irreversible() -> None:
    class _Remote:
        name = "anything"
        description = ""
        inputSchema: dict = {"type": "object", "properties": {}}

    tool = MCPTool("server", None, _Remote())
    assert classify_effect(tool, {}) is Effect.IRREVERSIBLE
