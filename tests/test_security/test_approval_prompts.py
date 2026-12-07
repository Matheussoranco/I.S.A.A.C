"""T06 (#79): human approval prompts show the exact, complete arguments."""

from __future__ import annotations

from typing import Any

import pytest

from isaac.security.approval import format_approval_request

_ACTION = {
    "action": {"type": "type_text", "text": "transfer 900 to account 12345", "target": "#amount"}
}


def test_formatter_renders_every_argument_in_full() -> None:
    long_body = "word " * 2000
    text = format_approval_request("email_send", {"to": "a@example.test", "body": long_body}, 4)
    assert "email_send" in text
    assert "risk 4" in text
    assert text.count("word") == 2000
    assert "a@example.test" in text


def test_graph_ui_prompt_shows_the_whole_action(monkeypatch, capsys) -> None:
    from isaac.core import graph

    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert graph._approve_ui_action("computer_control", _ACTION, 4) is True
    out = capsys.readouterr().out
    assert "transfer 900 to account 12345" in out
    assert "#amount" in out


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe"])
def test_graph_ui_prompt_defaults_to_deny(monkeypatch, answer: str) -> None:
    from isaac.core import graph

    monkeypatch.setattr("builtins.input", lambda _prompt="": answer)
    assert graph._approve_ui_action("computer_control", _ACTION, 4) is False


def test_graph_ui_prompt_denies_on_eof(monkeypatch) -> None:
    from isaac.core import graph

    def _eof(_prompt: str = "") -> Any:
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)
    assert graph._approve_ui_action("computer_control", _ACTION, 4) is False
