"""User data stays in the configured ISAAC data directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from isaac.config.settings import get_settings
from isaac.interfaces.repl import _make_prompt_session
from isaac.skills.connectors.calendar import CalendarConnector


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(get_settings(), "isaac_home", tmp_path)
    return tmp_path


def test_repl_history(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict[str, Any] = {}
    monkeypatch.setattr("prompt_toolkit.PromptSession", lambda **kwargs: created.update(kwargs))
    _make_prompt_session()
    assert created["history"].filename == str(home / "history.txt")


def test_local_calendar(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CalendarConnector, "_read", lambda self, path: {"path": path})
    assert CalendarConnector().run(action="read") == {"path": home / "calendar.ics"}
