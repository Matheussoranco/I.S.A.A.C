"""Web search retries empty answers and does not report them as results."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from isaac.config.settings import get_settings
from isaac.skills.connectors.web_search import WebSearchConnector
from isaac.tools.search import WebSearchTool

RESULT = {"title": "Example", "href": "https://example.com", "body": "Text"}


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Answers the search engines give, in order."""
    queue: list[Any] = []

    class FakeDDGS:
        def text(self, query: str, **kwargs: object) -> list[dict[str, str]]:
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr("ddgs.DDGS", FakeDDGS)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr(get_settings(), "searx_url", "")
    return queue


def test_retries_until_there_are_results(answers: list[Any]) -> None:
    answers += [[], RuntimeError("blocked"), [RESULT]]
    result = asyncio.run(WebSearchTool().execute(query="x"))
    assert result.success and "https://example.com" in result.output

    answers += [[], [RESULT]]
    assert WebSearchConnector().run(query="x")["results"][0]["url"] == "https://example.com"


def test_no_results_is_not_a_success(answers: list[Any]) -> None:
    answers += [[], [], []]
    result = asyncio.run(WebSearchTool().execute(query="x"))
    assert not result.success and "No results found" in result.error

    answers += [[], [], []]
    assert "No results found" in WebSearchConnector().run(query="x")["error"]
