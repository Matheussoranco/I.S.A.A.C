"""WebSearchConnector: web search with no API key."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from isaac.skills.connectors.base import BaseConnector
from isaac.tools.search import search_web

logger = logging.getLogger(__name__)


class WebSearchConnector(BaseConnector):
    """Search the web with public search engines."""

    name = "web_search"
    description = "Search the web and return titles, URLs, and snippets."
    requires_env: ClassVar[list[str]] = []

    def run(self, **kwargs: Any) -> dict[str, Any]:
        """Execute a web search.

        Parameters
        ----------
        query : str
            The search query.
        max_results : int
            Maximum number of results to return (default 5).
        """
        query: str = kwargs.get("query", "")
        max_results: int = int(kwargs.get("max_results", 5))

        if not query:
            return {"error": "No query provided.", "results": []}

        try:
            return {"query": query, "results": search_web(query, max_results)}
        except Exception as exc:
            logger.warning("Web search failed: %s", exc)
            return {"error": str(exc), "results": []}
