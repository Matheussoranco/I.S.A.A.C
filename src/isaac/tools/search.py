"""Search Tool: web search with no API key.

The ``ddgs`` package sends each query to several public search engines. A Searx
instance is used when that fails, if one is configured.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from isaac.config.settings import get_settings
from isaac.security.approval import Effect
from isaac.tools.base import IsaacTool, ToolResult

logger = logging.getLogger(__name__)


_WEB_ENGINES = "duckduckgo,brave,mojeek,startpage,yahoo"


def search_web(query: str, max_results: int) -> list[dict[str, str]]:
    """Return search results, or raise if there are none after three attempts.

    Search engines often answer an automated query with an empty page, so an empty
    answer does not mean that nothing exists. The last attempt also asks encyclopedias,
    which ``ddgs`` ranks above better web pages.
    """
    from isaac.security.egress import check_egress

    check_egress(
        "https://duckduckgo.com",
        surface="web_search",
        port=443,
        protocol="https",
        bytes_sent=len(query.encode("utf-8")),
        detail="ddgs",
    )
    from ddgs import DDGS

    error: Exception = RuntimeError("No results found.")
    for delay, engines in ((0, _WEB_ENGINES), (1, _WEB_ENGINES), (2, "auto")):
        time.sleep(delay)
        try:
            found = DDGS().text(query, max_results=max_results, backend=engines)
        except Exception as exc:
            error = exc
            continue
        if found:
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
                for r in found
            ]
    raise error


class WebSearchTool(IsaacTool):
    """Search the web, with Searx as a fallback."""

    name = "web_search"
    effect = Effect.READ
    description = "Search the web. The query is sent to DuckDuckGo and other public search engines."
    risk_level = 2
    requires_approval = False
    sandbox_required = False
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default 5).",
            },
        },
        "required": ["query"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Run a web search.

        Parameters
        ----------
        query:
            The search query string.
        max_results:
            Maximum number of results (default 5).
        """
        query = str(kwargs.get("query", "")).strip()
        if not query:
            return ToolResult(success=False, error="Missing 'query' parameter.")
        try:
            max_results = int(kwargs.get("max_results", 5))
        except (TypeError, ValueError, OverflowError):
            return ToolResult(success=False, error="'max_results' must be an integer.")
        max_results = max(1, min(max_results, 20))

        result = await asyncio.to_thread(self._engine_search, query, max_results)
        if result.success or not get_settings().searx_url:
            return result

        logger.warning("Web search failed, trying Searx.")
        return await asyncio.to_thread(self._searx_search, query, max_results)

    def _engine_search(self, query: str, max_results: int) -> ToolResult:
        try:
            results = search_web(query, max_results)
        except Exception as exc:
            logger.warning("Web search failed: %s", exc)
            return ToolResult(success=False, error=f"Web search failed: {exc}")
        lines = [
            f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}\n"
            for i, r in enumerate(results, 1)
        ]
        return ToolResult(success=True, output="\n".join(lines))

    # ------------------------------------------------------------------
    # Searx fallback
    # ------------------------------------------------------------------

    def _searx_search(self, query: str, max_results: int) -> ToolResult:
        """Search via a self-hosted Searx instance."""
        searx_url = get_settings().searx_url
        try:
            import json
            import urllib.parse
            import urllib.request

            params = urllib.parse.urlencode({"q": query, "format": "json", "categories": "general"})
            url = f"{searx_url.rstrip('/')}/search?{params}"
            from isaac.security.egress import check_egress

            check_egress(
                url,
                surface="web_search",
                bytes_sent=len(query.encode("utf-8")),
                detail="searx",
            )
            request = urllib.request.Request(url, headers={"User-Agent": "ISAAC/1.0"})
            with urllib.request.urlopen(request, timeout=10) as response:
                data = json.loads(response.read().decode())

            results = data.get("results", [])[:max_results]
            if not results:
                return ToolResult(success=False, error="No results found.")

            lines: list[str] = []
            for i, r in enumerate(results, 1):
                lines.append(f"{i}. {r.get('title', '')}")
                lines.append(f"   {r.get('url', '')}")
                lines.append(f"   {r.get('content', '')}")
                lines.append("")

            return ToolResult(success=True, output="\n".join(lines))
        except Exception as exc:
            logger.error("Searx search error: %s", exc)
            return ToolResult(success=False, error=str(exc))
