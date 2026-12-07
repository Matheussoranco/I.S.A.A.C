from __future__ import annotations

import asyncio
import ipaddress
import logging
import shutil
import socket
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from isaac.security.approval import Effect
from isaac.tools.base import IsaacTool, ToolResult

logger = logging.getLogger(__name__)


class BrowserTool(IsaacTool):
    name = "browser"
    effect = Effect.IRREVERSIBLE
    description = (
        "Real-time web browser automation. Use these tools to navigate URLs, "
        "click elements, type text, extract content, and capture screenshots."
    )
    risk_level = 3
    requires_approval = False
    sandbox_required = False

    #: Actions that only observe the page. Anything else (``click``, ``type`` and any action
    #: added later) can submit a form, send, publish or delete, so it is irreversible (#123).
    _READ_ACTIONS = frozenset({"navigate", "extract", "screenshot", "pdf"})

    def classify_effect(self, **kwargs: Any) -> Effect:
        action = str(kwargs.get("action", "")).strip().lower()
        return Effect.READ if action in self._READ_ACTIONS else Effect.IRREVERSIBLE

    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "navigate",
                    "click",
                    "type",
                    "extract",
                    "screenshot",
                    "pdf",
                ],
                "description": "The browser action to perform.",
            },
            "url": {"type": "string", "description": "URL for 'navigate'."},
            "selector": {
                "type": "string",
                "description": "CSS selector for 'click', 'type', or 'extract'.",
            },
            "text": {"type": "string", "description": "Text to type for 'type'."},
            "regex": {
                "type": "string",
                "description": "Regex for 'extract' to filter text content.",
            },
        },
        "required": ["action"],
    }

    def __init__(self, engine: str | None = None, channel: str | None = None) -> None:
        aliases = {"chrome": ("chromium", "chrome"), "edge": ("chromium", "msedge")}
        requested = (engine or "chromium").lower()
        if requested in aliases:
            selected, alias_channel = aliases[requested]
            if channel is not None:
                raise ValueError(f"Browser {requested!r} does not accept a channel override.")
            channel = alias_channel
        elif requested in {"chromium", "firefox", "webkit"}:
            selected = requested
        else:
            raise ValueError(f"Unsupported browser engine: {requested}")
        if requested == "chromium" and channel == "edge":
            channel = "msedge"
        if channel not in {None, "chrome", "msedge", "chromium"}:
            raise ValueError(f"Unsupported browser channel: {channel}")
        if selected != "chromium" and channel is not None:
            raise ValueError("Browser channels are only supported by Chromium.")
        self.engine = selected
        self.channel = channel
        self._pw: Any = None
        self._context: Any = None
        self._page: Any = None
        self._profile: Any = None

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        from playwright.async_api import async_playwright

        self._profile = __import__("pathlib").Path(tempfile.mkdtemp(prefix="isaac-browser-"))
        try:
            self._pw = await async_playwright().start()
            options: dict[str, Any] = {
                "service_workers": "block",
                "accept_downloads": False,
            }
            if self.channel is not None:
                options["channel"] = self.channel
            if self.engine == "chromium":
                options["chromium_sandbox"] = True
            browser = getattr(self._pw, self.engine)
            self._context = await browser.launch_persistent_context(str(self._profile), **options)
            await self._context.route("**/*", self._route_request)
            await self._context.route_web_socket("**/*", self._block_websocket)
            pages = self._context.pages
            self._page = pages[0] if pages else await self._context.new_page()
            return self._page
        except Exception:
            await self.aclose()
            raise

    async def _navigation_url(self, url: str) -> str:
        value = url.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("Invalid URL")
        if "://" not in value:
            value = f"https://{value}"
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Only public HTTP and HTTPS URLs are allowed")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URLs containing credentials are not allowed")
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            loop = asyncio.get_running_loop()
            addresses = await loop.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not resolve URL host: {parsed.hostname}") from exc
        for address in addresses:
            ip = ipaddress.ip_address(str(address[4][0]).split("%", 1)[0])
            if not ip.is_global:
                raise ValueError(f"private or local address is blocked: {ip}")
        normalized = urlunsplit(
            (
                parsed.scheme.lower(),
                parsed.netloc,
                parsed.path or "/",
                parsed.query,
                parsed.fragment,
            )
        )
        from isaac.security.egress import check_egress

        check_egress(
            normalized,
            surface="browser",
            port=port,
            protocol=parsed.scheme.lower(),
            detail="navigate",
        )
        return normalized

    async def _route_request(self, route: Any) -> None:
        try:
            await self._navigation_url(route.request.url)
            response = await route.fetch(max_redirects=0)
            await route.fulfill(response=response)
            await response.dispose()
        except (ValueError, PermissionError):
            await route.abort("blockedbyclient")
        except Exception:
            await route.abort("failed")

    async def _block_websocket(self, route: Any) -> None:
        from isaac.security.egress import get_network_ledger, parse_host_port

        ws_url = str(getattr(route, "url", "") or "")
        host, port, _proto = parse_host_port(ws_url) if ws_url else ("unknown", None, "ws")
        get_network_ledger().record(
            surface="browser",
            host=host or "unknown",
            port=port,
            protocol="ws",
            decision="block",
            bytes_sent=0,
            reason="websocket_blocked",
            detail=ws_url,
        )
        await route.close()

    async def aclose(self) -> None:
        context, playwright, profile = self._context, self._pw, self._profile
        self._context = self._pw = self._page = self._profile = None
        if context is not None:
            try:
                await context.close()
            except Exception:
                logger.debug("Browser context close failed", exc_info=True)
        if playwright is not None:
            try:
                await playwright.stop()
            except Exception:
                logger.debug("Playwright stop failed", exc_info=True)
        if profile is not None:
            await asyncio.to_thread(shutil.rmtree, profile, True)

    async def execute(self, **kwargs: Any) -> ToolResult:
        action = (kwargs.get("action") or "").strip()
        if not action:
            return ToolResult(success=False, error="Missing 'action' parameter.")

        try:
            if action == "navigate":
                kwargs["url"] = await self._navigation_url(kwargs.get("url", ""))
            page = await self._ensure_page()

            return await self._dispatch(page, action, kwargs)
        except Exception as exc:
            logger.error("BrowserTool action '%s' failed: %s", action, exc)
            if "executable" in str(exc).lower() or "browser" in str(exc).lower():
                return ToolResult(
                    success=False,
                    error=(
                        f"{action} failed: {exc}. Install the selected browser with "
                        f"playwright install {self.engine}."
                    ),
                )
            return ToolResult(success=False, error=f"{action} failed: {exc}")

    async def _dispatch(self, page: Any, action: str, kwargs: dict[str, Any]) -> ToolResult:
        if action == "navigate":
            url = kwargs.get("url")
            if not url:
                return ToolResult(success=False, error="URL is required for navigate.")
            await page.goto(url, wait_until="domcontentloaded")
            return ToolResult(
                success=True, output=f"Navigated to {page.url}. Title: {await page.title()}"
            )

        if action == "click":
            selector = kwargs.get("selector")
            if not selector:
                return ToolResult(success=False, error="Selector is required for click.")
            await page.click(selector)
            return ToolResult(success=True, output=f"Clicked element {selector}.")

        if action == "type":
            selector = kwargs.get("selector")
            text = kwargs.get("text", "")
            if not selector:
                return ToolResult(success=False, error="Selector is required for type.")
            await page.fill(selector, text)
            return ToolResult(success=True, output=f"Typed '{text}' into {selector}.")

        if action == "extract":
            selector = kwargs.get("selector")
            if not selector:
                return ToolResult(success=False, error="Selector is required for extract.")
            content = await page.inner_text(selector)

            regex = kwargs.get("regex")
            if regex:
                import re

                match = re.search(regex, content)
                content = match.group(0) if match else "No regex match found."

            return ToolResult(success=True, output=content)

        if action == "screenshot":
            path = self._artifact_path(".png")
            await page.screenshot(path=str(path))
            return ToolResult(
                success=True, output=f"Screenshot saved to {path}", metadata={"path": str(path)}
            )

        if action == "pdf":
            if self.engine != "chromium":
                return ToolResult(
                    success=False, error="PDF capture requires the chromium browser engine."
                )
            path = self._artifact_path(".pdf")
            await page.pdf(path=str(path))
            return ToolResult(
                success=True, output=f"PDF saved to {path}", metadata={"path": str(path)}
            )

        return ToolResult(success=False, error=f"Unknown action: {action}")

    @staticmethod
    def _artifact_path(suffix: str) -> Path:
        from isaac.config.settings import get_settings

        root = get_settings().isaac_home / "browser" / "artifacts"
        root.mkdir(parents=True, exist_ok=True)
        return root / f"{uuid.uuid4().hex}{suffix}"
