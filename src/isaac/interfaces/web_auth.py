"""Per-instance session token authentication for the local web/desktop UI."""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, WebSocket, status
from starlette.requests import HTTPConnection

SESSION_TOKEN_HEADER = "X-Isaac-Token"
SESSION_COOKIE_NAME = "isaac_session"


def generate_session_token() -> str:
    """Return a high-entropy random token for one UI server instance."""
    return secrets.token_urlsafe(32)


def expected_session_token(connection: HTTPConnection) -> str:
    """Read the active session token bound to the FastAPI application."""
    raw = getattr(connection.app.state, "session_token", "")
    return raw.strip() if isinstance(raw, str) else ""


def token_matches(provided: str, expected: str) -> bool:
    """Constant-time comparison that fails closed on empty tokens."""
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _bearer_token(connection: HTTPConnection) -> str:
    auth = connection.headers.get("authorization", "").strip()
    if len(auth) > 7 and auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return ""


def extract_http_token(request: Request) -> str:
    """Extract a session token from ``X-Isaac-Token`` or ``Authorization: Bearer``."""
    header = request.headers.get(SESSION_TOKEN_HEADER, "").strip()
    if header:
        return header
    return _bearer_token(request)


def extract_ws_token(websocket: WebSocket) -> str:
    """Extract a WebSocket session token from headers or the ``token`` query param."""
    header = websocket.headers.get(SESSION_TOKEN_HEADER, "").strip()
    if header:
        return header
    bearer = _bearer_token(websocket)
    if bearer:
        return bearer
    return websocket.query_params.get("token", "").strip()


def has_valid_http_token(request: Request) -> bool:
    """Return True when the HTTP request presents the active session token."""
    return token_matches(extract_http_token(request), expected_session_token(request))


def has_valid_ws_token(websocket: WebSocket) -> bool:
    """Return True when the WebSocket handshake presents the active session token."""
    return token_matches(extract_ws_token(websocket), expected_session_token(websocket))


def has_valid_session_cookie(request: Request) -> bool:
    """Return True when the browser holds the HttpOnly SameSite=Strict UI cookie."""
    return token_matches(
        request.cookies.get(SESSION_COOKIE_NAME, "").strip(),
        expected_session_token(request),
    )


async def require_session_token(request: Request) -> str:
    """FastAPI dependency enforcing per-instance session-token auth (fail-closed)."""
    token = extract_http_token(request)
    expected = expected_session_token(request)
    if not token_matches(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid UI session token.",
        )
    return token
