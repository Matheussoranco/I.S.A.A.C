
from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, WebSocket, status
from starlette.requests import HTTPConnection

SESSION_TOKEN_HEADER = "X-Isaac-Token"
SESSION_COOKIE_NAME = "isaac_session"


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def expected_session_token(connection: HTTPConnection) -> str:
    raw = getattr(connection.app.state, "session_token", "")
    return raw.strip() if isinstance(raw, str) else ""


def token_matches(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _bearer_token(connection: HTTPConnection) -> str:
    auth = connection.headers.get("authorization", "").strip()
    if len(auth) > 7 and auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return ""


def extract_http_token(request: Request) -> str:
    header = request.headers.get(SESSION_TOKEN_HEADER, "").strip()
    if header:
        return header
    return _bearer_token(request)


def extract_ws_token(websocket: WebSocket) -> str:
    header = websocket.headers.get(SESSION_TOKEN_HEADER, "").strip()
    if header:
        return header
    bearer = _bearer_token(websocket)
    if bearer:
        return bearer
    return websocket.query_params.get("token", "").strip()


def has_valid_http_token(request: Request) -> bool:
    return token_matches(extract_http_token(request), expected_session_token(request))


def has_valid_ws_token(websocket: WebSocket) -> bool:
    return token_matches(extract_ws_token(websocket), expected_session_token(websocket))


def has_valid_session_cookie(request: Request) -> bool:
    return token_matches(
        request.cookies.get(SESSION_COOKIE_NAME, "").strip(),
        expected_session_token(request),
    )


async def require_session_token(request: Request) -> str:
    token = extract_http_token(request)
    expected = expected_session_token(request)
    if not token_matches(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid UI session token.",
        )
    return token
