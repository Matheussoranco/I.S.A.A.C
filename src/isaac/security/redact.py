
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google-key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "private-key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
    ),
    (
        "credential-assignment",
        re.compile(
            r"(?i)(?P<keyquote>[\"']?)"
            r"(?P<name>\b(?:[A-Za-z0-9]+[_-])*(?:password|passwd|api[_-]?key"
            r"|access[_-]?token|auth[_-]?token|secret|client[_-]?secret)\b)"
            r"(?P=keyquote)(?P<sep>\s*[=:]\s*)"
            r"(?:(?P<quote>[\"'])(?P<quoted>.*?)(?P=quote)"
            r"|(?P<plain>[^\s\"',;}]{6,}))"
        ),
    ),
]


def _redact_assignment(match: re.Match[str]) -> str:
    quote = match.group("quote") or ""
    return (
        f"{match.group('keyquote')}{match.group('name')}{match.group('keyquote')}"
        f"{match.group('sep')}{quote}[REDACTED:credential-assignment]{quote}"
    )


def redact_secrets(text: str) -> str:
    from isaac.security.secret_broker import scrub

    return scrub(text)


def redact_patterns(text: str) -> str:
    if not text:
        return text
    for kind, pattern in _PATTERNS:
        if kind == "credential-assignment":
            text = pattern.sub(_redact_assignment, text)
        else:
            text = pattern.sub(f"[REDACTED:{kind}]", text)
    return text


def contains_secret(text: str) -> bool:
    from isaac.security.secret_broker import contains_known_secret

    return contains_known_secret(text) or any(p.search(text) for _, p in _PATTERNS)
