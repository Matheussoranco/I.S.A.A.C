"""I/O Sanitization — clean all text crossing the agent boundary.

Provides functions to sanitize:
- **Input**: user messages, tool outputs, external API responses.
- **Output**: LLM-generated text before it reaches tools, emails, files.

Defences
--------
1. Strip ANSI escape sequences.
2. Neutralise Markdown/HTML injection vectors.
3. Enforce maximum length limits.
4. Remove null bytes and other control characters.
5. Validate and sanitize file paths against traversal attacks.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


_ANSI_RE = re.compile(
    r"""
    \x1b          # ESC
    (?:
        \[[\d;]*[A-Za-z]   # CSI sequences
        | \][^\x07\x1b]*(?:\x07|\x1b\\)  # OSC sequences
        | [()][AB012]       # Charset selection
        | [=>]              # Misc
    )
    """,
    re.VERBOSE,
)

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_NULL_RE = re.compile(r"\x00")

_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")

_TRAVERSAL_RE = re.compile(r"(?:^|[/\\])\.\.(?:[/\\]|$)")

MAX_INPUT_LENGTH = 100_000  # 100 KB
MAX_OUTPUT_LENGTH = 200_000  # 200 KB
MAX_PATH_LENGTH = 500


def sanitize_text(
    text: str,
    *,
    max_length: int = MAX_INPUT_LENGTH,
    strip_ansi: bool = True,
    strip_html: bool = False,
    strip_control: bool = True,
) -> str:
    """Sanitize a text string by removing dangerous sequences."""
    if not text:
        return ""

    # Bound the work before running any regex over attacker-controlled input.
    if len(text) > max_length:
        text = text[:max_length]
        logger.debug("Text truncated to %d chars.", max_length)

    text = _NULL_RE.sub("", text)

    if strip_ansi:
        text = _ANSI_RE.sub("", text)

    if strip_control:
        text = _CONTROL_RE.sub("", text)

    if strip_html:
        text = _HTML_TAG_RE.sub("", text)

    return text[:max_length]


def sanitize_input(text: str) -> str:
    """Sanitize user / external input before processing."""
    return sanitize_text(text, max_length=MAX_INPUT_LENGTH)


def sanitize_output(text: str) -> str:
    """Sanitize LLM output before sending to external systems."""
    return sanitize_text(
        text,
        max_length=MAX_OUTPUT_LENGTH,
        strip_html=True,
    )


def sanitize_path(
    path_str: str,
    *,
    root: Path | None = None,
    allow_absolute: bool = False,
) -> Path | None:
    """Sanitize a file path string."""
    if not path_str:
        return None

    if "\x00" in path_str:
        logger.warning("Path contains null byte — rejected.")
        return None

    if len(path_str) > MAX_PATH_LENGTH:
        logger.warning("Path exceeds max length (%d) — rejected.", MAX_PATH_LENGTH)
        return None

    if _TRAVERSAL_RE.search(path_str):
        logger.warning("Path contains traversal pattern — rejected: %s", path_str[:50])
        return None

    path = Path(path_str)
    if path.is_absolute() and not allow_absolute:
        logger.warning("Absolute path rejected: %s", path_str[:50])
        return None

    if root is not None:
        resolved = (root / path).resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            logger.warning("Path escapes root boundary — rejected.")
            return None
        return resolved

    return path


def sanitize_json_value(value: Any, *, max_depth: int = 10, _depth: int = 0) -> Any:
    """Recursively sanitize values in a JSON-like structure."""
    if _depth > max_depth:
        return "<depth_limit>"

    if isinstance(value, str):
        return sanitize_text(value, max_length=MAX_INPUT_LENGTH)
    elif isinstance(value, dict):
        return {
            sanitize_text(str(k), max_length=200): sanitize_json_value(
                v, max_depth=max_depth, _depth=_depth + 1
            )
            for k, v in value.items()
        }
    elif isinstance(value, list):
        return [sanitize_json_value(v, max_depth=max_depth, _depth=_depth + 1) for v in value]
    else:
        return value
