
from __future__ import annotations

import ast
import json
import logging
import re
import uuid
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "RepairOutcome",
    "looks_like_attempted_call",
    "reflexion_prompt",
    "repair_json",
    "salvage_tool_calls",
]

_NAME_KEYS = ("name", "tool", "tool_name", "function", "action", "recipient_name")
_ARG_KEYS = ("arguments", "args", "parameters", "params", "input", "tool_input", "action_input")

_TAG_RE = re.compile(
    r"<\s*(tool_call|function_call|tool)\s*>(?P<body>.*?)<\s*/\s*\1\s*>",
    re.DOTALL | re.IGNORECASE,
)
_FENCE_RE = re.compile(
    r"```(?:json|tool_code|tool_call|python|py)?\s*\n(?P<body>.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_PYCALL_RE = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<args>.*?)\)", re.DOTALL)

_SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "’": "'"})

_INTENT_RE = re.compile(
    r"\b(tool_call|function_call|i (?:will|'ll|should|need to) (?:call|use|invoke)|"
    r"calling the|use the .{0,24}tool)\b",
    re.IGNORECASE,
)
_ENVELOPE_KEY_RE = re.compile(
    r"[\"']\s*(arguments|tool_name|tool_call|function_call|parameters)\s*[\"']\s*:",
    re.IGNORECASE,
)


class RepairOutcome:

    NATIVE = "native"
    REPAIRED = "repaired"
    REFLEXION = "reflexion"
    FINAL = "final"


def repair_json(raw: str) -> Any | None:
    text = (raw or "").strip()
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    try:
        value = ast.literal_eval(text)
    except Exception:
        pass
    else:
        if isinstance(value, (dict, list)):
            return value

    patched = text
    patched = patched.translate(_SMART_QUOTES)
    patched = _repair_loose_json(patched)
    try:
        return json.loads(patched)
    except Exception:
        return None


def _repair_loose_json(text: str) -> str:
    out: list[str] = []
    index = 0
    in_string = False
    quote = ""
    while index < len(text):
        char = text[index]
        if in_string:
            out.append(char)
            if char == "\\" and index + 1 < len(text):
                out.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                in_string = False
            index += 1
            continue
        if char in "\"'":
            in_string = True
            quote = char
            out.append(char)
            index += 1
            continue
        if char == ",":
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            if lookahead < len(text) and text[lookahead] in "}]":
                index += 1
                continue
            out.append(char)
            index += 1
            continue
        if char in "{,":
            out.append(char)
            index += 1
            while index < len(text) and text[index].isspace():
                out.append(text[index])
                index += 1
            match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\s*:)", text[index:])
            if match:
                out.append(f'"{match.group(1)}"{match.group(2)}')
                index += match.end()
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _extract_balanced(text: str) -> list[str]:
    out: list[str] = []
    depth = 0
    start = -1
    in_str = False
    quote = ""
    escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                in_str = False
            continue
        if depth > 0 and ch in ('"', "'"):
            in_str = True
            quote = ch
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                out.append(text[start : i + 1])
                start = -1
            elif depth < 0:
                depth = 0
    return out


def _first_key(obj: dict[str, Any], keys: tuple[str, ...]) -> Any | None:
    lowered = {str(k).lower(): v for k, v in obj.items()}
    for key in keys:
        if key in lowered:
            return lowered[key]
    return None


def _normalise(obj: Any, known: set[str] | None) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None

    name = _first_key(obj, _NAME_KEYS)
    if isinstance(name, dict):
        inner = name
        name = _first_key(inner, _NAME_KEYS)
        args = _first_key(inner, _ARG_KEYS)
    else:
        args = _first_key(obj, _ARG_KEYS)

    if not isinstance(name, str) or not name.strip():
        if known and len(obj) == 1:
            solo_key, solo_val = next(iter(obj.items()))
            if solo_key in known and isinstance(solo_val, dict):
                return {"name": solo_key, "args": solo_val, "id": f"repair_{uuid.uuid4().hex[:8]}"}
        return None

    name = name.strip()
    if known and name not in known:
        return None

    if isinstance(args, str):
        parsed = repair_json(args)
        if not isinstance(parsed, dict):
            return None
        args = parsed
    elif not isinstance(args, dict):
        leftover = {
            k: v
            for k, v in obj.items()
            if str(k).lower() not in _NAME_KEYS and str(k).lower() not in _ARG_KEYS
        }
        args = leftover if leftover else {}

    return {"name": name, "args": args, "id": f"repair_{uuid.uuid4().hex[:8]}"}


def _from_pycall(text: str, known: set[str]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    whole = text.strip()
    for match in _PYCALL_RE.finditer(text):
        name = match.group("name")
        if name not in known:
            continue
        expr = match.group(0).strip()
        try:
            node = ast.parse(expr, mode="eval").body
        except Exception:
            continue
        if not isinstance(node, ast.Call) or node.args:
            continue
        args: dict[str, Any] = {}
        ok = True
        for kw in node.keywords:
            if kw.arg is None:
                ok = False
                break
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                ok = False
                break
        if not ok or (not args and expr != whole):
            continue
        calls.append({"name": name, "args": args, "id": f"repair_{uuid.uuid4().hex[:8]}"})
    return calls


def salvage_tool_calls(
    text: str,
    known_tools: set[str] | list[str] | None = None,
) -> list[dict[str, Any]]:
    if not text or not text.strip():
        return []
    known = {str(t) for t in known_tools} if known_tools else None

    calls: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(call: dict[str, Any] | None) -> None:
        if not call:
            return
        try:
            sig = f"{call['name']}:{json.dumps(call['args'], sort_keys=True, default=str)}"
        except Exception:
            sig = f"{call['name']}:{call['args']!r}"
        if sig not in seen:
            seen.add(sig)
            calls.append(call)

    for match in _TAG_RE.finditer(text):
        body = match.group("body").strip()
        parsed = repair_json(body)
        if isinstance(parsed, list):
            for item in parsed:
                _add(_normalise(item, known))
        else:
            _add(_normalise(parsed, known))
        if parsed is None:
            for blob in _extract_balanced(body):
                _add(_normalise(repair_json(blob), known))
    if calls:
        return calls

    for match in _FENCE_RE.finditer(text):
        body = match.group("body").strip()
        parsed = repair_json(body)
        if isinstance(parsed, list):
            for item in parsed:
                _add(_normalise(item, known))
        elif parsed is not None:
            _add(_normalise(parsed, known))
        else:
            for blob in _extract_balanced(body):
                _add(_normalise(repair_json(blob), known))
        if not calls and known:
            calls.extend(_from_pycall(body, known))
    if calls:
        return calls

    for blob in _extract_balanced(text):
        _add(_normalise(repair_json(blob), known))
    if calls:
        return calls

    if known:
        for call in _from_pycall(text, known):
            _add(call)
    return calls


def looks_like_attempted_call(text: str, known_tools: set[str] | list[str] | None = None) -> bool:
    if not text or not text.strip():
        return False
    if _INTENT_RE.search(text) or _ENVELOPE_KEY_RE.search(text):
        return True
    known = {str(t) for t in known_tools} if known_tools else set()
    if known and any(re.search(rf"\b{re.escape(n)}\s*\(", text) for n in known):
        return True
    return "{" in text and bool(known) and any(n in text for n in known)


def reflexion_prompt(
    text: str,
    known_tools: set[str] | list[str] | None = None,
    error: str = "",
) -> str:
    names = sorted({str(t) for t in known_tools}) if known_tools else []
    tool_line = f"Available tools: {', '.join(names)}.\n" if names else ""
    detail = f"Parser error: {error}\n" if error else ""
    excerpt = (text or "").strip()
    if len(excerpt) > 400:
        excerpt = excerpt[:400] + " …"
    return (
        "Your last message looked like a tool call but could not be parsed, so "
        "no tool ran.\n"
        f"{detail}{tool_line}"
        "Do not describe the call in prose and do not wrap it in a code fence. "
        "Emit the tool call using the official tool-calling format.\n"
        "If you instead have the final answer, reply with the answer as plain "
        "text and no JSON.\n\n"
        f"Your unparseable message was:\n{excerpt}"
    )
