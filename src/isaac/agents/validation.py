
from __future__ import annotations

from typing import Any

_TYPE_CHECKS: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_args(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    properties: dict[str, Any] = schema.get("properties") or {}
    required = schema.get("required") or []

    for name in required:
        if name not in args or args[name] is None:
            problems.append(f"missing required parameter '{name}'")

    for name, value in args.items():
        spec = properties.get(name)
        if spec is None:
            if properties:
                known = ", ".join(sorted(properties))
                problems.append(f"unknown parameter '{name}' (expected one of: {known})")
            continue
        declared = spec.get("type")
        expected = _TYPE_CHECKS.get(str(declared)) if declared else None
        if expected is None or value is None:
            continue
        if isinstance(value, bool) and declared in ("number", "integer"):
            problems.append(f"parameter '{name}' must be {declared}, got boolean")
        elif not isinstance(value, expected):
            problems.append(f"parameter '{name}' must be {declared}, got {type(value).__name__}")
    return problems
