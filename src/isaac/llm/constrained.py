
from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "CONSTRAINED_SYSTEM_SUFFIX",
    "NO_TOOL",
    "apply_constraint",
    "gbnf_for_tools",
    "parse_envelope",
    "supports_constrained_decoding",
    "tool_envelope_schema",
]

NO_TOOL = "none"

CONSTRAINED_SYSTEM_SUFFIX = """
You must reply with a single JSON object and nothing else.

To use a tool:
  {"tool": "<tool name>", "arguments": {<arguments for that tool>}}

To give your final answer:
  {"tool": "none", "final_answer": "<your answer>"}

Never wrap the JSON in a code fence. Never emit more than one object.
"""


def tool_envelope_schema(
    tools: list[dict[str, Any]],
    per_tool: bool = True,
) -> dict[str, Any]:
    names = [n for n in (_tool_name(t) for t in tools) if n]

    if not per_tool:
        return {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": [*names, NO_TOOL]},
                "arguments": {"type": "object"},
                "final_answer": {"type": "string"},
            },
            "required": ["tool"],
        }

    branches: list[dict[str, Any]] = []
    for tool in tools:
        name = _tool_name(tool)
        if not name:
            continue
        branches.append(
            {
                "type": "object",
                "properties": {
                    "tool": {"const": name},
                    "arguments": _tool_params(tool),
                },
                "required": ["tool", "arguments"],
            }
        )
    branches.append(
        {
            "type": "object",
            "properties": {
                "tool": {"const": NO_TOOL},
                "final_answer": {"type": "string"},
            },
            "required": ["tool", "final_answer"],
        }
    )
    return {"oneOf": branches}


def _tool_name(tool: dict[str, Any]) -> str:
    if not isinstance(tool, dict):
        return ""
    fn = tool.get("function")
    if isinstance(fn, dict):
        return str(fn.get("name") or "")
    return str(tool.get("name") or "")


def _tool_params(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function") if isinstance(tool, dict) else None
    src = fn if isinstance(fn, dict) else tool
    params = src.get("parameters") if isinstance(src, dict) else None
    if isinstance(params, dict) and params:
        return params
    return {"type": "object"}


_GBNF_PRELUDE = r"""
ws      ::= [ \t\n]*
string  ::= "\"" char* "\"" ws
char    ::= [^"\\] | "\\" ["\\/bfnrt] | "\\u" hex hex hex hex
hex     ::= [0-9a-fA-F]
number  ::= "-"? int frac? exp? ws
int     ::= "0" | [1-9] [0-9]*
frac    ::= "." [0-9]+
exp     ::= [eE] [-+]? [0-9]+
boolean ::= ("true" | "false") ws
null    ::= "null" ws
value   ::= string | number | object | array | boolean | null
array   ::= "[" ws (value ("," ws value)*)? "]" ws
object  ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
""".strip()


def _gbnf_literal(text: str) -> str:
    return '"\\"' + text.replace("\\", "\\\\").replace('"', '\\"') + '\\""'


def gbnf_for_tools(tools: list[dict[str, Any]], per_tool: bool = True) -> str:
    names = [n for n in (_tool_name(t) for t in tools) if n]
    if not names:
        return _GBNF_PRELUDE + '\nroot ::= "{" ws string ":" ws value "}" ws\n'

    lines = [_GBNF_PRELUDE, ""]
    if per_tool:
        alts = []
        for i, name in enumerate(names):
            rule = f"call{i}"
            lines.append(
                f'{rule} ::= "{{" ws "\\"tool\\"" ws ":" ws {_gbnf_literal(name)} ws '
                f'"," ws "\\"arguments\\"" ws ":" ws object "}}" ws'
            )
            alts.append(rule)
        lines.append(
            'answer ::= "{" ws "\\"tool\\"" ws ":" ws '
            f'{_gbnf_literal(NO_TOOL)} ws "," ws "\\"final_answer\\"" ws ":" ws string "}}" ws'
        )
        lines.append("root ::= " + " | ".join([*alts, "answer"]))
    else:
        enum = " | ".join(_gbnf_literal(n) for n in [*names, NO_TOOL])
        lines.append(f"toolname ::= {enum}")
        lines.append(
            'root ::= "{" ws "\\"tool\\"" ws ":" ws toolname ws '
            '("," ws string ":" ws value)* "}" ws'
        )
    return "\n".join(lines) + "\n"


def supports_constrained_decoding(llm: Any) -> str:
    cls = type(llm).__name__.lower()
    if "ollama" in cls:
        return "ollama"
    base_url = str(
        getattr(llm, "openai_api_base", "") or getattr(llm, "base_url", "") or ""
    ).lower()
    if "11434" in base_url or "ollama" in base_url:
        return "ollama"
    if "8080" in base_url or "llama" in base_url:
        return "grammar"
    if "openai" in cls or "chatopenai" in cls:
        return "json"
    return ""


def apply_constraint(
    llm: Any,
    tools: list[dict[str, Any]],
    channel: str = "",
    per_tool: bool = True,
) -> Any:
    channel = channel or supports_constrained_decoding(llm)
    if not channel:
        return llm

    try:
        if channel == "ollama":
            schema = tool_envelope_schema(tools, per_tool=per_tool)
            return llm.bind(format=schema)
        if channel == "grammar":
            grammar = gbnf_for_tools(tools, per_tool=per_tool)
            return llm.bind(extra_body={"grammar": grammar})
        if channel == "json":
            return llm.bind(response_format={"type": "json_object"})
    except Exception as exc:  # pragma: no cover - provider-specific
        logger.debug("constrained decoding unavailable (%s): %s", channel, exc)
    return llm


_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL)


def parse_envelope(
    text: str,
    known_tools: set[str] | list[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    from isaac.agents.tool_repair import repair_json, salvage_tool_calls

    raw = (text or "").strip()
    if not raw:
        return [], ""

    fence = _FENCE.search(raw)
    if fence:
        raw = fence.group(1).strip()

    obj = repair_json(raw)
    if isinstance(obj, dict):
        tool = obj.get("tool") or obj.get("name")
        if isinstance(tool, str):
            if tool.strip().lower() == NO_TOOL:
                answer = obj.get("final_answer") or obj.get("answer") or ""
                return [], str(answer)
            known = {str(t) for t in known_tools} if known_tools else None
            if known is None or tool.strip() in known:
                args = obj.get("arguments") or obj.get("args") or {}
                if isinstance(args, str):
                    parsed = repair_json(args)
                    args = parsed if isinstance(parsed, dict) else {}
                if not isinstance(args, dict):
                    args = {}
                import uuid

                return [
                    {
                        "name": tool.strip(),
                        "args": args,
                        "id": f"envelope_{uuid.uuid4().hex[:8]}",
                    }
                ], ""

    salvaged = salvage_tool_calls(text, known_tools)
    if salvaged:
        return salvaged, ""
    return [], text or ""
