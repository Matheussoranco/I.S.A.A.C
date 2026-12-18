
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import anthropic as _anthropic
from . import llamacpp as _llamacpp
from . import ollama as _ollama
from . import openai as _openai
from . import openai_compat as _openai_compat

ProviderBuilder = Callable[..., Any]

PROVIDERS: dict[str, ProviderBuilder] = {
    "ollama": _ollama.build,
    "llamacpp": _llamacpp.build,
    "openai_compat": _openai_compat.build,
    "openai": _openai.build,
    "anthropic": _anthropic.build,
}

LOCAL_PROVIDERS: tuple[str, ...] = ("ollama", "llamacpp", "openai_compat")
"""Providers considered fully local (no outbound traffic to vendor APIs)."""


def get_provider(name: str) -> ProviderBuilder:
    key = name.lower().strip()
    if key not in PROVIDERS:
        raise KeyError(f"Unknown LLM provider: {name!r}. Known: {', '.join(sorted(PROVIDERS))}.")
    return PROVIDERS[key]


def is_local(name: str) -> bool:
    return name.lower().strip() in LOCAL_PROVIDERS
