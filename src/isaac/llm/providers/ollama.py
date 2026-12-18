
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"

DEFAULT_MODEL = "nemotron-3-nano:4b"
"""Default local model tag.  Install it with ``ollama pull nemotron-3-nano:4b``.

Single source of truth for the project-wide default model:
:pymod:`isaac.config.settings` imports it rather than repeating the literal.
"""


class OllamaUnavailableError(RuntimeError):
    pass


def _normalise_tag(tag: str) -> str:
    tag = tag.strip()
    return tag if ":" in tag else f"{tag}:latest"


def is_model_installed(model: str, installed: Iterable[str]) -> bool:
    want = _normalise_tag(model)
    return any(_normalise_tag(tag) == want for tag in installed)


def daemon_unreachable_message(base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL) -> str:
    return (
        f"Ollama is not reachable at {base_url}.\n"
        "\n"
        "I.S.A.A.C. runs local-first and will not silently fall back to a paid "
        "cloud API. Fix one of the following:\n"
        "\n"
        "  1. Start the daemon:   ollama serve\n"
        "  2. Install Ollama:     https://ollama.com/download\n"
        f"  3. Pull the model:     ollama pull {model}\n"
        "  4. Or point I.S.A.A.C. somewhere else, e.g.\n"
        "         ISAAC_OLLAMA_BASE_URL=http://<host>:11434\n"
        "         ISAAC_LLM_PROVIDER=anthropic   (with ANTHROPIC_API_KEY)\n"
        "         ISAAC_LLM_PROVIDER=openai      (with OPENAI_API_KEY)\n"
    )


def model_missing_message(
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    installed: Iterable[str] = (),
) -> str:
    have = ", ".join(sorted(installed)) or "(none)"
    return (
        f"Ollama is running at {base_url}, but the model {model!r} is not installed.\n"
        "\n"
        "Install it with:\n"
        "\n"
        f"    ollama pull {model}\n"
        "\n"
        f"Models currently installed: {have}\n"
        "\n"
        "Or point I.S.A.A.C. at a model you already have:\n"
        "    ISAAC_MODEL_NAME=<tag>\n"
        "    ISAAC_OLLAMA_LIGHT_MODEL=<tag>\n"
        "    ISAAC_OLLAMA_HEAVY_MODEL=<tag>\n"
    )


def preflight(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 5.0,
) -> None:
    base_url = base_url or DEFAULT_BASE_URL
    if not health_check(base_url, timeout=timeout):
        raise OllamaUnavailableError(daemon_unreachable_message(base_url, model))

    installed = list_models(base_url, timeout=timeout)
    if not is_model_installed(model, installed):
        raise OllamaUnavailableError(model_missing_message(model, base_url, installed))


def request_options() -> dict[str, int]:
    from isaac.config.settings import get_settings

    cfg = get_settings()
    options = {"num_ctx": cfg.ollama_num_ctx, "num_predict": cfg.ollama_num_predict}
    return {name: value for name, value in options.items() if value}


def build(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    vision: bool = False,
    check: bool = False,
    **extra: Any,
) -> BaseChatModel:
    base_url = base_url.rstrip("/")
    if check:
        preflight(model, base_url)
    try:
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {
            "model": model,
            "base_url": base_url,
            "temperature": temperature,
            **request_options(),
        }
        if max_tokens is not None:
            kwargs["num_predict"] = max_tokens
        kwargs.update(extra)
        return ChatOllama(**kwargs)
    except ImportError:
        logger.debug("langchain_ollama not installed — falling back to OpenAI shim.")
        from langchain_openai import ChatOpenAI

        kwargs2: dict[str, Any] = {
            "model": model,
            "base_url": f"{base_url}/v1",
            "api_key": "ollama",
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs2["max_tokens"] = max_tokens
        kwargs2.update(extra)
        return ChatOpenAI(**kwargs2)


def health_check(base_url: str = DEFAULT_BASE_URL, timeout: float = 5.0) -> bool:
    import httpx

    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{base_url.rstrip('/')}/api/tags")
            return r.status_code == 200
    except Exception:  # pragma: no cover — network paths
        return False


def list_models(base_url: str = DEFAULT_BASE_URL, timeout: float = 5.0) -> list[str]:
    import httpx

    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{base_url.rstrip('/')}/api/tags")
            r.raise_for_status()
            data = r.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:  # pragma: no cover
        return []
