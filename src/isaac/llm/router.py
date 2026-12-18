
from __future__ import annotations

import logging
import time
from enum import StrEnum
from typing import TYPE_CHECKING

from isaac.llm.providers.ollama import DEFAULT_BASE_URL, DEFAULT_MODEL

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)


class TaskComplexity(StrEnum):

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    REASONING = "reasoning"


class LLMRouter:

    _HEALTH_TTL_SECONDS: float = 60.0
    """Re-check Ollama availability at most once every 60 s."""

    def __init__(
        self,
        ollama_base_url: str = DEFAULT_BASE_URL,
        light_model: str = DEFAULT_MODEL,
        heavy_model: str = DEFAULT_MODEL,
        fallback_provider: str = "",
    ) -> None:
        self._ollama_base_url = ollama_base_url.rstrip("/")
        self._light_model = light_model
        self._heavy_model = heavy_model
        self._fallback_provider = fallback_provider
        self._ollama_available: bool | None = None
        self._last_health_check: float = time.monotonic()

    def _check_ollama_health(self) -> bool:
        now = time.monotonic()
        if (
            self._ollama_available is not None
            and (now - self._last_health_check) < self._HEALTH_TTL_SECONDS
        ):
            return self._ollama_available

        import httpx

        try:
            url = f"{self._ollama_base_url}/api/tags"
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(url)
                self._ollama_available = resp.status_code == 200
        except httpx.RequestError as e:
            logger.warning(
                "Ollama is not available at %s — will use fallback provider. (%s)",
                self._ollama_base_url,
                e,
            )
            self._ollama_available = False

        self._last_health_check = time.monotonic()
        if self._ollama_available:
            logger.info("Ollama is available at %s.", self._ollama_base_url)
        return bool(self._ollama_available)

    @property
    def ollama_available(self) -> bool:
        return self._check_ollama_health()

    def _build_ollama_model(self, model_name: str) -> BaseChatModel:
        try:
            from langchain_ollama import ChatOllama

            from isaac.llm.providers.ollama import request_options

            return ChatOllama(
                model=model_name,
                base_url=self._ollama_base_url,
                temperature=0.2,
                **request_options(),
            )
        except ImportError:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model_name,
                base_url=f"{self._ollama_base_url}/v1",
                api_key="ollama",  # type: ignore[arg-type]
                temperature=0.2,
            )

    def _build_fallback_model(self) -> BaseChatModel:
        from isaac.config.settings import get_settings
        from isaac.llm.provider import build_llm_for_profile

        cfg = get_settings().llm
        return build_llm_for_profile(
            self._fallback_provider,
            cfg.strong_model or cfg.model_name,
        )

    def route(self, task_complexity: str | TaskComplexity) -> BaseChatModel:
        complexity = TaskComplexity(task_complexity)

        if self._check_ollama_health():
            if complexity in (TaskComplexity.SIMPLE, TaskComplexity.MODERATE):
                logger.info("Router: %s → Ollama light (%s)", complexity.value, self._light_model)
                return self._build_ollama_model(self._light_model)
            else:
                logger.info("Router: %s → Ollama heavy (%s)", complexity.value, self._heavy_model)
                return self._build_ollama_model(self._heavy_model)

        if self._fallback_provider:
            logger.info(
                "Router: Ollama unavailable, falling back to %s for %s task.",
                self._fallback_provider,
                complexity.value,
            )
            return self._build_fallback_model()

        logger.warning("Router: no fallback configured — attempting Ollama regardless.")
        model = (
            self._light_model
            if complexity
            in (
                TaskComplexity.SIMPLE,
                TaskComplexity.MODERATE,
            )
            else self._heavy_model
        )
        return self._build_ollama_model(model)

    def route_for_guard(self) -> BaseChatModel:
        if self._check_ollama_health():
            return self._build_ollama_model(self._light_model)

        logger.warning("Router: Ollama unavailable for guard — attempting anyway.")
        return self._build_ollama_model(self._light_model)


_router: LLMRouter | None = None


def get_router() -> LLMRouter:
    import warnings

    warnings.warn(
        "isaac.llm.router.get_router / LLMRouter is deprecated; "
        "use isaac.llm.multimodal_router.get_multimodal_router instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    global _router
    if _router is None:
        from isaac.config.settings import get_settings

        _s = get_settings()
        _router = LLMRouter(
            ollama_base_url=_s.ollama_base_url,
            light_model=_s.ollama_light_model,
            heavy_model=_s.ollama_heavy_model,
            fallback_provider=_s.llm_fallback_provider,
        )
    return _router


def reset_router() -> None:
    global _router
    _router = None
