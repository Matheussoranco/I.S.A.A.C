
from __future__ import annotations

import logging
import threading
from collections.abc import Iterable

from isaac.specialists.experts.base import Expert

logger = logging.getLogger(__name__)


class ExpertRegistry:

    def __init__(self) -> None:
        self._experts: dict[str, Expert] = {}
        self._lock = threading.RLock()

    def register(self, expert: Expert) -> None:
        with self._lock:
            if expert.name in self._experts:
                logger.debug("Replacing expert %r in registry.", expert.name)
            self._experts[expert.name] = expert

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._experts.pop(name, None) is not None

    def get(self, name: str) -> Expert | None:
        return self._experts.get(name)

    def all(self) -> list[Expert]:
        with self._lock:
            return list(self._experts.values())

    def by_domain(self, domain: str) -> list[Expert]:
        return [e for e in self.all() if domain in e.domains]

    def names(self) -> list[str]:
        return [e.name for e in self.all()]


_instance: ExpertRegistry | None = None
_init_lock = threading.Lock()


def register_default_experts(registry: ExpertRegistry) -> None:
    try:
        from isaac.specialists.experts.language import LanguageExpert

        registry.register(LanguageExpert())
    except Exception as exc:
        logger.error("Failed to register LanguageExpert: %s", exc)

    optional = [
        ("isaac.specialists.experts.math", "MathExpert"),
        ("isaac.specialists.experts.code", "CodeExpert"),
        ("isaac.specialists.experts.kg", "KGExpert"),
        ("isaac.specialists.experts.logic", "LogicExpert"),
        ("isaac.specialists.experts.vision", "VisionExpert"),
    ]
    for module, cls_name in optional:
        try:
            mod = __import__(module, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            registry.register(cls())
        except Exception as exc:
            logger.debug("Optional expert %s.%s not available: %s", module, cls_name, exc)


def get_registry() -> ExpertRegistry:
    global _instance
    if _instance is None:
        with _init_lock:
            if _instance is None:
                _instance = ExpertRegistry()
                register_default_experts(_instance)
    return _instance


def reset_registry() -> None:
    global _instance
    _instance = None


def iter_experts() -> Iterable[Expert]:
    yield from get_registry().all()
