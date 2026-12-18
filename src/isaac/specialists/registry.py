
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from isaac.specialists.base import Specialist

logger = logging.getLogger(__name__)

SPECIALIST_CLASSES: dict[str, type[Specialist]] = {}

_builtins_loaded = False


def register_specialist(cls: type[Specialist]) -> type[Specialist]:
    name = getattr(cls, "name", "") or ""
    key = name.strip().lower()
    if not key:
        raise ValueError(f"Specialist {cls!r} must define a non-empty 'name'")
    if key in SPECIALIST_CLASSES and SPECIALIST_CLASSES[key] is not cls:
        logger.warning("Overriding already-registered specialist %r", key)
    SPECIALIST_CLASSES[key] = cls
    return cls


def _ensure_builtins_loaded() -> None:
    global _builtins_loaded
    if _builtins_loaded:
        return
    _builtins_loaded = True
    try:
        import isaac.specialists.roster  # noqa: F401  (side-effect import)
    except Exception:  # pragma: no cover - defensive; roster import shouldn't fail
        _builtins_loaded = False
        logger.exception("Failed to import the built-in specialist roster")
        raise


def get_specialist_class(name: str) -> type[Specialist] | None:
    _ensure_builtins_loaded()
    return SPECIALIST_CLASSES.get(name.strip().lower())


def get_specialist(name: str, **kwargs) -> Specialist:
    _ensure_builtins_loaded()
    cls = SPECIALIST_CLASSES.get(name.strip().lower())
    if cls is None:
        raise KeyError(f"No specialist registered under name {name!r}")
    return cls(**kwargs)


def specialist_names() -> list[str]:
    _ensure_builtins_loaded()
    return list(SPECIALIST_CLASSES.keys())


def list_specialists() -> list[dict]:
    _ensure_builtins_loaded()
    return [cls().card() for cls in SPECIALIST_CLASSES.values()]


def all_specialists(**kwargs) -> dict[str, Specialist]:
    _ensure_builtins_loaded()
    return {name: cls(**kwargs) for name, cls in SPECIALIST_CLASSES.items()}
