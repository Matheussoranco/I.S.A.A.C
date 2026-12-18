
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

logger = logging.getLogger(__name__)


class BaseConnector(ABC):

    name: str = ""
    description: str = ""
    requires_env: ClassVar[list[str]] = []

    def is_available(self) -> bool:
        try:
            from isaac.config.settings import env_is_set
        except Exception:
            import os as _os

            return all(_os.environ.get(var) for var in self.requires_env)
        return all(env_is_set(var) for var in self.requires_env)

    @abstractmethod
    def run(self, **kwargs: Any) -> dict[str, Any]:
        pass

    def to_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "available": self.is_available(),
        }
