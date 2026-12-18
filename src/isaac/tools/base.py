
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from isaac.security.approval import Effect

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:

    success: bool = False
    output: str = ""
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class IsaacTool(ABC):

    name: str = ""
    description: str = ""
    risk_level: int = 1
    requires_approval: bool = False
    sandbox_required: bool = False
    effect: Effect | None = None

    parameters: dict[str, Any] = {"type": "object", "properties": {}}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "risk_level") and cls.risk_level >= 4:
            cls.requires_approval = True

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        pass

    async def aclose(self) -> None:
        return None

    def to_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk_level": self.risk_level,
            "requires_approval": self.requires_approval,
            "sandbox_required": self.sandbox_required,
            "parameters": self.parameters,
        }

    def approval_required(self, **kwargs: Any) -> bool:
        return self.requires_approval

    def effective_risk_level(self, **kwargs: Any) -> int:
        return self.risk_level

    def classify_effect(self, **kwargs: Any) -> Effect | None:
        return self.effect

    def to_function_schema(self) -> dict[str, Any]:
        params = self.parameters or {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }


class ToolRegistry:

    def __init__(self) -> None:
        self._tools: dict[str, IsaacTool] = {}

    def register(self, tool: IsaacTool) -> None:
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s (risk=%d)", tool.name, tool.risk_level)

    def get(self, name: str) -> IsaacTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def list_all(self) -> list[IsaacTool]:
        return list(self._tools.values())

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def filter_by_max_risk(self, max_risk: int) -> list[IsaacTool]:
        return [t for t in self._tools.values() if t.risk_level <= max_risk]


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry
