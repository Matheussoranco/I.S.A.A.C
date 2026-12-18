
from __future__ import annotations

from typing import Any

from isaac.memory.manager import get_memory_manager


def search_memory(query: str) -> dict[str, Any]:
    result = get_memory_manager().recall(query)
    return {
        "episodic": result.episodic_context,
        "semantic": result.semantic_facts,
        "procedural": result.relevant_skills,
        "combined": result.combined_context,
    }


def inspect_semantic_graph() -> dict:
    return get_memory_manager().semantic.graph_snapshot()
