"""Explorer Node — pre-planning read-only context gathering.

Uses the read-only ``web_search`` tool to gather context before planning,
without calling the LLM.
"""

from __future__ import annotations

import logging
from typing import Any

from isaac.core.state import IsaacState, WorldModel

logger = logging.getLogger(__name__)


def explorer_node(state: IsaacState) -> dict[str, Any]:
    """LangGraph node: explore the problem space before planning."""
    world_model: WorldModel = state.get("world_model", WorldModel())
    observations = list(world_model.observations)
    hypothesis = state.get("hypothesis", "")

    new_obs = _explore_general(state)
    observations.extend(new_obs)

    _store_exploration_facts(observations)
    world_model.observations = observations

    return {
        "world_model": world_model,
        "hypothesis": hypothesis,
        "current_phase": "explorer",
    }


def _explore_general(state: IsaacState) -> list[str]:
    observations: list[str] = []
    messages = state.get("messages", [])
    if not messages:
        return observations

    user_text = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_text = str(msg.content)
            break

    if not user_text:
        return observations

    try:
        import asyncio

        from isaac.tools.base import get_tool_registry

        registry = get_tool_registry()
        search_tool = registry.get("web_search")
        if search_tool is not None:
            query = user_text[:100]
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures

                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        result = pool.submit(
                            asyncio.run,
                            search_tool.execute(query=query, max_results=3),
                        ).result()
                else:
                    result = loop.run_until_complete(
                        search_tool.execute(query=query, max_results=3)
                    )
            except RuntimeError:
                result = asyncio.run(search_tool.execute(query=query, max_results=3))

            if result.success and result.output:
                observations.append(f"Web search results for '{query[:50]}':")
                observations.append(result.output[:1000])
    except Exception as exc:
        logger.debug("General exploration web search failed: %s", exc)

    return observations


def _store_exploration_facts(observations: list[str]) -> None:
    try:
        from isaac.memory.manager import get_memory_manager

        mm = get_memory_manager()
        for obs in observations[:20]:
            if len(obs) > 10:
                mm.store_fact(
                    subject="exploration",
                    predicate="observed",
                    object=obs[:200],
                    confidence=0.7,
                )
    except Exception as exc:
        logger.debug("Failed to store exploration facts: %s", exc)
