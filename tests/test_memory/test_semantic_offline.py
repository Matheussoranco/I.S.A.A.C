"""Facts can be saved and found when the embedding model cannot be downloaded."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from isaac.memory.semantic import SemanticMemory


def test_facts_work_without_embeddings(tmp_path: Path) -> None:
    memory = SemanticMemory(tmp_path / "semantic.db")
    memory._chroma_collection = MagicMock()
    memory._chroma_collection.upsert.side_effect = ConnectionError("offline")
    memory._chroma_collection.query.side_effect = ConnectionError("offline")

    memory.add_fact("sky", "is", "blue")
    assert [f.object for f in memory.query_facts(subject="sky")] == ["blue"]
    assert memory.search_similar_facts("sky") == []
