"""Memory works without its embedding model, and never downloads it unasked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from isaac.doctor import run_checks
from isaac.memory import semantic
from isaac.memory.episodic import Episode, EpisodicMemory
from isaac.memory.semantic import SemanticMemory


@pytest.fixture
def no_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    download = MagicMock()
    monkeypatch.setattr(ONNXMiniLM_L6_V2, "DOWNLOAD_PATH", tmp_path / "model")
    monkeypatch.setattr(ONNXMiniLM_L6_V2, "_download", download)
    return download


def test_memory_works_without_the_model(tmp_path: Path, no_model: MagicMock) -> None:
    facts = SemanticMemory(tmp_path / "semantic.db")
    facts.add_fact("sky", "is", "blue")
    assert [f.object for f in facts.query_facts(subject="sky")] == ["blue"]
    assert facts.search_similar_facts("sky") == []

    episodes = EpisodicMemory(persist_dir=tmp_path / "episodes")
    episodes.record(Episode("paint the sky", "", "", "", True))
    assert [e.task for e in episodes.recall_relevant("sky")] == ["paint the sky"]

    [check] = [c for c in run_checks() if c.name == "memory model"]
    assert check.status == "warn" and "--download-memory-model" in check.detail
    no_model.assert_not_called()


def test_indexes_earlier_facts_once_the_model_is_installed(
    tmp_path: Path, no_model: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    SemanticMemory(tmp_path / "semantic.db").add_fact("sky", "is", "blue")

    chromadb = MagicMock()
    collection = chromadb.PersistentClient.return_value.get_or_create_collection.return_value
    collection.count.return_value = 0
    monkeypatch.setattr(semantic, "require_chromadb", lambda: chromadb)
    SemanticMemory(tmp_path / "semantic.db")
    assert collection.upsert.call_args.kwargs["documents"] == ["sky is blue"]
