"""T04 (#77): every finished run is saved to disk at once, so a killed run loses nothing.

Run 1 of the pre-registered test-split evaluation was stopped by the host at 79/252 runs and,
because results were written only at the end, only the console log survived.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

REPO = Path(__file__).resolve().parents[2]


class _FinalOnlyLLM:
    model = "scripted"
    temperature = 0.0

    def bind_tools(self, _schemas: Any) -> _FinalOnlyLLM:
        return self

    def invoke(self, _messages: Any, *args: Any, **kwargs: Any) -> AIMessage:
        return AIMessage(content="done")


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("run_s5_s6", REPO / "evals" / "run_s5_s6.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_run_is_appended_to_the_progress_file_as_it_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _load_script()
    monkeypatch.setattr("isaac.llm.provider.get_llm", lambda *_a, **_k: _FinalOnlyLLM())
    monkeypatch.setattr(script, "_ollama_details", lambda _model: {})
    progress = tmp_path / "x.progress.jsonl"
    seen: list[int] = []

    real_append = script._append_progress

    def spy(path: Path, record: dict[str, Any]) -> None:
        real_append(path, record)
        # The file already holds this record when the next run starts.
        seen.append(len(path.read_text(encoding="utf-8").splitlines()))

    monkeypatch.setattr(script, "_append_progress", spy)
    args = argparse.Namespace(split="dev", limit=2, repetitions=1, progress=str(progress))

    isaac, react = script._run_both(args)

    assert seen == [1, 2, 3, 4, 5]  # a start header, then one line per finished run
    lines = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    header, rows = lines[0], lines[1:]
    assert header["event"] == "start"
    assert header["tasks"] == [o["task_id"] for o in isaac["outcomes"]]
    assert [(r["system"], r["rep"]) for r in rows] == [("isaac", 0), ("react", 0)] * 2
    assert {r["outcome"]["task_id"] for r in rows} == {o["task_id"] for o in isaac["outcomes"]}
    assert all(r["outcome"]["status"] in {"PASS", "FAIL", "NOT_RUN"} for r in rows)
    assert len(react["outcomes"]) == 2
