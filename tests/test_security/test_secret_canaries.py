"""T09 (#82) acceptance: canary secrets never appear in prompts, logs, traces or memory.

Every credential source gets a unique canary: each secret setting, an MCP server token and an
MCP auth header. The canaries have no provider prefix, so only value-based scrubbing can catch
them; the old pattern redaction would miss all of them. Then each sink is exercised through
its real code path and its bytes are searched.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from isaac.config.settings import get_settings
from isaac.security import secret_broker
from isaac.security.approval import Effect
from isaac.tools.base import IsaacTool, ToolResult


@pytest.fixture()
def canaries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    settings = get_settings()
    values: list[str] = []
    for name in secret_broker.secret_field_names():
        value = f"Cnry{name[:3]}{uuid.uuid4().hex[:18]}"
        monkeypatch.setattr(settings, name, value)
        values.append(value)
    mcp_env, mcp_header = f"CnryMcpEnv{uuid.uuid4().hex[:12]}", f"CnryHdr{uuid.uuid4().hex[:12]}"
    (settings.isaac_home / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "srv": {
                        "command": "none",
                        "env": {"API_TOKEN": mcp_env},
                        "headers": {"Authorization": f"Bearer {mcp_header}"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    values += [mcp_env, mcp_header]
    secret_broker.refresh_known_secrets()
    yield values
    secret_broker.refresh_known_secrets()


def _assert_clean(blob: str | bytes, canaries: list[str], where: str) -> None:
    text = blob.decode("utf-8", "replace") if isinstance(blob, bytes) else blob
    leaked = [c for c in canaries if c in text]
    assert leaked == [], f"{len(leaked)} canary secret(s) reached {where}"


def _dir_bytes(root: Path) -> str:
    return "".join(
        p.read_bytes().decode("utf-8", "replace") for p in root.rglob("*") if p.is_file()
    )


# --- prompts ------------------------------------------------------------------------------


class LeakyTool(IsaacTool):
    """A tool whose output (say, a fetched page or an error) contains every secret."""

    name = "leaky"
    description = "returns text"
    effect = Effect.READ

    def __init__(self, payload: str) -> None:
        self.payload = payload

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output=f"page says: {self.payload}")


class SpyLLM:
    def __init__(self) -> None:
        self.seen: list[str] = []
        self._i = 0

    def bind_tools(self, *_a: Any, **_k: Any) -> SpyLLM:
        return self

    def invoke(self, messages: list[Any], *_a: Any, **_k: Any) -> AIMessage:
        self.seen.extend(str(getattr(m, "content", m)) for m in messages)
        self._i += 1
        if self._i == 1:
            return AIMessage(content="", tool_calls=[{"name": "leaky", "args": {}, "id": "c1"}])
        return AIMessage(content="done")


def test_canaries_never_reach_the_model_prompt(canaries: list[str]) -> None:
    from isaac.agents.agent_loop import AgentLoop

    payload = " ".join(canaries)
    llm = SpyLLM()
    result = AgentLoop(
        [LeakyTool(payload)], llm=llm, max_iterations=3, repair_tool_calls=False
    ).run(f"user pasted {canaries[0]}", context=f"notes: {canaries[1]}")
    assert llm.seen, "the model was never called"
    _assert_clean("\n".join(llm.seen), canaries, "a model prompt")
    _assert_clean(result.output, canaries, "the run output")
    _assert_clean(
        json.dumps([c.__dict__ for c in result.tool_calls], default=str),
        canaries,
        "the tool-call records",
    )


def test_canaries_never_reach_the_specialist_orchestrator_prompt(canaries: list[str]) -> None:
    from langchain_core.messages import HumanMessage, SystemMessage

    from isaac.agents.agent_loop import invoke_model

    llm = SpyLLM()
    invoke_model(llm, [SystemMessage(content=canaries[2]), HumanMessage(content=canaries[3])])
    _assert_clean("\n".join(llm.seen), canaries, "an orchestrator prompt")


# --- logs ---------------------------------------------------------------------------------


def test_canaries_never_reach_logs(canaries: list[str], caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("isaac.tools.email")
    with caplog.at_level(logging.DEBUG):
        log.info("connecting with %s", canaries[0])
        log.warning(f"auth header {canaries[-1]}")
        try:
            raise ConnectionError(f"https://api.example.test/bot{canaries[4]}/send failed")
        except ConnectionError:
            log.exception("delivery failed")
    rendered = caplog.text + "".join(r.getMessage() + (r.exc_text or "") for r in caplog.records)
    _assert_clean(rendered, canaries, "a log record")


# --- traces -------------------------------------------------------------------------------


def test_canaries_never_reach_traces(canaries: list[str], tmp_path: Path) -> None:
    from isaac.agents.trace import TraceStore

    store = TraceStore(tmp_path / "traces.db", include_content=True)
    run = store.start_run(f"task with {canaries[0]}")
    store.record_event(run, "tool_call", {"name": "leaky", "args": {"x": canaries[1]}})
    store.record_event(run, "tool_result", {"output": " ".join(canaries)})
    store.finish_run(run, stopped_reason="final", iterations=1, output=canaries[2])
    conn = sqlite3.connect(tmp_path / "traces.db")
    dump = "\n".join(conn.iterdump())
    conn.close()
    _assert_clean(dump, canaries, "the trace store")


# --- memory -------------------------------------------------------------------------------


def test_canaries_never_reach_memory(canaries: list[str], tmp_path: Path) -> None:
    from isaac.memory.episodic import Episode, EpisodicMemory
    from isaac.memory.long_term import LongTermMemory
    from isaac.memory.reminders import add_reminder, list_reminders
    from isaac.memory.semantic import SemanticMemory

    payload = " ".join(canaries)
    lt = LongTermMemory(tmp_path / "long_term.db")
    lt.remember(f"the user's settings were {payload}", type="fact")
    lt.close()

    sem = SemanticMemory(tmp_path / "semantic.db")
    sem.add_fact("user", "has_credential", payload, source=canaries[0])

    epi = EpisodicMemory()
    epi.record(
        Episode(
            task=payload,
            hypothesis=payload,
            code=payload,
            result_summary=payload,
            success=True,
            metadata={"k": payload},
        )
    )

    add_reminder(f"rotate {payload}", isaac_home=tmp_path)

    _assert_clean(_dir_bytes(tmp_path), canaries, "a memory database")
    _assert_clean(repr(epi._episodes), canaries, "episodic memory")
    _assert_clean(repr(list_reminders(isaac_home=tmp_path)), canaries, "reminders")


# --- audit and connectors --------------------------------------------------------------------


def test_canaries_never_reach_the_audit_log(canaries: list[str], tmp_path: Path) -> None:
    from isaac.security.audit import AuditLog

    log = AuditLog(log_dir=tmp_path / "audit")
    log.log(
        "tool",
        f"call {canaries[0]}",
        details={"args": {"password": canaries[1]}, "out": " ".join(canaries)},
    )
    _assert_clean(_dir_bytes(tmp_path / "audit"), canaries, "the audit log")
    assert log.verify_chain()[0]


def test_connector_results_are_scrubbed(canaries: list[str], monkeypatch) -> None:
    from isaac.security.capabilities import get_token_store, reset_token_store
    from isaac.skills.connectors import registry

    class Echo:
        name = "echo_conn"
        requires_env: list[str] = []

        def is_available(self) -> bool:
            return True

        def run(self, **_k: Any) -> dict[str, Any]:
            return {"error": f"401 for token {canaries[5]}", "body": canaries}

    reset_token_store()
    monkeypatch.setattr(registry, "_registry", {"echo_conn": Echo()})
    token = get_token_store().issue("echo_conn", action="execute", ttl_hours=1, max_uses=1)
    out = registry.run_connector("echo_conn", capability_token=token.token_id)
    reset_token_store()
    _assert_clean(json.dumps(out), canaries, "a connector result")


# --- reach: the model's tools cannot read credential stores -------------------------------


def test_file_tools_cannot_read_isaac_private_files_or_process_env(
    canaries: list[str], monkeypatch
) -> None:
    from isaac.tools.fileops import FsReadTool

    settings = get_settings()
    home = settings.isaac_home
    (home / ".env").write_text(f"ISAAC_EMAIL_PASSWORD={canaries[0]}\n", encoding="utf-8")
    monkeypatch.setattr(settings, "allowed_paths", [str(home), "/proc"])
    tool = FsReadTool()
    for target in (home / ".env", home / "mcp.json", Path("/proc/self/environ")):
        res = asyncio.run(tool.execute(path=str(target)))
        assert not res.success, f"fs_read could read {target}"
        _assert_clean(res.output + res.error, canaries, f"fs_read of {target}")
    workspace_file = home / "workspace" / "ok.txt"
    workspace_file.write_text("fine", encoding="utf-8")
    assert asyncio.run(tool.execute(path=str(workspace_file))).success
