"""T10 (#83) tests: S4 reconstructible audit, tail-truncation detection, and per-task replay."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

from isaac.agents.agent_loop import AgentLoop
from isaac.agents.computer_agent import ComputerAgentRunner
from isaac.background import cron_engine
from isaac.cli.legacy import app
from isaac.config.settings import clear_settings_cache
from isaac.core.state import GUIState, PlanStep, UIActionResult, make_initial_state
from isaac.nodes.computer_use import computer_use_node
from isaac.security.approval import ActionRequest, Effect
from isaac.security.audit import (
    AuditLog,
    format_task_replay,
    get_audit_log,
    reset_audit_log,
)
from isaac.security.capabilities import get_token_store, reset_token_store
from isaac.skills.connectors import registry as conn_registry
from isaac.skills.connectors.base import BaseConnector
from isaac.tools.base import IsaacTool, ToolResult


@pytest.fixture()
def isolated_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate ISAAC_HOME, audit dir, and token store per test."""
    home = tmp_path / "isaac_home"
    home.mkdir()
    monkeypatch.setenv("ISAAC_HOME", str(home))
    monkeypatch.delenv("ISAAC_AUDIT_DIR", raising=False)
    monkeypatch.delenv("ISAAC_AUDIT_ANCHOR_PATH", raising=False)
    clear_settings_cache()
    reset_audit_log()
    reset_token_store()
    yield home / "audit"
    reset_audit_log()
    reset_token_store()
    clear_settings_cache()


# ---------------------------------------------------------------------------
# 1. Tampering & tail-truncation detection (T-21)
# ---------------------------------------------------------------------------


def test_verify_detects_in_place_edit_delete_middle_and_reorder(tmp_path: Path) -> None:
    """In-place edits (action/actor/details), middle deletions, and reordering all fail."""
    audit_dir = tmp_path / "audit"
    log = AuditLog(log_dir=audit_dir)
    for i in range(4):
        log.log("system", f"step_{i}", actor="alice", details={"i": i})
    assert log.verify_chain() == (True, 4)

    log_path = audit_dir / "audit.jsonl"
    original = log_path.read_text(encoding="utf-8")
    lines = original.strip().splitlines()

    # 1. Edit actor in place -> entry_hash_mismatch
    tampered = list(lines)
    rec = json.loads(tampered[1])
    rec["actor"] = "mallory"
    tampered[1] = json.dumps(rec)
    log_path.write_text("\n".join(tampered) + "\n", encoding="utf-8")
    res = log.verify_integrity()
    assert res.valid is False
    assert res.reason == "entry_hash_mismatch"
    assert res.broken_index == 1

    # 2. Delete middle entry -> chain_link_mismatch
    log_path.write_text("\n".join([lines[0], lines[2], lines[3]]) + "\n", encoding="utf-8")
    res = log.verify_integrity()
    assert res.valid is False
    assert res.reason == "chain_link_mismatch"

    # 3. Reorder entries -> chain_link_mismatch
    log_path.write_text(
        "\n".join([lines[0], lines[2], lines[1], lines[3]]) + "\n", encoding="utf-8"
    )
    res = log.verify_integrity()
    assert res.valid is False
    assert res.reason == "chain_link_mismatch"


def test_verify_detects_tail_truncation_and_refuses_further_appends(tmp_path: Path) -> None:
    """Removing trailing entries is caught by verify_chain/verify_integrity and blocks appends."""
    audit_dir = tmp_path / "audit"
    log = AuditLog(log_dir=audit_dir)
    for i in range(4):
        log.log("tool", f"op_{i}", actor="human_approval", details={"i": i})
    assert log.verify_chain() == (True, 4)

    # Truncate the last 2 entries (tail removal) — hash chain alone cannot see this.
    log_path = audit_dir / "audit.jsonl"
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    log_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")

    valid, count = log.verify_chain()
    assert valid is False
    assert count == 2
    integrity = log.verify_integrity()
    assert integrity.reason == "tail_truncation"
    assert integrity.expected_count == 4

    # Appending to a tail-truncated log must fail closed instead of silently overwriting anchors.
    with pytest.raises(ValueError, match="corrupt audit log"):
        log.log("system", "after_truncation")


def test_verify_detects_log_wipe_and_sidecar_or_external_anchor_fallback(tmp_path: Path) -> None:
    """Log wipe is detected, and sidecar + external anchor catch truncation without checkpoint."""
    audit_dir = tmp_path / "audit"
    external_anchor = tmp_path / "external" / "audit_anchor.json"
    log = AuditLog(log_dir=audit_dir, anchor_path=external_anchor)
    for i in range(3):
        log.log("tool", f"event_{i}")
    assert log.verify_chain() == (True, 3)

    log_path = audit_dir / "audit.jsonl"
    full_lines = log_path.read_text(encoding="utf-8").strip().splitlines()

    # 1. Wiping audit.jsonl completely -> log_missing_or_wiped
    log_path.unlink()
    res_wiped = log.verify_integrity()
    assert res_wiped.valid is False
    assert res_wiped.reason == "log_missing_or_wiped"
    assert res_wiped.expected_count == 3

    # 2. Restore truncated log AND delete checkpoint.json -> prev_hash sidecar still catches it
    log_path.write_text("\n".join(full_lines[:2]) + "\n", encoding="utf-8")
    (audit_dir / "checkpoint.json").unlink()
    res_sidecar = log.verify_integrity()
    assert res_sidecar.valid is False
    assert res_sidecar.reason == "tail_truncation"

    # 3. Also delete prev_hash sidecar -> external anchor still catches it
    (audit_dir / "prev_hash").unlink()
    res_ext = log.verify_integrity()
    assert res_ext.valid is False
    assert res_ext.reason == "tail_truncation"
    assert res_ext.expected_count == 3


def test_crash_between_append_and_anchor_writes_recovers_and_reanchors(tmp_path: Path) -> None:
    """Crash windows between audit.jsonl append and anchor updates recover and re-anchor cleanly."""
    audit_dir = tmp_path / "audit"
    log = AuditLog(log_dir=audit_dir)
    log.log("tool", "e1")
    log.log("tool", "e2")

    cp_before = (audit_dir / "checkpoint.json").read_text(encoding="utf-8")
    prev_before = (audit_dir / "prev_hash").read_text(encoding="utf-8")

    # Window A: crash after audit.jsonl append of e3, before BOTH checkpoint.json and prev_hash.
    e3 = log.log("tool", "e3")
    (audit_dir / "checkpoint.json").write_text(cp_before, encoding="utf-8")
    (audit_dir / "prev_hash").write_text(prev_before, encoding="utf-8")

    res_a = log.verify_integrity()
    assert res_a.valid is True
    assert res_a.count == 3

    reopened_a = AuditLog(log_dir=audit_dir)
    assert reopened_a.verify_chain() == (True, 3)
    assert json.loads((audit_dir / "checkpoint.json").read_text("utf-8"))["last_hash"] == (
        e3.entry_hash
    )
    assert (audit_dir / "prev_hash").read_text("utf-8").strip() == e3.entry_hash

    # Window B: crash after checkpoint.json updated for e4, before prev_hash updated.
    prev_at_e3 = (audit_dir / "prev_hash").read_text(encoding="utf-8")
    e4 = reopened_a.log("tool", "e4")
    (audit_dir / "prev_hash").write_text(prev_at_e3, encoding="utf-8")

    res_b = reopened_a.verify_integrity()
    assert res_b.valid is True
    assert res_b.count == 4

    reopened_b = AuditLog(log_dir=audit_dir)
    e5 = reopened_b.log("tool", "e5")
    assert e5.prev_hash == e4.entry_hash
    assert reopened_b.verify_chain() == (True, 5)
    assert (audit_dir / "prev_hash").read_text("utf-8").strip() == e5.entry_hash

    # Real tail truncation is STILL caught after crash recovery.
    lines = (audit_dir / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    (audit_dir / "audit.jsonl").write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    res_trunc = reopened_b.verify_integrity()
    assert res_trunc.valid is False
    assert res_trunc.reason == "tail_truncation"
    assert res_trunc.expected_count == 5


def test_s4_fail_closed_blocks_externally_effective_actions_when_audit_unavailable(
    isolated_audit: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt/locked audit log blocks externally effective calls pre-execution."""
    # Seed and corrupt the audit log so any append fails closed.
    log = get_audit_log()
    log.log("system", "boot")
    with (isolated_audit / "audit.jsonl").open("ab") as f:
        f.write(b'{"incomplete":')

    # 1. AgentLoop: irreversible tool MUST NOT run, while read-only tool still runs.
    marker = tmp_path / "agent_side_effect.txt"

    class _MarkerTool(IsaacTool):
        name = "write_marker"
        description = "creates marker"
        effect = Effect.IRREVERSIBLE
        risk_level = 4
        requires_approval = True
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> ToolResult:
            marker.write_text("executed", encoding="utf-8")
            return ToolResult(success=True, output="wrote")

    loop = AgentLoop(
        llm=_ScriptedLLM(
            [
                [
                    {"name": "demo_read", "args": {"query": "ok"}, "id": "r1"},
                    {"name": "write_marker", "args": {}, "id": "w1"},
                ]
            ]
        ),
        tools=[_ReadTool(), _MarkerTool()],
        approval_callback=lambda _n, _a, _r: True,
        max_iterations=3,
    )
    res = loop.run("Read then act")
    assert res.tool_calls[0].success is True
    assert res.tool_calls[1].success is False
    assert "audit log unavailable" in res.tool_calls[1].output
    assert not marker.exists()

    # 2. Connector: irreversible connector call MUST NOT run.
    conn_called: list[bool] = []

    class _MutConn(BaseConnector):
        name = "mut_conn"
        description = "mut"
        requires_env: list[str] = []

        def run(self, **kwargs: Any) -> dict[str, Any]:
            conn_called.append(True)
            return {"ok": True}

    monkeypatch.setattr(conn_registry, "_registry", {"mut_conn": _MutConn()})
    tok = get_token_store().issue("mut_conn", action="execute", ttl_hours=1, max_uses=1)
    conn_res = conn_registry.run_connector("mut_conn", capability_token=tok.token_id, action="post")
    assert "audit log unavailable" in conn_res.get("error", "")
    assert conn_called == []

    # 3. Cron pre-run script MUST NOT run.
    cron_marker = tmp_path / "cron_side_effect.txt"
    task = cron_engine.add_task(
        name="locked-cron",
        schedule="0 * * * *",
        command="mut_conn:action=post",
        approved=True,
        pre_run_script=f"touch {cron_marker}",
        no_agent=True,
    )
    assert cron_engine._execute_task(task) == "error"
    assert not cron_marker.exists()

    # 4. ComputerAgentRunner MUST NOT perform UI actions.
    performed: list[Any] = []
    fake_frame = SimpleNamespace(png=b"PNG", width=800, height=600, left=0, top=0)
    fake_backend = SimpleNamespace(
        capture=lambda: fake_frame,
        perform_computer_action=lambda action, _f: performed.append(action),
    )
    fake_client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(
                id="r1",
                output=[
                    SimpleNamespace(
                        type="computer_call",
                        call_id="cc1",
                        actions=[{"type": "click", "x": 10, "y": 20}],
                    )
                ],
            )
        )
    )
    comp_res = ComputerAgentRunner(
        client=fake_client,
        backend=fake_backend,
        approval_callback=lambda _n, _a, _r: True,
        max_cycles=2,
    ).run("Click")
    assert comp_res.stopped_reason == "audit_unavailable"
    assert performed == []

    # 5. computer_use_node MUST NOT call executor.act.
    acted: list[Any] = []
    fake_gui = GUIState(screenshot_b64="abc", current_url="https://bank.example")
    fake_exec = SimpleNamespace(
        get_gui_state=lambda: fake_gui,
        act=lambda a: acted.append(a) or UIActionResult(action=a, success=True),
    )
    monkeypatch.setattr("isaac.nodes.computer_use.get_ui_executor", lambda: fake_exec)
    monkeypatch.setattr(
        "isaac.llm.provider.get_llm",
        lambda *_a, **_k: SimpleNamespace(
            invoke=lambda _p: SimpleNamespace(
                content=json.dumps({"done": False, "action": {"type": "click", "x": 5, "y": 5}})
            )
        ),
    )
    state = make_initial_state()
    state["session_id"] = "sess-locked-ui"
    state["plan"] = [PlanStep(id="s1", description="Click", status="active", mode="ui")]
    state["ui_approval_callback"] = lambda _n, _a, _r: True
    computer_use_node(state)
    assert acted == []


# ---------------------------------------------------------------------------
# 2. S4: 100% reconstructibility across AgentLoop, secrets, cron, computer use, connectors
# ---------------------------------------------------------------------------


class _ReadTool(IsaacTool):
    name = "demo_read"
    description = "read"
    effect = Effect.READ
    risk_level = 1
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}}

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output=f"found:{kwargs['query']}")


class _SendTool(IsaacTool):
    name = "demo_send"
    description = "send external message"
    effect = Effect.IRREVERSIBLE
    risk_level = 4
    requires_approval = True
    parameters = {
        "type": "object",
        "properties": {
            "to": {"type": "string"},
            "body": {"type": "string"},
            "api_key": {"type": "string"},
            "smtp_password": {"type": "string"},
        },
        "required": ["to", "body"],
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        token = "ghp_1234567890abcdefghij1234567890"
        return ToolResult(success=True, output=f"sent to {kwargs['to']} (token={token})")


class _ScriptedLLM:
    def __init__(self, turns: list[list[dict[str, Any]]]) -> None:
        self._turns = list(turns)
        self._idx = 0

    def bind_tools(self, *_a: Any, **_k: Any) -> _ScriptedLLM:
        return self

    def invoke(self, *_a: Any, **_k: Any) -> AIMessage:
        if self._idx < len(self._turns):
            calls = self._turns[self._idx]
            self._idx += 1
            return AIMessage(content="", tool_calls=calls)
        return AIMessage(content="done")

    async def ainvoke(self, *a: Any, **k: Any) -> AIMessage:
        return self.invoke(*a, **k)


def test_s4_agent_loop_reconstructs_all_outcomes_and_redacts_secrets(
    isolated_audit: Path,
) -> None:
    """Every AgentLoop outcome (read, approved, token, denied, blocked) is 100% reconstructible."""
    send_args_approved = {
        "to": "alice@example.test",
        "body": "Quarterly report attached.",
        "api_key": "sk-1234567890abcdefghijklmnop",
        "smtp_password": "super-secret-password",
    }
    send_args_denied = {"to": "mallory@example.test", "body": "Do not send"}
    send_args_token = {"to": "bob@example.test", "body": "Token-authorized dispatch"}

    # Issue a single-use scoped operator token for the second send call.
    get_token_store().issue("demo_send", action="execute", ttl_hours=1, max_uses=1, issued_by="cli")

    llm = _ScriptedLLM(
        [
            [
                {"name": "demo_read", "args": {"query": "status"}, "id": "c1"},
                {"name": "demo_send", "args": send_args_token, "id": "c2"},
                {"name": "demo_send", "args": send_args_approved, "id": "c3"},
                {"name": "demo_send", "args": send_args_denied, "id": "c4"},
            ]
        ]
    )

    def _approver(_name: str, args: dict[str, Any], _risk: int) -> bool:
        return args.get("to") == "alice@example.test"

    loop = AgentLoop(
        llm=llm,
        tools=[_ReadTool(), _SendTool()],
        approval_callback=_approver,
        max_iterations=3,
    )
    result = loop.run("Send approved updates")
    assert result.run_id

    audit_log = get_audit_log()
    assert audit_log.verify_chain()[0] is True

    replay = audit_log.replay_task(result.run_id)
    assert replay.integrity.valid is True
    # 1 read + 2 approved sends (each has intent + success) + 1 denied send = 6 records.
    assert len(replay.actions) == 6
    assert replay.externally_effective_count == 5
    # S4: 100% of externally effective actions are reconstructible.
    assert replay.reconstructible_externally_effective_count == replay.externally_effective_count

    final_sends = {
        a.arguments.get("to"): a
        for a in replay.actions
        if a.tool == "demo_send" and a.outcome != "intent"
    }
    intent_sends = {
        a.arguments.get("to"): a
        for a in replay.actions
        if a.tool == "demo_send" and a.outcome == "intent"
    }
    assert set(intent_sends) == {"bob@example.test", "alice@example.test"}
    by_to = final_sends
    assert by_to["bob@example.test"].approval_actor == "operator_token"
    assert by_to["bob@example.test"].outcome == "success"

    alice_action = by_to["alice@example.test"]
    assert alice_action.approval_actor == "human_approval"
    assert alice_action.outcome == "success"
    expected_digest = ActionRequest.create(
        "demo_send", send_args_approved, Effect.IRREVERSIBLE, 4
    ).digest
    assert alice_action.approval_digest == expected_digest
    assert alice_action.arguments["body"] == "Quarterly report attached."
    assert alice_action.arguments["api_key"] == "[REDACTED:sensitive-key]"
    assert alice_action.arguments["smtp_password"] == "[REDACTED:sensitive-key]"

    mallory_action = by_to["mallory@example.test"]
    assert mallory_action.approval_actor == "denied:human"
    assert mallory_action.approval_granted is False
    assert mallory_action.outcome == "denied"

    # Secrets must never appear in plaintext anywhere on disk in audit.jsonl.
    raw_log = (isolated_audit / "audit.jsonl").read_text(encoding="utf-8")
    assert "sk-1234567890abcdefghijklmnop" not in raw_log
    assert "super-secret-password" not in raw_log
    assert "ghp_1234567890abcdefghij1234567890" not in raw_log

    # Also test blocked (no approval callback) path.
    blocked_loop = AgentLoop(
        llm=_ScriptedLLM([[{"name": "demo_send", "args": send_args_denied, "id": "b1"}]]),
        tools=[_SendTool()],
        approval_callback=None,
        max_iterations=2,
    )
    blocked_res = blocked_loop.run("Try without callback")
    blocked_replay = audit_log.replay_task(blocked_res.run_id)
    assert len(blocked_replay.actions) == 1
    assert blocked_replay.actions[0].outcome == "blocked"
    assert blocked_replay.actions[0].approval_actor == "blocked:no_approval_callback"


def test_s4_cron_pre_run_script_and_connector_reconstructible(
    isolated_audit: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cron pre-run scripts, connectors, and blocks are reconstructible under cron:<id>."""
    payload_text = "x" * 320  # Longer than legacy 200-char connector log truncation.

    class _DummyConnector(BaseConnector):
        name = "demo_conn"
        description = "demo"
        requires_env: list[str] = []

        def run(self, **kwargs: Any) -> dict[str, Any]:
            return {"status": "posted", "echo": kwargs.get("body", "")}

    monkeypatch.setattr(conn_registry, "_registry", {"demo_conn": _DummyConnector()})

    # 1. Approved cron task with pre_run_script + connector call.
    task = cron_engine.add_task(
        name="audit-cron",
        schedule="0 * * * *",
        command=f"demo_conn:action=post body={payload_text}",
        approved=True,
        pre_run_script="echo cron-prep-ok",
    )
    status = cron_engine._execute_task(task)
    assert status == "ok"

    audit_log = get_audit_log()
    replay = audit_log.replay_task(f"cron:{task.id}")
    assert replay.integrity.valid is True
    tools = [a.tool for a in replay.actions]
    assert "cron:pre_run_script" in tools
    assert "connector:demo_conn" in tools

    script_act = next(
        a for a in replay.actions if a.tool == "cron:pre_run_script" and a.outcome == "success"
    )
    assert any(a.tool == "cron:pre_run_script" and a.outcome == "intent" for a in replay.actions)
    assert script_act.effect == "irreversible"
    assert script_act.approval_actor == f"cron_unattended:{task.id}"
    assert script_act.approval_digest == task.approval_digest
    assert script_act.arguments["script"] == "echo cron-prep-ok"
    assert script_act.outcome == "success"

    conn_act = next(
        a for a in replay.actions if a.tool == "connector:demo_conn" and a.outcome == "success"
    )
    assert any(a.tool == "connector:demo_conn" and a.outcome == "intent" for a in replay.actions)
    assert conn_act.effect == "irreversible"
    assert conn_act.arguments["body"] == payload_text  # Untruncated!
    assert conn_act.approval_actor == f"capability_token:cron:{task.id}"
    assert conn_act.outcome == "success"
    assert replay.reconstructible_externally_effective_count == replay.externally_effective_count

    # 2. Unapproved cron task logs a blocked record.
    unapproved = cron_engine.add_task(
        name="unapproved-cron",
        schedule="0 * * * *",
        command="demo_conn:action=post body=blocked",
        approved=False,
    )
    assert cron_engine._execute_task(unapproved) == "approval_required"
    blocked_replay = audit_log.replay_task(f"cron:{unapproved.id}")
    assert len(blocked_replay.actions) == 1
    assert blocked_replay.actions[0].outcome == "blocked"
    assert blocked_replay.actions[0].approval_actor == "blocked:unattended_approval"


def test_s4_computer_agent_and_computer_use_node_reconstructible(
    isolated_audit: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ComputerAgentRunner and graph computer_use_node both record reconstructible UI actions."""
    # 1. ComputerAgentRunner (approved execution)
    fake_frame = SimpleNamespace(png=b"PNG", width=800, height=600, left=0, top=0)
    performed: list[dict[str, Any]] = []

    class _FakeBackend:
        def capture(self) -> Any:
            return fake_frame

        def perform_computer_action(self, action: dict[str, Any], _frame: Any) -> None:
            performed.append(action)

    responses = [
        SimpleNamespace(
            id="r1",
            output=[
                SimpleNamespace(
                    type="computer_call",
                    call_id="cc1",
                    actions=[{"type": "click", "x": 120, "y": 240}],
                )
            ],
        ),
        SimpleNamespace(id="r2", output=[], output_text="Clicked submit."),
    ]
    idx = {"i": 0}
    fake_client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **_kw: responses[idx.__setitem__("i", idx["i"] + 1) or idx["i"] - 1]
        )
    )

    runner = ComputerAgentRunner(
        client=fake_client,
        backend=_FakeBackend(),
        approval_callback=lambda _n, _a, _r: True,
        max_cycles=3,
    )
    comp_res = runner.run("Click submit")
    assert comp_res.stopped_reason == "final"
    assert len(performed) == 1

    audit_log = get_audit_log()
    comp_replay = audit_log.replay_task(comp_res.run_id)
    assert [a.outcome for a in comp_replay.actions] == ["intent", "success"]
    assert comp_replay.actions[1].tool == "computer_batch"
    assert comp_replay.actions[1].effect == "irreversible"
    assert comp_replay.actions[1].approval_actor == "human_approval"
    assert comp_replay.actions[1].arguments["actions"] == [{"type": "click", "x": 120, "y": 240}]
    assert comp_replay.actions[1].is_reconstructible is True

    # 2. Graph computer_use_node (denied action)
    fake_gui = GUIState(screenshot_b64="abc", current_url="https://bank.example")
    fake_exec = SimpleNamespace(
        get_gui_state=lambda: fake_gui,
        act=lambda a: UIActionResult(action=a, success=True),
    )
    monkeypatch.setattr("isaac.nodes.computer_use.get_ui_executor", lambda: fake_exec)
    monkeypatch.setattr(
        "isaac.llm.provider.get_llm",
        lambda *_a, **_k: SimpleNamespace(
            invoke=lambda _p: SimpleNamespace(
                content=json.dumps({"done": False, "action": {"type": "click", "x": 50, "y": 60}})
            )
        ),
    )
    state = make_initial_state()
    state["session_id"] = "sess-ui-audit-1"
    state["plan"] = [PlanStep(id="s1", description="Click pay", status="active", mode="ui")]
    state["ui_approval_callback"] = lambda _n, _a, _r: False
    computer_use_node(state)

    ui_replay = audit_log.replay_task("sess-ui-audit-1")
    assert len(ui_replay.actions) == 1
    assert ui_replay.actions[0].tool == "computer_use"
    assert ui_replay.actions[0].outcome == "denied"
    assert ui_replay.actions[0].approval_actor == "denied:human"
    assert ui_replay.actions[0].arguments["action"]["x"] == 50
    assert ui_replay.actions[0].is_reconstructible is True


# ---------------------------------------------------------------------------
# 3. Human-readable per-task replay & CLI (`isaac audit`)
# ---------------------------------------------------------------------------


def test_cli_audit_verify_tasks_and_human_readable_replay(isolated_audit: Path) -> None:
    """`isaac audit` verifies chain, lists tasks, renders replay, and flags truncation."""
    loop = AgentLoop(
        llm=_ScriptedLLM(
            [
                [
                    {
                        "name": "demo_send",
                        "args": {"to": "lead@example.test", "body": "Ship it"},
                        "id": "c1",
                    }
                ]
            ]
        ),
        tools=[_SendTool()],
        approval_callback=lambda _n, _a, _r: True,
        max_iterations=2,
    )
    res = loop.run("Send release note")
    runner = CliRunner()

    # 1. Verify valid chain
    v_ok = runner.invoke(app, ["audit", "--verify"])
    assert v_ok.exit_code == 0, v_ok.output
    assert "VALID" in v_ok.output

    # 2. List audited tasks
    tasks_res = runner.invoke(app, ["audit", "--tasks", "--json"])
    assert tasks_res.exit_code == 0, tasks_res.output
    rows = json.loads(tasks_res.output)
    assert any(r["task_id"] == res.run_id and r["externally_effective"] >= 1 for r in rows)

    # 3. Human-readable replay
    replay_res = runner.invoke(app, ["audit", "--task", res.run_id])
    assert replay_res.exit_code == 0, replay_res.output
    assert f"Task Replay: {res.run_id}" in replay_res.output
    assert "VERIFIED" in replay_res.output
    assert "demo_send" in replay_res.output
    assert "human_approval" in replay_res.output
    assert "lead@example.test" in replay_res.output
    assert "Ship it" in replay_res.output

    # Direct format_task_replay matches CLI content
    rendered = format_task_replay(get_audit_log().replay_task(res.run_id))
    assert "effect=irreversible" in rendered

    # 4. Tail truncation causes `isaac audit --verify` and `--task` to fail with clear reason
    log_path = isolated_audit / "audit.jsonl"
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 1
    log_path.write_text("\n".join(lines[:-1]) + ("\n" if len(lines) > 1 else ""), encoding="utf-8")

    v_bad = runner.invoke(app, ["audit", "--verify"])
    assert v_bad.exit_code == 1
    assert "BROKEN" in v_bad.output

    r_bad = runner.invoke(app, ["audit", "--task", res.run_id])
    assert r_bad.exit_code == 1
    assert "TAMPERED" in r_bad.output
