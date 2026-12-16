"""Local graphical interface transport tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from isaac.agents.agent_loop import AgentRunResult
from isaac.interfaces import web_app as web_app_module
from isaac.interfaces.conversation_store import ConversationStore
from isaac.interfaces.web_app import create_app


class _FakeAgent:
    def run(self, prompt: str, context: str = "") -> AgentRunResult:
        assert prompt == "hello"
        assert context == ""
        return AgentRunResult(output="hello back", iterations=1, stopped_reason="final")


def _builder(**kwargs: Any) -> Any:
    assert kwargs["llm"] is _FAKE_LLM
    assert callable(kwargs["on_event"])
    assert callable(kwargs["browser_event_callback"])
    assert callable(kwargs["desktop_event_callback"])
    assert callable(kwargs["approval_callback"])
    assert callable(kwargs["should_stop"])
    return _FakeAgent()


_FAKE_LLM = object()


@pytest.fixture(autouse=True)
def _isolated_credentials(monkeypatch) -> None:
    monkeypatch.setattr(web_app_module, "credential_available", lambda provider: False)
    monkeypatch.setattr(web_app_module, "set_credential", lambda provider, value: None)


def _app(tmp_path, *, session_token: str = "test-session-token"):
    return create_app(
        agent_builder=_builder,
        conversation_store=ConversationStore(tmp_path / "conversations.sqlite3"),
        llm_builder=lambda *args, **kwargs: _FAKE_LLM,
        session_token=session_token,
    )


def _auth_headers(token: str = "test-session-token") -> dict[str, str]:
    return {
        "host": "127.0.0.1",
        "origin": "http://127.0.0.1",
        "x-isaac-token": token,
    }


def test_index_and_status_do_not_expose_secrets(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    index = client.get("/")
    status = client.get("/api/status", headers=_auth_headers())

    assert index.status_code == 200
    assert "Área do agente" in index.text
    assert status.status_code == 200
    assert set(status.json()) == {
        "name",
        "provider",
        "model",
        "version",
        "local_first",
        "profiles",
        "openai_configured",
        "anthropic_configured",
    }
    assert "api_key" not in status.text.lower()


def test_app_keeps_startup_profile_after_saved_switch(tmp_path, monkeypatch) -> None:
    from isaac.config import profiles
    from isaac.config.settings import clear_settings_cache

    monkeypatch.setenv("ISAAC_HOME", str(tmp_path))
    monkeypatch.delenv("ISAAC_PROFILE", raising=False)
    for name in ("research", "coding"):
        profiles.save_profile_overrides(name, {"agent_name": name})

    def configured(provider: str) -> bool:
        return provider == "openai" and profiles.get_active_profile() == "research"

    monkeypatch.setattr(web_app_module, "credential_available", configured)
    profiles.switch_profile("research")
    try:
        research = TestClient(_app(tmp_path))
        profiles.switch_profile("coding")
        coding = TestClient(_app(tmp_path))

        research_status = research.get("/api/status", headers=_auth_headers()).json()
        coding_status = coding.get("/api/status", headers=_auth_headers()).json()
        assert research_status["name"] == "research"
        assert research_status["openai_configured"] is True
        assert coding_status["name"] == "coding"
        assert coding_status["openai_configured"] is False
        assert profiles.get_active_profile() == "coding"
    finally:
        clear_settings_cache()


def test_agent_ui_uses_masculine_copy(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    index = client.get("/")
    app_js = client.get("/assets/app.js")

    assert "SEU ASSISTENTE PESSOAL" in index.text
    assert "SUA ASSISTENTE PESSOAL" not in index.text
    assert "Pronto para ajudar" in app_js.text
    assert "Pronta para ajudar" not in app_js.text


def test_websocket_rejects_non_loopback_host(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws", headers={"host": "evil.example"}) as websocket,
    ):
        websocket.receive_json()


def test_websocket_rejects_cross_origin(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/ws?token=test-session-token",
            headers={"host": "127.0.0.1", "origin": "http://evil.example"},
        ) as websocket,
    ):
        websocket.receive_json()


def test_websocket_rejects_missing_or_invalid_token_even_without_origin(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    with (
        pytest.raises(WebSocketDisconnect) as exc_missing,
        client.websocket_connect("/ws", headers={"host": "127.0.0.1"}) as websocket,
    ):
        websocket.receive_json()
    assert exc_missing.value.code == 1008

    with (
        pytest.raises(WebSocketDisconnect) as exc_wrong,
        client.websocket_connect(
            "/ws?token=wrong-token",
            headers={"host": "127.0.0.1", "origin": "http://127.0.0.1"},
        ) as websocket,
    ):
        websocket.receive_json()
    assert exc_wrong.value.code == 1008


def test_x_test_client_header_never_bypasses_csrf_or_auth(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    # Cross-origin POST with X-Test-Client must be rejected (403).
    cross = client.post(
        "/api/speak",
        json={"text": "hello"},
        headers={
            "host": "127.0.0.1",
            "origin": "http://evil.example",
            "x-test-client": "1",
        },
    )
    assert cross.status_code == 403

    # Missing Origin + X-Test-Client + no session token must be rejected (403).
    no_origin = client.post(
        "/api/speak",
        json={"text": "hello"},
        headers={"host": "127.0.0.1", "x-test-client": "1"},
    )
    assert no_origin.status_code == 403

    # Same-origin POST to /api/read-file without session token must be rejected (401).
    unauth_read = client.post(
        "/api/read-file",
        json={"path": str(tmp_path / "x.txt")},
        headers={
            "host": "127.0.0.1",
            "origin": "http://127.0.0.1",
            "x-test-client": "1",
        },
    )
    assert unauth_read.status_code == 401

    # Unauthenticated GET to desktop dashboard endpoints must be rejected (401).
    for path in (
        "/api/desktop/dashboard/config",
        "/api/desktop/dashboard/keys",
        "/api/desktop/dashboard/gateways",
        "/api/desktop/profile/list",
        "/api/desktop/cron/list",
        "/api/reminders",
    ):
        resp = client.get(path, headers={"x-test-client": "1"})
        assert resp.status_code == 401, f"{path} returned {resp.status_code}"


def test_index_only_emits_token_when_bootstrapped(tmp_path) -> None:
    client = TestClient(_app(tmp_path, session_token="secret-ui-tok"))

    unauth = client.get("/")
    assert unauth.status_code == 200
    assert "secret-ui-tok" not in unauth.text

    authed = client.get("/?token=secret-ui-tok")
    assert authed.status_code == 200
    assert 'name="isaac-session-token" content="secret-ui-tok"' in authed.text


def test_bootstrap_redirect_sets_httponly_strict_cookie(tmp_path) -> None:
    client = TestClient(_app(tmp_path, session_token="secret-ui-tok"))

    # Bootstrap via query token should return 302 redirect to / with Set-Cookie
    response = client.get("/?token=secret-ui-tok", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/"

    cookie = response.headers.get("set-cookie", "")
    assert "isaac_session=secret-ui-tok" in cookie
    assert "HttpOnly" in cookie
    assert "samesite=strict" in cookie.lower()
    assert "Path=/" in cookie


def test_importing_web_app_has_no_module_level_app_side_effect() -> None:
    assert not hasattr(web_app_module, "app")


def test_speak_endpoint_returns_wav(tmp_path, monkeypatch) -> None:
    class _FakeTTS:
        def synthesize(self, text: str, out_path: Path | None = None) -> Path:
            assert out_path is not None
            out_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            return out_path

    monkeypatch.setattr("isaac.multimodal.voice.tts.TextToSpeech", _FakeTTS)
    client = TestClient(_app(tmp_path))

    response = client.post("/api/speak", json={"text": "hello"}, headers=_auth_headers())

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF")


def test_speak_endpoint_respects_voice_disabled(tmp_path, monkeypatch) -> None:
    from isaac.config.settings import get_settings

    monkeypatch.setattr(get_settings(), "voice_enabled", False)
    client = TestClient(_app(tmp_path))

    response = client.post("/api/speak", json={"text": "hello"}, headers=_auth_headers())

    assert response.status_code == 503
    assert "disabled" in response.json()["detail"]


def test_websocket_runs_agent_and_streams_completion(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    with client.websocket_connect("/ws", headers=_auth_headers()) as websocket:
        assert websocket.receive_json()["type"] == "connected"
        assert websocket.receive_json()["type"] == "conversation_list"
        assert websocket.receive_json()["type"] == "history_loaded"
        websocket.send_json({"action": "run", "message": "hello"})
        events = []
        while not events or events[-1]["type"] != "run_complete":
            events.append(websocket.receive_json())

    started = next(event for event in events if event["type"] == "run_started")
    completed = events[-1]
    assert started == {"type": "run_started", "data": {"message": "hello"}}
    assert completed["type"] == "run_complete"
    assert completed["data"]["output"] == "hello back"
    assert completed["data"]["completed"] is True
    assert completed["data"]["success"] is True


def test_websocket_configures_model_without_exposing_credentials(tmp_path) -> None:
    client = TestClient(_app(tmp_path))

    with client.websocket_connect("/ws", headers=_auth_headers()) as websocket:
        for _ in range(3):
            websocket.receive_json()
        websocket.send_json(
            {
                "action": "configure",
                "provider": "openai",
                "model": "gpt-5.6-sol",
                "reasoning_effort": "high",
            }
        )
        configured = websocket.receive_json()

    assert configured == {
        "type": "configured",
        "data": {
            "provider": "openai",
            "model": "gpt-5.6-sol",
            "reasoning_effort": "high",
            "credential_configured": False,
        },
    }


def test_websocket_persists_completed_conversation(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.sqlite3")
    client = TestClient(
        create_app(
            agent_builder=_builder,
            conversation_store=store,
            llm_builder=lambda *args, **kwargs: _FAKE_LLM,
            session_token="test-session-token",
        )
    )

    with client.websocket_connect("/ws", headers=_auth_headers()) as websocket:
        websocket.receive_json()
        listed = websocket.receive_json()
        websocket.receive_json()
        conversation_id = listed["data"]["active_id"]
        websocket.send_json({"action": "run", "message": "hello"})
        while websocket.receive_json()["type"] != "run_complete":
            pass

    assert store.load(conversation_id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hello back"},
    ]


def test_computer_mode_uses_first_party_runner(tmp_path) -> None:
    created: list[dict[str, Any]] = []

    class _Runner:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

        def run(self, prompt: str, context: str = "") -> AgentRunResult:
            assert prompt == "use the desktop"
            return AgentRunResult(output="desktop done", iterations=2, stopped_reason="final")

    client = TestClient(
        create_app(
            agent_builder=_builder,
            computer_runner_builder=cast(Any, _Runner),
            conversation_store=ConversationStore(tmp_path / "conversations.sqlite3"),
            llm_builder=lambda *args, **kwargs: _FAKE_LLM,
            session_token="test-session-token",
        )
    )

    with client.websocket_connect("/ws", headers=_auth_headers()) as websocket:
        for _ in range(3):
            websocket.receive_json()
        websocket.send_json(
            {
                "action": "configure",
                "provider": "openai",
                "model": "gpt-5.6-sol",
                "reasoning_effort": "high",
            }
        )
        websocket.receive_json()
        websocket.send_json({"action": "run", "mode": "computer", "message": "use the desktop"})
        completed = None
        while completed is None or completed["type"] != "run_complete":
            completed = websocket.receive_json()

    assert completed["data"]["output"] == "desktop done"
    assert created[0]["model"] == "gpt-5.6-sol"
    assert created[0]["reasoning_effort"] == "high"
