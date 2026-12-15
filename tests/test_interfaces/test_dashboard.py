"""Tests for Dashboard Management UI backend.
Verifies config updates and memory retrieval endpoints.
"""

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from isaac.interfaces.desktop_api import router

app = FastAPI()
app.state.session_token = "dashboard-test-token"
app.include_router(router)
client = TestClient(app, headers={"X-Isaac-Token": "dashboard-test-token"})


def test_dashboard_rejects_unauthenticated_requests():
    unauth = TestClient(app)
    assert unauth.get("/api/desktop/dashboard/config").status_code == 401
    assert unauth.get("/api/desktop/dashboard/keys").status_code == 401
    assert unauth.get("/api/desktop/dashboard/memory/search?query=test").status_code == 401
    assert unauth.get("/api/desktop/dashboard/sessions/search?query=test").status_code == 401
    post_resp = unauth.post(
        "/api/desktop/dashboard/keys",
        json={"provider": "openai", "value": "x"},
    )
    assert post_resp.status_code == 401


def test_config_get_post():
    with (
        patch("isaac.interfaces.dashboard.config_editor.get_config_content") as mock_get,
        patch("isaac.interfaces.dashboard.config_editor.update_config") as mock_set,
    ):
        mock_get.return_value = {"llm": {"model": "gpt-4"}}
        resp = client.get("/api/desktop/dashboard/config?profile=test")
        assert resp.status_code == 200
        assert resp.json() == {"llm": {"model": "gpt-4"}}

        payload = {"llm": {"model": "claude-3"}}
        mock_set.return_value = {"ok": True, "profile": "test"}
        resp = client.post("/api/desktop/dashboard/config?profile=test", json=payload)
        assert resp.status_code == 200
        assert resp.json()["ok"] is True


def test_dashboard_config_rejects_credentials_and_preserves_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("ISAAC_HOME", str(tmp_path))
    url = "/api/desktop/dashboard/config?profile=work"
    config = {"llm": {"model_name": "local-model"}}
    assert client.post(url, json=config).status_code == 200

    credential = "test-credential-not-for-yaml"
    response = client.post(url, json={"email_password": credential})

    assert response.status_code == 400
    assert ".env" in response.text
    assert credential not in response.text
    assert client.get(url).json() == config


def test_dashboard_config_does_not_return_legacy_yaml_credentials(monkeypatch, tmp_path):
    from isaac.config.profiles import profile_config_path

    monkeypatch.setenv("ISAAC_HOME", str(tmp_path))
    credential = "test-credential-already-in-yaml"
    profile_config_path("work").write_text(f"api_key: {credential}\n", encoding="utf-8")

    response = client.get("/api/desktop/dashboard/config?profile=work")

    assert response.status_code == 400
    assert credential not in response.text


def test_memory_search_endpoint():
    with patch("isaac.interfaces.dashboard.memory_browser.search_memory") as mock_search:
        mock_search.return_value = {
            "episodic": "Recent experience...",
            "semantic": [{"subject": "Isaac", "predicate": "is", "object": "Agent"}],
            "procedural": ["skill_a"],
            "combined": "Context string",
        }
        resp = client.get("/api/desktop/dashboard/memory/search?query=Who is Isaac?")
        assert resp.status_code == 200
        data = resp.json()
        assert "episodic" in data
        assert data["combined"] == "Context string"


def test_api_keys_management():
    with (
        patch("isaac.interfaces.dashboard.api_keys.list_keys") as mock_list,
        patch("isaac.interfaces.dashboard.api_keys.set_key") as mock_set,
    ):
        mock_list.return_value = {"openai": True, "anthropic": False}
        resp = client.get("/api/desktop/dashboard/keys")
        assert resp.status_code == 200
        assert resp.json()["openai"] is True

        mock_set.return_value = {"ok": True, "provider": "anthropic"}
        resp = client.post(
            "/api/desktop/dashboard/keys", json={"provider": "anthropic", "value": "sk-..."}
        )
        assert resp.status_code == 200
        assert resp.json()["ok"] is True


def test_gateway_status_reports_unconfigured_gateway(monkeypatch):
    monkeypatch.setenv("ISAAC_GATEWAYS", "discord")
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)

    resp = client.get("/api/desktop/dashboard/gateways")

    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] == []
    assert data["count"] == 0
    assert data["gateways"][0]["configured"] is False
    assert "DISCORD_BOT_TOKEN" in data["gateways"][0]["error"]


def test_session_search_uses_runtime_conversation_store(monkeypatch):
    from isaac.config.settings import get_settings
    from isaac.interfaces.conversation_store import ConversationStore
    from isaac.interfaces.dashboard import session_search

    path = get_settings().isaac_home / "ui" / "conversations.sqlite3"
    store = ConversationStore(path)
    conversation_id = store.create("Busca")
    store.add(conversation_id, "user", "conteúdo pesquisável")

    results = session_search.search_sessions("pesquisável")

    assert [row["id"] for row in results] == [conversation_id]
