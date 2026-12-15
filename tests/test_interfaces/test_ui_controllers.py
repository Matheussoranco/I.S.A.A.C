import sys
from unittest.mock import MagicMock

import pytest

sys.modules["playwright"] = MagicMock()
sys.modules["playwright.async_api"] = MagicMock()

from fastapi.testclient import TestClient  # noqa: E402

from isaac.interfaces.web_app import create_app  # noqa: E402


@pytest.fixture
def client():
    app = create_app(session_token="ui-test-token")
    with TestClient(app, base_url="http://127.0.0.1") as c:
        c.headers.update(
            {
                "origin": "http://127.0.0.1",
                "x-isaac-token": "ui-test-token",
            }
        )
        yield c


def test_profile_list(client):
    response = client.get("/api/desktop/profile/list")
    assert response.status_code == 200
    data = response.json()
    assert "profiles" in data
    assert isinstance(data["profiles"], list)


def test_profile_switch(client, tmp_path, monkeypatch):
    monkeypatch.setenv("ISAAC_HOME", str(tmp_path))
    monkeypatch.setenv("ISAAC_PROFILE", "default")
    (tmp_path / "profiles" / "work").mkdir(parents=True)

    response = client.post("/api/desktop/profile/switch", json={"profile_id": "work"})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "active_profile": "work", "restart_required": True}
    assert (tmp_path / "active_profile").read_text(encoding="utf-8").strip() == "work"
    import os

    assert os.environ["ISAAC_PROFILE"] == "default"


def test_cron_list(client):
    response = client.get("/api/desktop/cron/list")
    assert response.status_code == 200
    data = response.json()
    assert "ok" in data


def test_skills_list(client):
    response = client.get("/api/desktop/skills/list")
    assert response.status_code == 200
    data = response.json()
    assert "ok" in data


def test_palette_search(client, tmp_path, monkeypatch):
    from isaac.config.settings import clear_settings_cache
    from isaac.interfaces.conversation_store import ConversationStore

    monkeypatch.setenv("ISAAC_HOME", str(tmp_path))
    clear_settings_cache()
    try:
        store = ConversationStore(tmp_path / "ui" / "conversations.sqlite3")
        conv_id = store.create("Deploy notes")
        store.add(conv_id, "user", "investigate palette history search")

        cmd_resp = client.get("/api/desktop/palette/search?q=doctor")
        assert cmd_resp.status_code == 200
        cmd_results = cmd_resp.json()["results"]
        assert any(r["type"] == "cmd" and r["cmd"] == "doctor" for r in cmd_results)
        assert all("Yesterday" not in r["label"] for r in cmd_results)

        hist_resp = client.get("/api/desktop/palette/search?q=palette history")
        assert hist_resp.status_code == 200
        hist_results = hist_resp.json()["results"]
        assert any(r["type"] == "history" and r["conversation_id"] == conv_id for r in hist_results)
        assert all("Yesterday" not in r["label"] for r in hist_results)
    finally:
        clear_settings_cache()


def test_command_run_uses_isolated_subprocess_not_clirunner(client, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    captured: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="ok-from-subprocess\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    resp = client.post("/api/desktop/command/run", json={"command": "doctor --json"})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "result": "ok-from-subprocess\n"}
    argv = captured["argv"]
    assert isinstance(argv, list)
    assert argv[1:] == ["-m", "isaac", "doctor", "--json"]
