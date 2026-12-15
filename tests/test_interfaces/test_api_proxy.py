from types import SimpleNamespace

import httpx
import pytest

from isaac.agents.agent_loop import AgentRunResult
from isaac.config.settings import get_settings
from isaac.interfaces import api_proxy

BASE_URL = "http://test/v1"
API_KEY = "test-key"


@pytest.fixture(autouse=True)
def mock_agent(monkeypatch):
    async def arun(*args, **kwargs):
        return AgentRunResult(output="Stubbed response", iterations=1)

    monkeypatch.setattr(api_proxy, "build_default_agent", lambda: SimpleNamespace(arun=arun))
    monkeypatch.setattr(get_settings(), "api_key", API_KEY)


@pytest.fixture
def client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api_proxy.app), base_url="http://test"
    )


@pytest.mark.asyncio
async def test_api_auth_failure(client):
    async with client:
        resp = await client.post(
            f"{BASE_URL}/chat/completions",
            json={"model": "isaac-strong", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert resp.status_code == 403


def test_messages_flatten_content_parts_and_preserve_context() -> None:
    task, context = api_proxy.openai_messages_to_task(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": [{"type": "text", "text": "First"}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Second"}]},
        ]
    )

    assert task == "Second"
    assert "System: Be brief." in context
    assert "Assistant: Earlier answer" in context
    assert "User: First" in context


@pytest.mark.asyncio
async def test_api_fails_closed_without_server_key(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "api_key", "")
    async with client:
        resp = await client.get(f"{BASE_URL}/models", headers={"Authorization": "Bearer any-value"})
        assert resp.status_code == 503


@pytest.mark.asyncio
async def test_api_auth_success(client):
    async with client:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        resp = await client.get(f"{BASE_URL}/models", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert any(m["id"] == "isaac-strong" for m in data["data"])


@pytest.mark.asyncio
async def test_chat_completion(client):
    async with client:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        payload = {
            "model": "isaac-strong",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "stream": False,
        }
        resp = await client.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert "choices" in data
        assert data["choices"][0]["message"]["content"] is not None
        assert data["usage"]["usage_source"] == "unavailable"
        assert data["usage"]["prompt_tokens"] is None
        assert data["usage"]["completion_tokens"] is None


@pytest.mark.asyncio
async def test_chat_completion_reports_real_provider_usage_and_activates_egress_guard(
    client, monkeypatch
):
    egress_calls: list[bool] = []
    monkeypatch.setattr(
        api_proxy,
        "activate_runtime_egress_guard",
        lambda: egress_calls.append(True),
    )

    async def arun(*args, **kwargs):
        return AgentRunResult(
            output="Real usage reply",
            iterations=1,
            prompt_tokens=42,
            completion_tokens=17,
        )

    monkeypatch.setattr(api_proxy, "build_default_agent", lambda **kw: SimpleNamespace(arun=arun))

    async with client:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        payload = {
            "model": "isaac-strong",
            "messages": [{"role": "user", "content": "Count tokens"}],
            "stream": False,
        }
        resp = await client.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["usage"] == {
            "prompt_tokens": 42,
            "completion_tokens": 17,
            "total_tokens": 59,
            "usage_source": "provider",
        }
        assert egress_calls == [True]


@pytest.mark.asyncio
async def test_chat_completion_streams_live_on_event_chunks(client, monkeypatch):
    def fake_build(on_event=None):
        async def arun(*args, **kwargs):
            if on_event is not None:
                on_event("stream_chunk", {"text": "Hello "})
                on_event("stream_chunk", {"text": "world!"})
            return AgentRunResult(output="Hello world!", iterations=1)

        return SimpleNamespace(arun=arun)

    monkeypatch.setattr(api_proxy, "build_default_agent", fake_build)

    async with client:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        payload = {
            "model": "isaac-strong",
            "messages": [{"role": "user", "content": "Say hello"}],
            "stream": True,
        }
        async with client.stream(
            "POST", f"{BASE_URL}/chat/completions", json=payload, headers=headers
        ) as response:
            assert response.status_code == 200
            deltas: list[str] = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    body = line[6:]
                    if body == "[DONE]":
                        break
                    chunk = __import__("json").loads(body)
                    text = chunk["choices"][0]["delta"].get("content")
                    if text:
                        deltas.append(text)
            assert deltas == ["Hello ", "world!"]


@pytest.mark.asyncio
async def test_chat_completion_streaming(client):
    async with client:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        payload = {
            "model": "isaac-strong",
            "messages": [{"role": "user", "content": "Write a short poem about AI."}],
            "stream": True,
        }
        async with client.stream(
            "POST", f"{BASE_URL}/chat/completions", json=payload, headers=headers
        ) as response:
            assert response.status_code == 200
            full_content = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    content = line[6:]
                    if content == "[DONE]":
                        break
                    try:
                        chunk = __import__("json").loads(content)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        full_content.append(delta)
                    except (KeyError, TypeError, ValueError):
                        pass
            assert "".join(full_content).strip() != ""
