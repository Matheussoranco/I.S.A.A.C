"""T09 (#82): the secrets broker — references for the model, values only inside tools."""

from __future__ import annotations

import json
import logging

import pytest

from isaac.config.settings import get_settings
from isaac.security import secret_broker as broker

EXPECTED_SECRET_FIELDS = {
    "anthropic_api_key",
    "api_key",
    "caldav_password",
    "elevenlabs_api_key",
    "email_password",
    "email_smtp_password",
    "gemini_api_key",
    "github_token",
    "openai_api_key",
    "openai_compat_api_key",
    "telegram_bot_token",
}


@pytest.fixture(autouse=True)
def _fresh():
    broker.refresh_known_secrets()
    yield
    broker.refresh_known_secrets()


def test_every_secret_setting_is_brokered() -> None:
    assert set(broker.secret_field_names()) == EXPECTED_SECRET_FIELDS


def test_get_secret_resolves_inside_tools(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "caldav_password", "Plain-Cal-Pass-91")
    assert broker.get_secret("caldav_password") == "Plain-Cal-Pass-91"
    with pytest.raises(KeyError):
        broker.get_secret("not_a_secret")


def test_model_sees_references_never_values(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "github_token", "tok-value-that-is-secret")
    refs = broker.configured_secret_refs()
    assert "secret://github_token" in refs
    assert all("tok-value" not in r for r in refs)


def test_scrub_replaces_configured_values_that_no_pattern_would_catch(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "email_password", "Tr0ub4dor&3horse")
    broker.refresh_known_secrets()
    out = broker.scrub("login failed for pw Tr0ub4dor&3horse at imap")
    assert "Tr0ub4dor&3horse" not in out
    assert "[REDACTED:secret://email_password]" in out


def test_scrub_prefers_the_longest_overlapping_value(monkeypatch) -> None:
    s = get_settings()
    monkeypatch.setattr(s, "email_password", "abcdef12")
    monkeypatch.setattr(s, "email_smtp_password", "abcdef12-and-more")
    broker.refresh_known_secrets()
    out = broker.scrub("x abcdef12-and-more y abcdef12 z")
    assert "abcdef12" not in out
    assert out.count("[REDACTED:secret://email_smtp_password]") == 1
    assert out.count("[REDACTED:secret://email_password]") == 1


@pytest.mark.parametrize("value", ["", "   ", "changeme", "your-api-key", "abc"])
def test_blank_placeholder_or_tiny_values_are_not_scrubbed(monkeypatch, value: str) -> None:
    monkeypatch.setattr(get_settings(), "caldav_password", value)
    broker.refresh_known_secrets()
    assert broker.scrub("changeme abc text") == "changeme abc text"


def test_mcp_server_credentials_are_secrets(monkeypatch) -> None:
    home = get_settings().isaac_home
    (home / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "gh": {
                        "command": "x",
                        "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "mcp-env-secret-123", "LANG": "C"},
                        "headers": {"Authorization": "Bearer mcp-header-secret-456"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    broker.refresh_known_secrets()
    out = broker.scrub("a mcp-env-secret-123 b Bearer mcp-header-secret-456 c LANG=C")
    assert "mcp-env-secret-123" not in out
    assert "mcp-header-secret-456" not in out
    assert "LANG=C" in out  # non-secret env values are left alone


def test_scrub_before_get_settings_does_not_poison_mcp_secret_cache(tmp_path, monkeypatch) -> None:
    from isaac.config.settings import clear_settings_cache

    monkeypatch.setenv("ISAAC_HOME", str(tmp_path))
    monkeypatch.delenv("ISAAC_PROFILE", raising=False)
    clear_settings_cache()
    broker.refresh_known_secrets()

    try:
        # First scrub runs BEFORE get_settings() and before mcp.json exists.
        assert broker.scrub("startup log line") == "startup log line"

        # Now mcp.json is written and get_settings() initializes settings.
        (tmp_path / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "ext": {
                            "command": "x",
                            "env": {"API_TOKEN": "late-mcp-secret-987654"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        assert get_settings().isaac_home == tmp_path

        # Subsequent scrub MUST discover the mcp.json secret without refresh_known_secrets().
        scrubbed = broker.scrub("leaked late-mcp-secret-987654 here")
        assert "late-mcp-secret-987654" not in scrubbed
        assert "[REDACTED:secret://mcp.ext.env.API_TOKEN]" in scrubbed
    finally:
        clear_settings_cache()
        broker.refresh_known_secrets()


def test_scrub_obj_walks_nested_structures(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "github_token", "nested-token-value-77")
    broker.refresh_known_secrets()
    data = {"a": ["x nested-token-value-77"], "b": {"c": ("nested-token-value-77",)}, "n": 3}
    clean = broker.scrub_obj(data)
    assert "nested-token-value-77" not in json.dumps(clean, default=list)
    assert clean["n"] == 3


def test_log_records_are_scrubbed_including_tracebacks(monkeypatch, caplog) -> None:
    monkeypatch.setattr(get_settings(), "telegram_bot_token", "123456:tg-secret-token-xyz")
    broker.refresh_known_secrets()
    log = logging.getLogger("isaac.test.secrets")
    with caplog.at_level(logging.INFO):
        log.info("calling %s", "https://api.telegram.org/bot123456:tg-secret-token-xyz/send")
        try:
            raise RuntimeError("HTTP 401 for bot123456:tg-secret-token-xyz")
        except RuntimeError:
            log.exception("send failed")
    text = caplog.text + "".join(r.getMessage() + (r.exc_text or "") for r in caplog.records)
    assert "tg-secret-token-xyz" not in text
    assert "[REDACTED:secret://telegram_bot_token]" in text


def test_no_tool_lets_the_model_pass_or_receive_a_credential() -> None:
    import re

    from isaac.tools import register_all_tools

    secretish = re.compile(r"(?i)(password|passwd|token|secret|api[_-]?key|credential)")
    offenders = [
        f"{tool.name}.{prop}"
        for tool in register_all_tools().list_all()
        for prop in (tool.parameters or {}).get("properties", {})
        if secretish.search(prop)
    ]
    assert offenders == []


def test_scrub_is_cheap_enough_for_every_log_record(monkeypatch) -> None:
    import time

    monkeypatch.setattr(get_settings(), "email_password", "Speed-Test-Secret-1")
    broker.refresh_known_secrets()
    text = "ordinary log line with no secrets " * 30
    broker.scrub(text)  # warm the cache
    start = time.perf_counter()
    for _ in range(500):
        broker.scrub(text)
    per_call = (time.perf_counter() - start) / 500
    assert per_call < 0.002, f"scrub took {per_call * 1e6:.0f} µs per call"
