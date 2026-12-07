"""Secrets broker (T09, #82): the model sees references, tools get the value.

Credentials stay inside the process that uses them. The model, prompts, logs, traces,
memory and the audit log only ever see a **reference** such as ``secret://github_token``.

* Credentials are resolved inside the tool, connector or provider that uses them (from
  settings, the environment or the keyring; :func:`get_secret` is the broker's resolver).
  No tool schema has a credential parameter, so the model can neither pass nor receive one.
* :func:`configured_secret_refs` tells a model-facing surface *which* credentials exist
  without revealing them.
* :func:`scrub` replaces every configured secret **value** with its reference, then applies
  the provider-pattern redaction in :mod:`isaac.security.redact`. Pattern matching alone
  misses plain passwords (SMTP, IMAP, CalDAV), Telegram bot tokens and hex API keys; value
  matching does not.
* :func:`install_log_scrubber` makes every log record pass through :func:`scrub`, including
  exception tracebacks (an HTTP error URL can carry a bot token).

Which settings are secrets is derived from the field names (``*_password``, ``*_token``,
``*_secret``, ``*api_key``), so a new credential setting is covered without a registry edit;
``tests/test_security/test_secrets_broker.py`` pins the list. Credentials for MCP servers
(``env`` entries with secret-like names and all ``headers`` in ``mcp.json``) and keyring-held
provider keys are secrets too.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import threading
from typing import Any

SECRET_REF_PREFIX = "secret://"
#: Shorter values are not scrubbed: replacing them everywhere would corrupt ordinary text.
MIN_SECRET_LENGTH = 6

_SECRET_FIELD_RE = re.compile(r"(?:^|_)(?:password|passwd|token|secret|api_key)$")
_SECRET_ENV_KEY_RE = re.compile(r"(?i)(token|secret|passw|api[_-]?key|auth|credential|private)")
_KEYRING_PROVIDERS = ("openai", "anthropic")

_state = threading.local()
_cache_lock = threading.Lock()
_cached_external: dict[str, str] | None = None


# ---------------------------------------------------------------------------
# Resolution (inside tools only)
# ---------------------------------------------------------------------------


@functools.cache
def _secret_fields() -> tuple[str, ...]:
    from isaac.config.settings import Settings

    return tuple(sorted(n for n in Settings.model_fields if _SECRET_FIELD_RE.search(n)))


def secret_field_names() -> list[str]:
    """Names of every credential setting, derived from the ``Settings`` model."""
    return list(_secret_fields())


def secret_ref(name: str) -> str:
    """The reference a model-facing surface uses instead of the value."""
    return f"{SECRET_REF_PREFIX}{name}"


def get_secret(name: str) -> str:
    """Resolve credential *name* for use inside a tool, connector or provider.

    Never pass the result to the model, a prompt, a log or a stored record.
    """
    if name not in secret_field_names():
        raise KeyError(f"unknown secret {name!r}")
    from isaac.config.settings import get_settings
    from isaac.security.credentials import is_usable_key

    value = str(getattr(get_settings(), name, "") or "").strip()
    if is_usable_key(value):
        return value
    provider = name.removesuffix("_api_key")
    if provider in _KEYRING_PROVIDERS:
        from isaac.security.credentials import get_credential

        return get_credential(provider)
    return ""


def configured_secret_refs() -> list[str]:
    """References (never values) for the credentials that are currently configured."""
    refs = []
    for name in secret_field_names():
        try:
            if get_secret(name):
                refs.append(secret_ref(name))
        except Exception:
            continue
    return refs


# ---------------------------------------------------------------------------
# Known values (for scrubbing)
# ---------------------------------------------------------------------------


def _usable(value: Any) -> str:
    from isaac.security.credentials import is_usable_key

    text = str(value or "").strip()
    return text if len(text) >= MIN_SECRET_LENGTH and is_usable_key(text) else ""


def _loaded_settings() -> Any:
    """The already-loaded settings, without loading them (no side effects, no recursion)."""
    try:
        from isaac.config import settings as settings_module

        cached = settings_module._settings
    except Exception:
        return None
    return cached[1] if cached else None


def _settings_and_env_values() -> dict[str, str]:
    """Cheap, always-fresh part: settings fields and their environment variables."""
    found: dict[str, str] = {}
    settings = _loaded_settings()
    for name in secret_field_names():
        candidates = [os.environ.get(f"ISAAC_{name.upper()}"), os.environ.get(name.upper())]
        if settings is not None:
            candidates.append(getattr(settings, name, ""))
        for candidate in candidates:
            value = _usable(candidate)
            if value:
                found.setdefault(value, name)
    return found


def _external_values() -> dict[str, str]:
    """Slower part, cached until :func:`refresh_known_secrets`: keyring and ``mcp.json``."""
    found: dict[str, str] = {}
    for provider in _KEYRING_PROVIDERS:
        try:
            import keyring

            from isaac.security.credentials import _profile_service

            value = _usable(keyring.get_password(_profile_service(), provider))
        except Exception:
            value = ""
        if value:
            found.setdefault(value, f"{provider}_api_key")
    settings = _loaded_settings()
    if settings is not None:
        for value, name in _mcp_config_values(settings.isaac_home / "mcp.json").items():
            found.setdefault(value, name)
    return found


def _mcp_config_values(path: Any) -> dict[str, str]:
    found: dict[str, str] = {}
    try:
        servers = json.loads(path.read_text(encoding="utf-8")).get("mcpServers", {})
    except Exception:
        return found
    if not isinstance(servers, dict):
        return found
    for server, config in servers.items():
        if not isinstance(config, dict):
            continue
        env_raw = config.get("env")
        env: dict[str, Any] = env_raw if isinstance(env_raw, dict) else {}
        for key, raw in env.items():
            if _SECRET_ENV_KEY_RE.search(str(key)):
                value = _usable(raw)
                if value:
                    found.setdefault(value, f"mcp.{server}.env.{key}")
        headers_raw = config.get("headers")
        headers: dict[str, Any] = headers_raw if isinstance(headers_raw, dict) else {}
        for key, raw in headers.items():
            text = str(raw or "")
            for candidate in (text, text.split(" ", 1)[-1]):
                value = _usable(candidate)
                if value:
                    found.setdefault(value, f"mcp.{server}.headers.{key}")
    return found


def refresh_known_secrets() -> None:
    """Re-read the cached sources (keyring, ``mcp.json``) on the next scrub."""
    global _cached_external
    with _cache_lock:
        _cached_external = None


def known_secret_values() -> list[tuple[str, str]]:
    """``(value, name)`` pairs, longest value first, for every configured secret."""
    global _cached_external
    if getattr(_state, "busy", False):
        return []  # Resolving secrets logged something; avoid recursion.
    _state.busy = True
    try:
        with _cache_lock:
            if _cached_external is None:
                _cached_external = _external_values()
            external = dict(_cached_external)
        merged = {**external, **_settings_and_env_values()}
    except Exception:
        merged = {}
    finally:
        _state.busy = False
    return sorted(merged.items(), key=lambda item: len(item[0]), reverse=True)


# ---------------------------------------------------------------------------
# Scrubbing
# ---------------------------------------------------------------------------


def scrub_values(text: str) -> str:
    """Replace every configured secret value in *text* with its reference."""
    if not text:
        return text
    for value, name in known_secret_values():
        if value in text:
            text = text.replace(value, f"[REDACTED:{secret_ref(name)}]")
    return text


def scrub(text: str) -> str:
    """Remove recognised credential patterns and configured secret values from *text*.

    Patterns run first: the ``[REDACTED:secret://name]`` marker would itself look like a
    ``secret: value`` assignment to the pattern pass.
    """
    from isaac.security.redact import redact_patterns

    return scrub_values(redact_patterns(text))


def scrub_obj(value: Any) -> Any:
    """:func:`scrub` every string inside nested dicts, lists and tuples."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {scrub_obj(k): scrub_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_obj(v) for v in value]
    if isinstance(value, tuple):
        return tuple(scrub_obj(v) for v in value)
    return value


def contains_known_secret(text: str) -> bool:
    """True when *text* contains a configured secret value."""
    return bool(text) and any(value in text for value, _ in known_secret_values())


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _scrub_record(record: logging.LogRecord) -> None:
    try:
        message = record.getMessage()
    except Exception:
        message = None
    if message is not None:
        clean = scrub(message)
        if clean != message:
            record.msg, record.args = clean, None
    if record.exc_info and not record.exc_text:
        text = logging.Formatter().formatException(record.exc_info)
        clean = scrub(text)
        if clean != text:
            record.exc_text = clean
    if record.stack_info:
        record.stack_info = scrub(record.stack_info)


def install_log_scrubber() -> None:
    """Scrub every log record at creation, for every logger and handler (idempotent)."""
    current = logging.getLogRecordFactory()
    if getattr(current, "_isaac_scrubs_secrets", False):
        return

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = current(*args, **kwargs)
        if not getattr(_state, "in_log", False):
            _state.in_log = True
            try:
                _scrub_record(record)
            except Exception:
                pass
            finally:
                _state.in_log = False
        return record

    factory._isaac_scrubs_secrets = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(factory)


__all__ = [
    "MIN_SECRET_LENGTH",
    "SECRET_REF_PREFIX",
    "configured_secret_refs",
    "contains_known_secret",
    "get_secret",
    "install_log_scrubber",
    "known_secret_values",
    "refresh_known_secrets",
    "scrub",
    "scrub_obj",
    "scrub_values",
    "secret_field_names",
    "secret_ref",
]
