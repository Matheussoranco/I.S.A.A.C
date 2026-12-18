
from __future__ import annotations

from fastapi import HTTPException

from isaac.security import credentials


def list_keys() -> dict[str, bool]:
    providers = ["openai", "anthropic"]
    return {p: credentials.credential_available(p) for p in providers}


def set_key(provider: str, value: str) -> dict:
    try:
        credentials.set_credential(provider, value)
        return {"ok": True, "provider": provider}
    except Exception as e:
        raise HTTPException(500, str(e)) from e
