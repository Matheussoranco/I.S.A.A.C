
from __future__ import annotations

from pathlib import Path

DENIED_DIR_NAMES = frozenset(
    {
        ".ssh",
        ".aws",
        ".azure",
        ".gcloud",
        ".gnupg",
        ".kube",
        ".docker",
        ".password-store",
        ".mozilla",
        ".thunderbird",
        "chrome",
        "google-chrome",
        "chromium",
        "microsoft-edge",
        "edge",
        "brave-browser",
        "opera stable",
    }
)

DENIED_FILE_NAMES = frozenset(
    {
        ".netrc",
        "_netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        "credentials.json",
        "id_rsa",
        "id_ecdsa",
        "id_ed25519",
        "id_dsa",
    }
)

DENIED_SUFFIXES = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx"})

DENIED_PROC_FILES = frozenset({"environ", "cmdline"})


def is_sensitive_path(path: Path) -> bool:
    resolved_parts = tuple(part.lower().rstrip(" .") for part in path.parts)
    if any(":" in part for part in path.parts if part != path.anchor):
        return True
    if any(part in DENIED_DIR_NAMES for part in resolved_parts[:-1]):
        return True
    name = path.name.lower().rstrip(" .")
    if len(resolved_parts) > 1 and resolved_parts[1] == "proc" and name in DENIED_PROC_FILES:
        return True
    return (
        name in DENIED_DIR_NAMES
        or name in DENIED_FILE_NAMES
        or name.startswith(".env")
        or path.suffix.lower() in DENIED_SUFFIXES
    )
