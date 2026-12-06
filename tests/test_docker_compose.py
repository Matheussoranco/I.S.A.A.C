"""Settings in ``.env`` must reach the Docker Compose service."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _compose_available() -> bool:
    docker = shutil.which("docker")
    return (
        bool(docker)
        and not subprocess.run([str(docker), "compose", "version"], capture_output=True).returncode
    )


@pytest.mark.skipif(not _compose_available(), reason="needs docker compose")
@pytest.mark.parametrize(
    ("dotenv", "expected"),
    [
        (
            "ISAAC_OLLAMA_BASE_URL=http://localhost:11434\n",
            ("ollama", "nemotron-3-nano:4b", "http://ollama:11434"),
        ),
        (
            "ISAAC_LLM_PROVIDER=llamacpp\nISAAC_MODEL_NAME=qwen3.6\n"
            "ISAAC_DOCKER_OLLAMA_URL=http://host.docker.internal:11434\n",
            ("llamacpp", "qwen3.6", "http://host.docker.internal:11434"),
        ),
    ],
)
def test_env_file_overrides_compose_defaults(
    tmp_path: Path, dotenv: str, expected: tuple[str, str, str]
) -> None:
    shutil.copy(ROOT / "docker-compose.yml", tmp_path)
    (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if not k.startswith("ISAAC_")},
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    env = json.loads(result.stdout)["services"]["isaac"]["environment"]
    assert (
        env["ISAAC_LLM_PROVIDER"],
        env["ISAAC_MODEL_NAME"],
        env["ISAAC_OLLAMA_BASE_URL"],
    ) == expected
