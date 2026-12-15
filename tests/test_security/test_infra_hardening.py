"""Regression checks for container and deployment hardening (P0.4)."""

from __future__ import annotations

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_dockerfile_runs_as_non_root_user() -> None:
    dockerfile = (_REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    user_lines = [
        line.strip() for line in dockerfile.splitlines() if line.strip().upper().startswith("USER ")
    ]
    assert user_lines, "Dockerfile must set a non-root USER directive"
    final_user = user_lines[-1].split(None, 1)[1].strip()
    assert final_user not in {"root", "0", "0:0"}


def test_default_docker_compose_does_not_mount_docker_sock() -> None:
    compose = yaml.safe_load((_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose.get("services", {})
    for name, svc in services.items():
        volumes = svc.get("volumes") or []
        for volume in volumes:
            assert "docker.sock" not in str(volume), (
                f"Default service {name!r} must not mount docker.sock directly"
            )
        env = svc.get("environment") or []
        for entry in env:
            assert "unix:///var/run/docker.sock" not in str(entry), (
                f"Default service {name!r} must not point DOCKER_HOST at raw docker.sock"
            )


def test_sandbox_compose_override_uses_restricted_proxy() -> None:
    override = yaml.safe_load(
        (_REPO_ROOT / "docker-compose.sandbox.yml").read_text(encoding="utf-8")
    )
    services = override.get("services", {})
    assert "docker-socket-proxy" in services
    isaac_volumes = services.get("isaac", {}).get("volumes") or []
    assert all("docker.sock" not in str(v) for v in isaac_volumes)


def test_ci_pip_audit_does_not_swallow_failures() -> None:
    ci = (_REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for line in ci.splitlines():
        if "pip-audit " in line:
            assert "|| true" not in line, "pip-audit must not ignore vulnerabilities with || true"


def test_nightly_eval_runs_personal_agent_and_security_suites() -> None:
    nightly = (_REPO_ROOT / ".github" / "workflows" / "nightly-eval.yml").read_text(
        encoding="utf-8"
    )
    assert "ARC_MIN_SOLVED" not in nightly
    assert "tests/test_security/" in nightly
    assert "tests/test_eval/" in nightly
