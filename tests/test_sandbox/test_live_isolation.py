"""Run code in the real sandbox image and check the isolation the README documents.

The other sandbox tests mock Docker, so they cannot tell whether the image starts.
Skipped when Docker or the sandbox image is not available.
"""

from __future__ import annotations

import json

import pytest

from isaac.sandbox.executor import CodeExecutor


@pytest.fixture(scope="module")
def sandbox_image() -> str:
    docker = pytest.importorskip("docker")
    from isaac.config.settings import get_settings

    image = get_settings().sandbox.image
    try:
        client = docker.from_env()
        client.ping()
    except Exception as exc:
        pytest.skip(f"Docker is not available: {exc}")
    try:
        client.images.get(image)
    except docker.errors.ImageNotFound:
        pytest.skip(f"{image} is not built: docker build -t {image} sandbox_image/")
    finally:
        client.close()
    return image


def _run(image: str, code: str) -> str:
    executor = CodeExecutor(image=image)
    try:
        result = executor.execute(code)
    finally:
        executor.close()
    assert result.exit_code == 0, result.stderr
    return result.stdout.strip()


def test_runs_code(sandbox_image: str) -> None:
    assert _run(sandbox_image, "print(6 * 7)") == "42"


def test_documented_isolation(sandbox_image: str) -> None:
    out = _run(
        sandbox_image,
        """
import json
status = dict(l.split(":", 1) for l in open("/proc/self/status").read().splitlines() if ":" in l)
try:
    open("/etc/isaac_probe", "w")
    rootfs = "writable"
except OSError:
    rootfs = "read-only"
print(json.dumps({
    "uid": status["Uid"].split()[0],
    "capabilities": int(status["CapEff"], 16),
    "seccomp": status["Seccomp"].strip(),
    "rootfs": rootfs,
    "interfaces": [l.split(":")[0].strip() for l in open("/proc/net/dev").readlines()[2:]],
    "memory": open("/sys/fs/cgroup/memory.max").read().strip(),
    "pids": open("/sys/fs/cgroup/pids.max").read().strip(),
}))
""",
    )
    seen = json.loads(out)
    # Some kernels list inactive tunnel devices in every network namespace.
    assert not [i for i in seen.pop("interfaces") if i.startswith(("eth", "en", "wlan"))]
    assert seen == {
        "uid": "65534",
        "capabilities": 0,
        "seccomp": "2",
        "rootfs": "read-only",
        "memory": str(256 * 1024 * 1024),
        "pids": "64",
    }
