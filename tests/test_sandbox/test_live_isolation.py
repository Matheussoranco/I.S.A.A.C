"""Run code in the real sandbox image and check the isolation the README documents.

The other sandbox tests mock Docker, so they cannot tell whether the image starts.
Skipped when Docker or the sandbox image is not available.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from isaac.sandbox.executor import CodeExecutor
from isaac.sandbox.security import default_policy

MEMORY_BYTES = 256 * 1024 * 1024
PIDS = 64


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
    # Fixed limits, so the result does not depend on the user's settings.
    policy = replace(
        default_policy(), memory_limit="256m", cpu_limit=1.0, pids_limit=PIDS, network_mode="none"
    )
    executor = CodeExecutor(image=image, policy=policy)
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
# The mount's own flag: a failed write would also happen for lack of permission.
mounts = [l.split() for l in open("/proc/self/mounts")]
root_options = [m[3].split(",") for m in mounts if m[1] == "/"][-1]
print(json.dumps({
    "uid": status["Uid"].split()[0],
    "capabilities": int(status["CapEff"], 16),
    "seccomp": status["Seccomp"].strip(),
    "read_only_root": "ro" in root_options,
    "network": [l.split(":")[0].strip() for l in open("/proc/net/dev").readlines()[2:]],
}))
""",
    )
    seen = json.loads(out)
    # Some kernels list inactive tunnel devices in every network namespace.
    assert not [i for i in seen.pop("network") if i.startswith(("eth", "en", "wlan"))]
    assert seen == {"uid": "65534", "capabilities": 0, "seccomp": "2", "read_only_root": True}


def test_documented_limits(sandbox_image: str) -> None:
    out = _run(
        sandbox_image,
        """
import json

def first(*paths):
    for path in paths:
        try:
            return open(path).read().strip()
        except OSError:
            pass

# cgroup v2, then v1
print(json.dumps([
    first("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    first("/sys/fs/cgroup/pids.max", "/sys/fs/cgroup/pids/pids.max"),
]))
""",
    )
    memory, pids = json.loads(out)
    if memory is None or pids is None:
        pytest.skip("This host exposes neither cgroup v1 nor v2 limits inside containers")
    assert (int(memory), int(pids)) == (MEMORY_BYTES, PIDS)
