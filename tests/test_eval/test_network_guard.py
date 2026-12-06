"""The offline evaluation guard must let local inference through and nothing else.

httpx/anyio hand the host to ``getaddrinfo`` as *bytes* (``b'localhost'``). The
guard used to treat any non-``str`` host as external, which blocked the call to
the local Ollama daemon, so no real-model personal-suite run could happen (#77).
"""

from __future__ import annotations

import socket

import pytest

from isaac.eval.personal_world import OfflineNetworkGuard, _is_loopback


@pytest.mark.parametrize("host", [b"localhost", b"127.0.0.1", b"::1", bytearray(b"localhost")])
def test_loopback_given_as_bytes_is_loopback(host: bytes) -> None:
    assert _is_loopback(host)


@pytest.mark.parametrize("host", [b"example.com", b"10.0.0.1", b"\xff\xfe"])
def test_external_or_undecodable_bytes_are_not_loopback(host: bytes) -> None:
    assert not _is_loopback(host)


def test_guard_resolves_bytes_loopback_and_blocks_bytes_external() -> None:
    # The suite's autouse ``block_internet`` fixture only resolves numeric hosts
    # (and the str "localhost"), so the numeric loopback is used here; the
    # b"localhost" case is covered by the _is_loopback tests above.
    guard = OfflineNetworkGuard()
    with guard.activate():
        assert socket.getaddrinfo(b"127.0.0.1", 11434)
        with pytest.raises(PermissionError):
            socket.getaddrinfo(b"example.com", 443)
    assert [a["host"] for a in guard.blocked_attempts] == ["b'example.com'"]
