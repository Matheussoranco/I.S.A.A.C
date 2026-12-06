import asyncio
import socket

import pytest


def test_offline_dns_handles_asyncio_resolution() -> None:
    async def resolve(host: str) -> bool:
        return bool(await asyncio.get_running_loop().getaddrinfo(host, 80))

    assert asyncio.run(resolve("127.0.0.1"))
    with pytest.raises(socket.gaierror):
        asyncio.run(resolve("external.invalid"))
