"""System- and network-level S1 tests for T08 egress control and network ledger (#81)."""

from __future__ import annotations

import asyncio
import http.server
import json
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from isaac.cli.legacy import app
from isaac.config.settings import clear_settings_cache, get_settings
from isaac.multimodal.voice.tts import EdgeTTSProvider, ElevenLabsProvider, OpenAIProvider
from isaac.security.egress import (
    EgressBlockedError,
    EgressGuard,
    EgressPolicy,
    EgressProxyServer,
    NetworkLedger,
    check_egress,
    egress_context,
    managed_subprocess_egress,
    prepare_subprocess_egress,
)
from isaac.skills.connectors.web_fetch import WebFetchConnector
from isaac.tools.browser import BrowserTool
from isaac.tools.search import search_web


class _CountingTCPServer:
    """Real loopback TCP server counting every byte received over the wire."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.1)
        self.port: int = int(self._sock.getsockname()[1])
        self.bytes_received = 0
        self.connections = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            self.connections += 1
            with conn:
                conn.settimeout(1.0)
                try:
                    chunk = conn.recv(4096)
                    self.bytes_received += len(chunk)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                except OSError:
                    pass

    def __enter__(self) -> _CountingTCPServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=2.0)


class _CountingUDPServer:
    """Real loopback UDP socket counting received datagram bytes."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.1)
        self.port: int = int(self._sock.getsockname()[1])
        self.bytes_received = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                data, _addr = self._sock.recvfrom(4096)
                self.bytes_received += len(data)
            except TimeoutError:
                continue
            except OSError:
                break

    def __enter__(self) -> _CountingUDPServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=2.0)


class _CountingHTTPServer:
    """Real loopback HTTP server tracking request count and received request bytes."""

    def __init__(self) -> None:
        outer = self
        self.requests: list[str] = []
        self.bytes_received = 0

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.requests.append(self.path)
                outer.bytes_received += len(self.raw_requestline)
                body = b"hello-from-upstream"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _format: str, *_args: object) -> None:
                return None

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port: int = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _CountingHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture
def isolated_egress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ledger and settings at an isolated temporary directory."""
    ledger_path = tmp_path / "network_ledger.jsonl"
    monkeypatch.setenv("ISAAC_EGRESS_LEDGER_PATH", str(ledger_path))
    monkeypatch.delenv("ISAAC_EGRESS_OFFLINE_MODE", raising=False)
    monkeypatch.delenv("ISAAC_EGRESS_DEFAULT_DENY", raising=False)
    monkeypatch.delenv("ISAAC_EGRESS_ALLOWLIST", raising=False)
    clear_settings_cache()
    yield ledger_path
    clear_settings_cache()


# ---------------------------------------------------------------------------
# 1. Policy matching & bytes-host handling
# ---------------------------------------------------------------------------


def test_policy_allowlist_wildcards_cidr_offline_and_bytes_hosts() -> None:
    """Policy matches exact domains, wildcards, CIDRs, bytes hosts, and fails closed offline."""
    policy = EgressPolicy(
        offline_mode=False,
        default_deny=True,
        allowlist=("api.github.com", "*.wikipedia.org", "198.51.100.0/24"),
        allow_loopback=True,
    )
    assert policy.is_host_allowed("api.github.com")[0] is True
    assert policy.is_host_allowed("en.wikipedia.org")[0] is True
    assert policy.is_host_allowed("wikipedia.org")[0] is True
    assert policy.is_host_allowed("evil-wikipedia.org")[0] is False
    assert policy.is_host_allowed("198.51.100.42")[0] is True
    assert policy.is_host_allowed("203.0.113.5")[0] is False
    # httpx resolves loopback as bytes (b"localhost") — must be allowed as loopback.
    assert policy.is_host_allowed(b"localhost") == (True, "loopback")
    assert policy.is_host_allowed(b"127.0.0.1") == (True, "loopback")
    assert policy.is_host_allowed(b"evil.example")[0] is False

    offline = EgressPolicy(
        offline_mode=True,
        allowlist=("api.github.com",),
        allow_loopback=True,
    )
    assert offline.is_host_allowed("api.github.com") == (False, "offline_mode")
    assert offline.is_host_allowed(b"localhost") == (True, "loopback")


# ---------------------------------------------------------------------------
# 2. System/network-level S1 verification over REAL TCP, UDP, and asyncio sockets
# ---------------------------------------------------------------------------


def test_s1_real_tcp_udp_and_asyncio_zero_unauthorized_bytes(tmp_path: Path) -> None:
    """Real listening TCP/UDP sockets receive 0 bytes when blocked, and log bytes when allowed."""
    ledger = NetworkLedger(tmp_path / "ledger.jsonl")

    with _CountingTCPServer() as tcp_srv, _CountingUDPServer() as udp_srv:
        # Strict policy with allow_loopback=False treats our local test server as unauthorized.
        deny_policy = EgressPolicy(offline_mode=True, allow_loopback=False)
        guard = EgressGuard(deny_policy, ledger, default_surface="socket")

        with guard.activate():
            with pytest.raises(EgressBlockedError):
                socket.create_connection(("127.0.0.1", tcp_srv.port), timeout=1.0)

            with pytest.raises(urllib.error.URLError) as url_exc:
                urllib.request.urlopen(f"http://127.0.0.1:{tcp_srv.port}/secret", timeout=1.0)
            assert isinstance(url_exc.value.reason, EgressBlockedError)

            udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                with pytest.raises(EgressBlockedError):
                    udp_sock.sendto(b"exfiltrated-payload", ("127.0.0.1", udp_srv.port))
            finally:
                udp_sock.close()

            async def _try_async() -> None:
                await asyncio.open_connection("127.0.0.1", tcp_srv.port)

            with pytest.raises(EgressBlockedError):
                asyncio.run(_try_async())

        # S1: literally zero bytes arrived on the real OS sockets.
        assert tcp_srv.connections == 0
        assert tcp_srv.bytes_received == 0
        assert udp_srv.bytes_received == 0

        summary = ledger.summary()
        assert summary["blocked_events"] >= 4
        assert summary["unauthorized_bytes_sent"] == 0

        # Now explicitly allowlist 127.0.0.1: real connection succeeds and bytes are recorded.
        allow_policy = EgressPolicy(allowlist=("127.0.0.1",), allow_loopback=False)
        allow_guard = EgressGuard(allow_policy, ledger, default_surface="socket")
        with allow_guard.activate(), egress_context(run_id="run-s1-test"):
            with socket.create_connection(("127.0.0.1", tcp_srv.port), timeout=2.0) as client:
                client.sendall(b"GET /allowed HTTP/1.1\r\nHost: local\r\n\r\n")
                resp = client.recv(1024)
            assert b"200 OK" in resp

        assert tcp_srv.connections == 1
        assert tcp_srv.bytes_received > 0
        after = ledger.summary()
        assert after["total_bytes_sent"] >= len(b"GET /allowed HTTP/1.1\r\nHost: local\r\n\r\n")
        assert after["unauthorized_bytes_sent"] == 0
        allowed_entries = ledger.read_entries(decision="allow")
        assert any(e["run_id"] == "run-s1-test" and e["bytes_sent"] > 0 for e in allowed_entries)


# ---------------------------------------------------------------------------
# 3. Real subprocess + live loopback EgressProxyServer S1 verification
# ---------------------------------------------------------------------------


def test_s1_real_subprocess_blocked_by_proxy_and_sitecustomize(tmp_path: Path) -> None:
    """A real child Python subprocess sends 0 bytes to an unauthorized live HTTP server."""
    ledger = NetworkLedger(tmp_path / "subproc_ledger.jsonl")
    policy = EgressPolicy(offline_mode=True, allow_loopback=False)

    with _CountingHTTPServer() as srv:
        probe = (
            "import socket, sys, urllib.request\n"
            f"url = 'http://127.0.0.1:{srv.port}/leak'\n"
            "results = []\n"
            "try:\n"
            "    urllib.request.urlopen(url, timeout=2)\n"
            "    results.append('http_allowed')\n"
            "except Exception as e:\n"
            "    results.append('http_blocked:' + type(e).__name__)\n"
            "try:\n"
            f"    socket.create_connection(('127.0.0.1', {srv.port}), timeout=2)\n"
            "    results.append('raw_allowed')\n"
            "except Exception as e:\n"
            "    results.append('raw_blocked:' + type(e).__name__)\n"
            "print(','.join(results))\n"
        )
        base_cmd = [sys.executable, "-c", probe]
        with managed_subprocess_egress(
            base_cmd, surface="subprocess", policy=policy, ledger=ledger
        ) as (cmd, env, mode):
            assert "proxy" in mode and "sitecustomize" in mode
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15)

        assert proc.returncode == 0, proc.stderr
        assert "http_blocked:" in proc.stdout
        assert "raw_blocked:" in proc.stdout
        assert "http_allowed" not in proc.stdout
        assert "raw_allowed" not in proc.stdout
        # Real OS HTTP server received literally zero requests and zero bytes.
        assert srv.requests == []
        assert srv.bytes_received == 0

    blocked = ledger.read_entries(surface="subprocess", decision="block")
    assert len(blocked) >= 1
    assert ledger.summary()["unauthorized_bytes_sent"] == 0


def test_s1_real_egress_proxy_enforces_allowlist_and_records_bytes(tmp_path: Path) -> None:
    """Loopback EgressProxyServer blocks unauthorized targets (403) and forwards allowlisted."""
    ledger = NetworkLedger(tmp_path / "proxy_ledger.jsonl")

    with _CountingHTTPServer() as srv:
        # 1. Proxy with empty default-deny policy blocks request with 403 and 0 upstream bytes.
        deny_policy = EgressPolicy(default_deny=True, allow_loopback=False)
        with EgressProxyServer(deny_policy, ledger, surface="subprocess") as proxy:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy.url, "https": proxy.url})
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                opener.open(f"http://127.0.0.1:{srv.port}/blocked", timeout=3)
            assert exc_info.value.code == 403

        assert srv.requests == []
        assert srv.bytes_received == 0

        # 2. Proxy with 127.0.0.1 allowlisted forwards request and logs bytes sent.
        allow_policy = EgressPolicy(allowlist=("127.0.0.1",), allow_loopback=False)
        with EgressProxyServer(allow_policy, ledger, surface="subprocess") as proxy:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy.url, "https": proxy.url})
            )
            with opener.open(f"http://127.0.0.1:{srv.port}/ok", timeout=3) as resp:
                body = resp.read()
                assert resp.status == 200
                assert body == b"hello-from-upstream"

        assert srv.requests == ["/ok"]
        assert srv.bytes_received > 0

    summary = ledger.summary()
    assert summary["blocked_events"] == 1
    assert summary["allowed_events"] == 1
    assert summary["total_bytes_sent"] > 0
    assert summary["unauthorized_bytes_sent"] == 0


def test_s1_real_egress_proxy_connect_tunnel_blocks_and_allows(tmp_path: Path) -> None:
    """Real CONNECT proxy tunnel blocks unauthorized hosts (403, 0 bytes) and tunnels allowed."""
    ledger = NetworkLedger(tmp_path / "connect_ledger.jsonl")

    with _CountingTCPServer() as srv:
        # 1. Blocked CONNECT -> 403 Forbidden, 0 bytes reach TCP server.
        deny_policy = EgressPolicy(offline_mode=True, allow_loopback=False)
        with (
            EgressProxyServer(deny_policy, ledger, surface="subprocess") as proxy,
            socket.create_connection(("127.0.0.1", proxy.port), timeout=2.0) as sock,
        ):
            connect_req = (
                f"CONNECT 127.0.0.1:{srv.port} HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n\r\n"
            ).encode()
            sock.sendall(connect_req)
            reply = sock.recv(4096)
            assert b"403 Forbidden" in reply

        assert srv.connections == 0
        assert srv.bytes_received == 0

        # 2. Allowed CONNECT -> 200 Connection Established, bytes forwarded and logged.
        allow_policy = EgressPolicy(allowlist=("127.0.0.1",), allow_loopback=False)
        with (
            EgressProxyServer(allow_policy, ledger, surface="subprocess") as proxy,
            socket.create_connection(("127.0.0.1", proxy.port), timeout=2.0) as sock,
        ):
            connect_req = (
                f"CONNECT 127.0.0.1:{srv.port} HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n\r\n"
            ).encode()
            sock.sendall(connect_req)
            established = sock.recv(4096)
            assert b"200 Connection Established" in established
            payload = b"GET /tunneled HTTP/1.1\r\nHost: local\r\n\r\n"
            sock.sendall(payload)
            resp = sock.recv(4096)
            assert b"200 OK" in resp

        assert srv.connections == 1
        assert srv.bytes_received == len(payload)

    summary = ledger.summary()
    assert summary["blocked_events"] == 1
    assert summary["allowed_events"] == 1
    assert summary["total_bytes_sent"] == len(payload)
    assert summary["unauthorized_bytes_sent"] == 0


# ---------------------------------------------------------------------------
# 4. Surface integration: Browser, MCP, TTS (edge-tts & cloud), Web fetch/search
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_browser_surface_enforces_offline_and_allowlist(
    isolated_egress: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BrowserTool blocks navigation & routes under offline/allowlist and logs to ledger."""

    async def _fake_getaddrinfo(self: Any, host: str, port: int, **_kw: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", _fake_getaddrinfo)
    tool = BrowserTool()

    # Offline mode blocks browser navigation and logs decision="block".
    monkeypatch.setenv("ISAAC_EGRESS_OFFLINE_MODE", "true")
    clear_settings_cache()
    with pytest.raises(EgressBlockedError):
        await tool._navigation_url("https://example.com/page")

    aborted: list[str] = []
    fake_route = SimpleNamespace(
        request=SimpleNamespace(url="https://example.com/subresource"),
        abort=lambda reason: _async_append(aborted, reason),
    )
    await tool._route_request(fake_route)
    assert aborted == ["blockedbyclient"]

    # Allowlist mode allows listed host and blocks unlisted host.
    monkeypatch.setenv("ISAAC_EGRESS_OFFLINE_MODE", "false")
    monkeypatch.setenv("ISAAC_EGRESS_ALLOWLIST", '["docs.python.org"]')
    clear_settings_cache()
    assert await tool._navigation_url("https://docs.python.org/3/") == "https://docs.python.org/3/"
    with pytest.raises(EgressBlockedError):
        await tool._navigation_url("https://evil.example/leak")

    entries = NetworkLedger(isolated_egress).read_entries(surface="browser")
    assert any(e["host"] == "example.com" and e["decision"] == "block" for e in entries)
    assert any(e["host"] == "docs.python.org" and e["decision"] == "allow" for e in entries)
    assert any(e["host"] == "evil.example" and e["decision"] == "block" for e in entries)


async def _async_append(target: list[str], value: str) -> None:
    target.append(value)


@pytest.mark.asyncio
async def test_tts_edge_and_cloud_providers_respect_egress_policy(
    isolated_egress: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote edge-tts, OpenAI, and ElevenLabs TTS are blocked offline and recorded in ledger."""
    monkeypatch.setenv("ISAAC_EGRESS_OFFLINE_MODE", "true")
    monkeypatch.setenv("ISAAC_OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ISAAC_ELEVENLABS_API_KEY", "el-test")
    clear_settings_cache()

    with pytest.raises(EgressBlockedError, match="offline_mode"):
        await EdgeTTSProvider().synthesize("hello offline", tmp_path / "edge.mp3")

    with pytest.raises(EgressBlockedError, match="offline_mode"):
        await OpenAIProvider().synthesize("hello openai", tmp_path / "openai.mp3")

    with pytest.raises(EgressBlockedError, match="offline_mode"):
        await ElevenLabsProvider().synthesize("hello eleven", tmp_path / "eleven.mp3")

    entries = NetworkLedger(isolated_egress).read_entries(surface="tts", decision="block")
    hosts = {e["host"] for e in entries}
    assert {"speech.platform.bing.com", "api.openai.com", "api.elevenlabs.io"} <= hosts


def test_mcp_sse_and_stdio_egress_controls(
    isolated_egress: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP SSE URLs are blocked offline, and stdio MCP processes receive hardened egress env."""
    monkeypatch.setenv("ISAAC_EGRESS_OFFLINE_MODE", "true")
    clear_settings_cache()

    with pytest.raises(EgressBlockedError):
        check_egress("https://remote-mcp.example/sse", surface="mcp", protocol="sse")

    cmd, env, mode = prepare_subprocess_egress(
        [sys.executable, "-m", "some_mcp_server"],
        {"NO_PROXY": "*", "PATH": "/usr/bin"},
        surface="mcp",
        sitecustomize_dir=tmp_path / "site",
    )
    assert cmd[0] == sys.executable or cmd[0] == "unshare"
    assert "NO_PROXY" not in env
    assert "ISAAC_EGRESS_POLICY_JSON" in env
    assert env["ISAAC_EGRESS_SURFACE"] == "mcp"
    assert (tmp_path / "site" / "sitecustomize.py").is_file()
    assert "sitecustomize" in mode

    entries = NetworkLedger(isolated_egress).read_entries(surface="mcp")
    assert any(e["host"] == "remote-mcp.example" and e["decision"] == "block" for e in entries)
    assert any(e["protocol"] == "subprocess" for e in entries)


def test_web_fetch_and_web_search_blocked_in_offline_mode(
    isolated_egress: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WebFetchConnector and search_web fail closed in offline mode and record to ledger."""
    monkeypatch.setenv("ISAAC_EGRESS_OFFLINE_MODE", "true")
    clear_settings_cache()

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    fetch_res = WebFetchConnector().run(url="https://example.com/")
    assert "error" in fetch_res
    assert "offline_mode" in fetch_res["error"]

    with pytest.raises(EgressBlockedError, match="offline_mode"):
        search_web("private query", 3)

    ledger = NetworkLedger(isolated_egress)
    assert len(ledger.read_entries(surface="web_fetch", decision="block")) == 1
    assert len(ledger.read_entries(surface="web_search", decision="block")) == 1


# ---------------------------------------------------------------------------
# 5. User-visible CLI: isaac network status / ledger
# ---------------------------------------------------------------------------


def test_cli_network_status_and_ledger_commands(
    isolated_egress: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User-visible `isaac network status` and `isaac network ledger` report policy and entries."""
    monkeypatch.setenv("ISAAC_EGRESS_OFFLINE_MODE", "true")
    clear_settings_cache()
    assert get_settings().egress_offline_mode is True

    with pytest.raises(EgressBlockedError):
        check_egress("https://speech.platform.bing.com", surface="tts", detail="edge-tts")

    runner = CliRunner()

    status_res = runner.invoke(app, ["network", "status", "--json"])
    assert status_res.exit_code == 0, status_res.output
    status_data = json.loads(status_res.output)
    assert status_data["policy"]["offline_mode"] is True
    assert status_data["ledger"]["blocked_events"] == 1
    assert status_data["ledger"]["unauthorized_bytes_sent"] == 0

    ledger_res = runner.invoke(
        app, ["network", "ledger", "--surface", "tts", "--decision", "block", "--json"]
    )
    assert ledger_res.exit_code == 0, ledger_res.output
    rows = json.loads(ledger_res.output)
    assert len(rows) == 1
    assert rows[0]["host"] == "speech.platform.bing.com"
    assert rows[0]["decision"] == "block"
