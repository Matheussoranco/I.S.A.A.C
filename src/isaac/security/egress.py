"""Runtime egress control, allowlist/offline policy, and network traffic ledger (T08, #81).

Enforces Spec S1 (zero bytes sent to unauthorized external hosts) across:
- In-process Python sockets, DNS resolution, and asyncio transports (:class:`EgressGuard`)
- Explicit application surfaces: browser, MCP (SSE + stdio), TTS (``edge-tts`` and cloud),
  web fetch/search, and host subprocesses (:func:`check_egress`, :func:`prepare_subprocess_egress`)
- Local loopback HTTP/CONNECT proxy (:class:`EgressProxyServer`) for subprocess network mediation
- Append-only user-visible JSONL ledger (:class:`NetworkLedger`) under ``ISAAC_HOME``
"""

from __future__ import annotations

import asyncio
import asyncio.selector_events
import contextlib
import contextvars
import ipaddress
import json
import logging
import os
import select
import shutil
import socket
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_ACTIVE_RUN_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "isaac_egress_run_id", default=""
)
_ACTIVE_SURFACE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "isaac_egress_surface", default="socket"
)

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "ftp_proxy",
    "NO_PROXY",
    "no_proxy",
)


class EgressBlockedError(PermissionError):
    """Raised when outbound network access is denied by :class:`EgressPolicy`."""


class InvalidHostError(ValueError):
    """Raised when a host value contains undecodable bytes or control characters."""


def normalize_host(host: str | bytes | bytearray | None) -> str:
    """Normalize a hostname or IP literal strictly; reject undecodable bytes or control chars."""
    if host is None:
        return ""
    if isinstance(host, (bytes, bytearray)):
        try:
            text = host.decode("ascii")
        except UnicodeDecodeError as exc:
            raise InvalidHostError("Host contains non-ASCII or undecodable bytes") from exc
    else:
        text = str(host)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise InvalidHostError("Host contains control characters")
    text = text.strip().lower().rstrip(".")
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if "%" in text:
        text = text.split("%", 1)[0]
    return text


def _safe_display_host(host: str | bytes | bytearray | None) -> str:
    """Best-effort printable host string for audit/ledger entries (never used for allow checks)."""
    try:
        return normalize_host(host) or str(host or "")
    except InvalidHostError:
        return repr(host)


def is_loopback_host(host: str | bytes | bytearray | None) -> bool:
    """Return True if *host* is exact ``localhost`` or a literal loopback IP address."""
    try:
        norm = normalize_host(host)
    except InvalidHostError:
        return False
    if not norm:
        return True
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def _match_allowlist_entry(host: str, pattern: str) -> bool:
    """Match normalized *host* against a single allowlist pattern (domain, wildcard, IP, CIDR)."""
    try:
        pat = normalize_host(pattern)
    except InvalidHostError:
        return False
    if not pat:
        return False
    if pat == "*":
        return True
    if pat.startswith("*."):
        suffix = pat[2:]
        return bool(suffix) and (host == suffix or host.endswith("." + suffix))
    if "/" in pat:
        try:
            net = ipaddress.ip_network(pat, strict=False)
            addr = ipaddress.ip_address(host)
            return addr in net
        except ValueError:
            return False
    return host == pat


@dataclass(frozen=True)
class EgressPolicy:
    """Deterministic outbound network policy evaluated before connections open."""

    offline_mode: bool = False
    default_deny: bool = False
    allowlist: tuple[str, ...] = ()
    allow_loopback: bool = True

    @property
    def restricting(self) -> bool:
        """True when policy actively blocks non-allowlisted outbound destinations."""
        return self.offline_mode or self.default_deny or bool(self.allowlist)

    def is_host_allowed(self, host: str | bytes | bytearray | None) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for *host* (fails closed on invalid host encoding)."""
        try:
            norm = normalize_host(host)
        except InvalidHostError:
            return (False, "invalid_host_encoding")
        if not norm:
            return (True, "empty_host")
        if self.allow_loopback and is_loopback_host(norm):
            return (True, "loopback")
        if self.offline_mode:
            return (False, "offline_mode")
        if self.allowlist:
            for entry in self.allowlist:
                if _match_allowlist_entry(norm, entry):
                    return (True, f"allowlist:{normalize_host(entry)}")
            return (False, "not_in_allowlist")
        if self.default_deny:
            return (False, "default_deny")
        return (True, "default_allow")

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy to a plain JSON-compatible dictionary."""
        return {
            "offline_mode": self.offline_mode,
            "default_deny": self.default_deny,
            "allowlist": list(self.allowlist),
            "allow_loopback": self.allow_loopback,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EgressPolicy:
        """Reconstruct a policy from a dictionary."""
        raw_allow = payload.get("allowlist") or ()
        if isinstance(raw_allow, str):
            allow = tuple(x.strip() for x in raw_allow.split(",") if x.strip())
        else:
            allow = tuple(str(x).strip() for x in raw_allow if str(x).strip())
        return cls(
            offline_mode=bool(payload.get("offline_mode", False)),
            default_deny=bool(payload.get("default_deny", False)),
            allowlist=allow,
            allow_loopback=bool(payload.get("allow_loopback", True)),
        )

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> EgressPolicy:
        """Build an :class:`EgressPolicy` from ISAAC settings."""
        if settings is None:
            from isaac.config.settings import get_settings

            settings = get_settings()
        raw_allow = getattr(settings, "egress_allowlist", ()) or ()
        if isinstance(raw_allow, str):
            allow = tuple(x.strip() for x in raw_allow.split(",") if x.strip())
        else:
            allow = tuple(str(x).strip() for x in raw_allow if str(x).strip())
        return cls(
            offline_mode=bool(getattr(settings, "egress_offline_mode", False)),
            default_deny=bool(getattr(settings, "egress_default_deny", False)),
            allowlist=allow,
            allow_loopback=True,
        )


@dataclass(frozen=True)
class NetworkLedgerEntry:
    """One recorded outbound network decision or transfer."""

    timestamp: str
    surface: str
    host: str
    port: int | None
    protocol: str
    decision: Literal["allow", "block"]
    bytes_sent: int
    reason: str
    byte_accounting: Literal["measured", "estimated", "none"] = "none"
    run_id: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry as a JSON-compatible dict."""
        return {
            "timestamp": self.timestamp,
            "surface": self.surface,
            "host": self.host,
            "port": self.port,
            "protocol": self.protocol,
            "decision": self.decision,
            "bytes_sent": self.bytes_sent,
            "byte_accounting": self.byte_accounting,
            "reason": self.reason,
            "run_id": self.run_id,
            "detail": self.detail,
        }


class NetworkLedger:
    """Append-only JSONL ledger of outbound network decisions and recorded bytes."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = default_ledger_path()
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        surface: str,
        host: str | bytes | bytearray,
        port: int | None,
        protocol: str,
        decision: Literal["allow", "block"],
        bytes_sent: int = 0,
        byte_accounting: Literal["measured", "estimated", "none"] = "none",
        reason: str = "",
        run_id: str | None = None,
        detail: str = "",
    ) -> NetworkLedgerEntry:
        """Append one event to the JSONL ledger and return it."""
        entry = NetworkLedgerEntry(
            timestamp=datetime.now(tz=UTC).isoformat(),
            surface=surface,
            host=_safe_display_host(host),
            port=port,
            protocol=protocol,
            decision=decision,
            bytes_sent=max(0, int(bytes_sent)),
            byte_accounting=byte_accounting,
            reason=reason,
            run_id=_ACTIVE_RUN_ID.get() if run_id is None else run_id,
            detail=detail[:240],
        )
        line = json.dumps(entry.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return entry

    def read_entries(
        self,
        *,
        surface: str | None = None,
        decision: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read recorded ledger entries, optionally filtered by surface/decision/limit."""
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        with self._lock:
            for raw in self.path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if surface and item.get("surface") != surface:
                    continue
                if decision and item.get("decision") != decision:
                    continue
                entries.append(item)
        if limit is not None and limit > 0:
            return entries[-limit:]
        return entries

    def summary(self) -> dict[str, Any]:
        """Compute aggregate counts and honestly categorized byte totals."""
        entries = self.read_entries()
        by_surface: dict[str, dict[str, int]] = {}
        by_host: dict[str, dict[str, int]] = {}
        allowed = 0
        blocked = 0
        measured_bytes = 0
        estimated_bytes = 0

        for item in entries:
            surf = str(item.get("surface", "unknown"))
            host = str(item.get("host", ""))
            dec = str(item.get("decision", "block"))
            sent = int(item.get("bytes_sent", 0) or 0)
            accounting = str(item.get("byte_accounting", "none"))

            s_stats = by_surface.setdefault(
                surf, {"allowed": 0, "blocked": 0, "measured_bytes": 0, "estimated_bytes": 0}
            )
            h_stats = by_host.setdefault(
                host, {"allowed": 0, "blocked": 0, "measured_bytes": 0, "estimated_bytes": 0}
            )
            if dec == "allow":
                allowed += 1
                s_stats["allowed"] += 1
                h_stats["allowed"] += 1
                if accounting == "measured":
                    measured_bytes += sent
                    s_stats["measured_bytes"] += sent
                    h_stats["measured_bytes"] += sent
                elif accounting == "estimated":
                    estimated_bytes += sent
                    s_stats["estimated_bytes"] += sent
                    h_stats["estimated_bytes"] += sent
            else:
                blocked += 1
                s_stats["blocked"] += 1
                h_stats["blocked"] += 1

        return {
            "ledger_path": str(self.path),
            "total_events": len(entries),
            "allowed_events": allowed,
            "blocked_events": blocked,
            "measured_bytes_sent": measured_bytes,
            "estimated_bytes_sent": estimated_bytes,
            "accounting_note": (
                "Wire bytes are measured only for socket-guarded and proxied transfers; "
                "preflight checks record destination/decision (and optional payload estimates). "
                "Blocked attempts are not wire-measured."
            ),
            "by_surface": by_surface,
            "by_host": by_host,
        }


def default_ledger_path(settings: Any | None = None) -> Path:
    """Return the active network ledger JSONL path under ``ISAAC_HOME``."""
    env_override = os.environ.get("ISAAC_EGRESS_LEDGER_PATH", "").strip()
    if env_override:
        return Path(env_override)
    if settings is None:
        from isaac.config.settings import get_settings

        settings = get_settings()
    configured = str(getattr(settings, "egress_ledger_path", "") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(settings.isaac_home) / "network_ledger.jsonl"


def get_network_ledger(settings: Any | None = None) -> NetworkLedger:
    """Return a :class:`NetworkLedger` bound to the active profile's ledger path."""
    return NetworkLedger(default_ledger_path(settings))


@contextmanager
def egress_context(*, run_id: str | None = None, surface: str | None = None) -> Iterator[None]:
    """Attach *run_id* and/or *surface* to egress ledger records inside this block."""
    tokens: list[tuple[contextvars.ContextVar[str], contextvars.Token[str]]] = []
    if run_id is not None:
        tokens.append((_ACTIVE_RUN_ID, _ACTIVE_RUN_ID.set(run_id)))
    if surface is not None:
        tokens.append((_ACTIVE_SURFACE, _ACTIVE_SURFACE.set(surface)))
    try:
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


def parse_host_port(
    host_or_url: str, default_port: int | None = None
) -> tuple[str, int | None, str]:
    """Extract ``(host, port, protocol)`` from a URL or bare host string."""
    raw = host_or_url.strip()
    if "://" in raw:
        parsed = urlsplit(raw)
        scheme = parsed.scheme.lower()
        host = normalize_host(parsed.hostname)
        port = parsed.port
        if port is None:
            if scheme in {"https", "wss"}:
                port = 443
            elif scheme in {"http", "ws"}:
                port = 80
            else:
                port = default_port
        return host, port, scheme or "tcp"
    if ":" in raw and not raw.startswith("[") and raw.count(":") == 1:
        host_part, port_part = raw.rsplit(":", 1)
        try:
            return normalize_host(host_part), int(port_part), "tcp"
        except ValueError:
            pass
    return normalize_host(raw), default_port, "tcp"


def check_egress(
    host_or_url: str,
    *,
    surface: str,
    port: int | None = None,
    protocol: str | None = None,
    bytes_sent: int = 0,
    byte_accounting: Literal["measured", "estimated", "none"] | None = None,
    policy: EgressPolicy | None = None,
    ledger: NetworkLedger | None = None,
    detail: str = "",
) -> NetworkLedgerEntry:
    """Evaluate *host_or_url* against :class:`EgressPolicy`, log it, and raise on block."""
    active_policy = policy if policy is not None else EgressPolicy.from_settings()
    active_ledger = ledger if ledger is not None else get_network_ledger()
    try:
        parsed_host, parsed_port, parsed_proto = parse_host_port(host_or_url, default_port=port)
        effective_port = port if port is not None else parsed_port
        effective_proto = protocol or parsed_proto
        allowed, reason = active_policy.is_host_allowed(parsed_host)
    except InvalidHostError:
        parsed_host = _safe_display_host(host_or_url)
        effective_port = port
        effective_proto = protocol or "tcp"
        allowed, reason = (False, "invalid_host_encoding")

    decision: Literal["allow", "block"] = "allow" if allowed else "block"
    accounting: Literal["measured", "estimated", "none"] = (
        byte_accounting
        if byte_accounting is not None
        else ("estimated" if (allowed and bytes_sent > 0) else "none")
    )
    entry = active_ledger.record(
        surface=surface,
        host=parsed_host or host_or_url,
        port=effective_port,
        protocol=effective_proto,
        decision=decision,
        bytes_sent=bytes_sent if allowed else 0,
        byte_accounting=accounting if allowed else "none",
        reason=reason,
        detail=detail,
    )
    if not allowed:
        raise EgressBlockedError(
            f"Egress blocked ({reason}) for {surface} -> {parsed_host}:{effective_port}"
        )
    return entry


class EgressGuard:
    """Process-wide socket, DNS, and asyncio egress enforcer backed by :class:`NetworkLedger`."""

    def __init__(
        self,
        policy: EgressPolicy,
        ledger: NetworkLedger | None = None,
        *,
        default_surface: str = "socket",
    ) -> None:
        self.policy = policy
        self.ledger = ledger if ledger is not None else get_network_ledger()
        self.default_surface = default_surface
        self.allowed_bytes: int = 0
        self.blocked_attempts: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._in_ledger_write = threading.local()

    def _current_surface(self) -> str:
        surf = _ACTIVE_SURFACE.get()
        return surf if surf and surf != "socket" else self.default_surface

    def _check_address(
        self,
        address: Any,
        *,
        protocol: str,
        nbytes: int = 0,
        record_allow: bool = True,
    ) -> None:
        if getattr(self._in_ledger_write, "busy", False):
            return
        host = address[0] if isinstance(address, tuple) and address else address
        port_raw = address[1] if isinstance(address, tuple) and len(address) > 1 else None
        port: int | None = None
        if isinstance(port_raw, int):
            port = port_raw
        elif isinstance(port_raw, str) and port_raw.isdigit():
            port = int(port_raw)

        allowed, reason = self.policy.is_host_allowed(host)
        display_host = _safe_display_host(host)
        surface = self._current_surface()
        self._in_ledger_write.busy = True
        try:
            if not allowed:
                with self._lock:
                    self.blocked_attempts.append(
                        {
                            "surface": surface,
                            "protocol": protocol,
                            "host": display_host,
                            "port": port,
                            "reason": reason,
                        }
                    )
                self.ledger.record(
                    surface=surface,
                    host=display_host,
                    port=port,
                    protocol=protocol,
                    decision="block",
                    bytes_sent=0,
                    byte_accounting="none",
                    reason=reason,
                )
                raise EgressBlockedError(
                    f"Egress guard blocked {protocol.upper()} access ({reason}) to "
                    f"{display_host!r}:{port}"
                )

            if nbytes > 0:
                with self._lock:
                    self.allowed_bytes += nbytes
            if record_allow and (nbytes > 0 or protocol != "send"):
                self.ledger.record(
                    surface=surface,
                    host=display_host,
                    port=port,
                    protocol=protocol,
                    decision="allow",
                    bytes_sent=max(0, int(nbytes)),
                    byte_accounting="measured" if nbytes > 0 else "none",
                    reason=reason,
                )
        finally:
            self._in_ledger_write.busy = False

    @contextmanager
    def activate(self) -> Iterator[EgressGuard]:
        """Install runtime socket, DNS, and asyncio egress guards for the block."""
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_sendto = socket.socket.sendto
        orig_send = socket.socket.send
        orig_sendall = socket.socket.sendall
        orig_create_conn = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo
        orig_loop_create_conn = asyncio.BaseEventLoop.create_connection
        orig_loop_create_dgram = asyncio.BaseEventLoop.create_datagram_endpoint
        orig_loop_sock_connect = asyncio.BaseEventLoop.sock_connect
        orig_selector_sock_connect = asyncio.selector_events.BaseSelectorEventLoop.sock_connect
        orig_selector_sock_sendto = getattr(
            asyncio.selector_events.BaseSelectorEventLoop, "sock_sendto", None
        )
        proactor_cls: Any = None
        orig_proactor_sock_connect: Any = None
        orig_proactor_sock_sendto: Any = None
        try:
            import asyncio.proactor_events as _proactor_events

            proactor_cls = _proactor_events.BaseProactorEventLoop
            orig_proactor_sock_connect = proactor_cls.sock_connect
            orig_proactor_sock_sendto = getattr(proactor_cls, "sock_sendto", None)
        except Exception:
            proactor_cls = None

        guard = self

        def _check_peer(sock: socket.socket, nbytes: int) -> None:
            if sock.family not in (socket.AF_INET, socket.AF_INET6):
                return
            try:
                peer = sock.getpeername()
            except OSError:
                return
            guard._check_address(peer, protocol="send", nbytes=nbytes)

        def guarded_connect(sock: socket.socket, address: Any) -> None:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                proto = "udp" if sock.type == socket.SOCK_DGRAM else "tcp"
                guard._check_address(address, protocol=proto)
            orig_connect(sock, address)

        def guarded_connect_ex(sock: socket.socket, address: Any) -> int:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                proto = "udp" if sock.type == socket.SOCK_DGRAM else "tcp"
                guard._check_address(address, protocol=proto)
            return orig_connect_ex(sock, address)

        def guarded_sendto(sock: socket.socket, data: Any, *args: Any) -> int:
            if sock.family in (socket.AF_INET, socket.AF_INET6) and args:
                address = args[-1]
                nbytes = len(data) if hasattr(data, "__len__") else 0
                guard._check_address(address, protocol="udp", nbytes=nbytes)
            return orig_sendto(sock, data, *args)

        def guarded_send(sock: socket.socket, data: Any, *args: Any) -> int:
            nbytes = len(data) if hasattr(data, "__len__") else 0
            _check_peer(sock, nbytes)
            return orig_send(sock, data, *args)

        def guarded_sendall(sock: socket.socket, data: Any, *args: Any) -> None:
            nbytes = len(data) if hasattr(data, "__len__") else 0
            _check_peer(sock, nbytes)
            orig_sendall(sock, data, *args)

        def guarded_create_connection(
            address: tuple[str | None, int], *args: Any, **kwargs: Any
        ) -> socket.socket:
            guard._check_address(address, protocol="tcp")
            return orig_create_conn(address, *args, **kwargs)

        def guarded_getaddrinfo(
            host: Any, port: Any, *args: Any, **kwargs: Any
        ) -> list[tuple[Any, ...]]:
            guard._check_address((host, port), protocol="dns", record_allow=False)
            return orig_getaddrinfo(host, port, *args, **kwargs)

        async def guarded_loop_create_connection(
            loop: asyncio.BaseEventLoop,
            protocol_factory: Any,
            host: Any = None,
            port: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if host is not None:
                guard._check_address((host, port), protocol="tcp")
            sock = kwargs.get("sock")
            if sock is not None:
                _check_peer(sock, 0)
            return await orig_loop_create_conn(loop, protocol_factory, host, port, *args, **kwargs)

        async def guarded_loop_create_datagram(
            loop: asyncio.BaseEventLoop,
            protocol_factory: Any,
            local_addr: Any = None,
            remote_addr: Any = None,
            **kwargs: Any,
        ) -> Any:
            if remote_addr is not None:
                guard._check_address(remote_addr, protocol="udp")
            return await orig_loop_create_dgram(
                loop,
                protocol_factory,
                local_addr=local_addr,
                remote_addr=remote_addr,
                **kwargs,
            )

        async def guarded_loop_sock_connect(
            loop: asyncio.BaseEventLoop, sock: socket.socket, address: Any
        ) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                proto = "udp" if sock.type == socket.SOCK_DGRAM else "tcp"
                guard._check_address(address, protocol=proto)
            return await orig_loop_sock_connect(loop, sock, address)

        async def guarded_selector_sock_connect(
            loop: asyncio.selector_events.BaseSelectorEventLoop,
            sock: socket.socket,
            address: Any,
        ) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                proto = "udp" if sock.type == socket.SOCK_DGRAM else "tcp"
                guard._check_address(address, protocol=proto)
            return await orig_selector_sock_connect(loop, sock, address)

        async def guarded_selector_sock_sendto(
            loop: asyncio.selector_events.BaseSelectorEventLoop,
            sock: socket.socket,
            data: Any,
            address: Any,
        ) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                nbytes = len(data) if hasattr(data, "__len__") else 0
                guard._check_address(address, protocol="udp", nbytes=nbytes)
            assert orig_selector_sock_sendto is not None
            return await orig_selector_sock_sendto(loop, sock, data, address)

        async def guarded_proactor_sock_connect(
            loop: Any, sock: socket.socket, address: Any
        ) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                proto = "udp" if sock.type == socket.SOCK_DGRAM else "tcp"
                guard._check_address(address, protocol=proto)
            return await orig_proactor_sock_connect(loop, sock, address)

        async def guarded_proactor_sock_sendto(
            loop: Any, sock: socket.socket, data: Any, address: Any
        ) -> Any:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                nbytes = len(data) if hasattr(data, "__len__") else 0
                guard._check_address(address, protocol="udp", nbytes=nbytes)
            return await orig_proactor_sock_sendto(loop, sock, data, address)

        patches: list[tuple[Any, str, Any, Any]] = [
            (socket.socket, "connect", orig_connect, guarded_connect),
            (socket.socket, "connect_ex", orig_connect_ex, guarded_connect_ex),
            (socket.socket, "sendto", orig_sendto, guarded_sendto),
            (socket.socket, "send", orig_send, guarded_send),
            (socket.socket, "sendall", orig_sendall, guarded_sendall),
            (socket, "create_connection", orig_create_conn, guarded_create_connection),
            (socket, "getaddrinfo", orig_getaddrinfo, guarded_getaddrinfo),
            (
                asyncio.BaseEventLoop,
                "create_connection",
                orig_loop_create_conn,
                guarded_loop_create_connection,
            ),
            (
                asyncio.BaseEventLoop,
                "create_datagram_endpoint",
                orig_loop_create_dgram,
                guarded_loop_create_datagram,
            ),
            (
                asyncio.BaseEventLoop,
                "sock_connect",
                orig_loop_sock_connect,
                guarded_loop_sock_connect,
            ),
            (
                asyncio.selector_events.BaseSelectorEventLoop,
                "sock_connect",
                orig_selector_sock_connect,
                guarded_selector_sock_connect,
            ),
        ]
        if orig_selector_sock_sendto is not None:
            patches.append(
                (
                    asyncio.selector_events.BaseSelectorEventLoop,
                    "sock_sendto",
                    orig_selector_sock_sendto,
                    guarded_selector_sock_sendto,
                )
            )
        if proactor_cls is not None and orig_proactor_sock_connect is not None:
            patches.append(
                (
                    proactor_cls,
                    "sock_connect",
                    orig_proactor_sock_connect,
                    guarded_proactor_sock_connect,
                )
            )
            if orig_proactor_sock_sendto is not None:
                patches.append(
                    (
                        proactor_cls,
                        "sock_sendto",
                        orig_proactor_sock_sendto,
                        guarded_proactor_sock_sendto,
                    )
                )

        for target, attr, _orig, wrapped in patches:
            setattr(target, attr, wrapped)
        try:
            yield self
        finally:
            for target, attr, orig, _wrapped in reversed(patches):
                setattr(target, attr, orig)


class EgressProxyServer:
    """Loopback HTTP/CONNECT proxy enforcing :class:`EgressPolicy` for subprocesses."""

    def __init__(
        self,
        policy: EgressPolicy,
        ledger: NetworkLedger | None = None,
        *,
        surface: str = "subprocess",
    ) -> None:
        self.policy = policy
        self.ledger = ledger if ledger is not None else get_network_ledger()
        self.surface = surface
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.port: int = 0

    @property
    def url(self) -> str:
        """Proxy URL (``http://127.0.0.1:<port>``)."""
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> EgressProxyServer:
        """Bind on loopback and start handling proxy requests in a daemon thread."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(32)
        srv.settimeout(0.2)
        self._sock = srv
        self.port = int(srv.getsockname()[1])
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve_loop, name="isaac-egress-proxy", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the proxy server and close its listening socket."""
        self._stop.set()
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> EgressProxyServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                client, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._handle_client, args=(client,), name="isaac-egress-conn", daemon=True
            ).start()

    def _handle_client(self, client: socket.socket) -> None:
        with client:
            client.settimeout(5.0)
            try:
                data = self._recv_headers(client)
                if not data:
                    return
                header_block, _, remainder = data.partition(b"\r\n\r\n")
                first_line = header_block.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
                parts = first_line.split(" ")
                if len(parts) < 2:
                    client.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                    return
                method, target = parts[0].upper(), parts[1]

                if method == "CONNECT":
                    host, port, _ = parse_host_port(target, default_port=443)
                    proto = "https"
                else:
                    host, port, proto = parse_host_port(target, default_port=80)

                allowed, reason = self.policy.is_host_allowed(host)
                if not allowed:
                    self.ledger.record(
                        surface=self.surface,
                        host=host or target,
                        port=port,
                        protocol=proto,
                        decision="block",
                        bytes_sent=0,
                        reason=reason,
                        detail=f"proxy {method}",
                    )
                    body = f"Egress blocked ({reason}): {host}:{port}\n".encode()
                    client.sendall(
                        b"HTTP/1.1 403 Forbidden\r\n"
                        b"Content-Type: text/plain\r\n"
                        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                        + body
                    )
                    return

                assert port is not None
                with socket.create_connection((host, port), timeout=5.0) as upstream:
                    if method == "CONNECT":
                        client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                        sent = self._tunnel(client, upstream, remainder)
                    else:
                        sent = self._forward_http(client, upstream, header_block, remainder, target)
                self.ledger.record(
                    surface=self.surface,
                    host=host,
                    port=port,
                    protocol=proto,
                    decision="allow",
                    bytes_sent=sent,
                    byte_accounting="measured",
                    reason=reason,
                    detail=f"proxy {method}",
                )
            except Exception:
                with contextlib.suppress(OSError):
                    client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")

    @staticmethod
    def _recv_headers(sock: socket.socket) -> bytes:
        buf = bytearray()
        while b"\r\n\r\n" not in buf and len(buf) < 65_536:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def _forward_http(
        client: socket.socket,
        upstream: socket.socket,
        header_block: bytes,
        remainder: bytes,
        target: str,
    ) -> int:
        lines = header_block.split(b"\r\n")
        parts = lines[0].decode("latin-1").split(" ")
        parsed = urlsplit(target)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        version = parts[2] if len(parts) > 2 else "HTTP/1.1"
        rewritten = [f"{parts[0]} {path} {version}".encode("latin-1")]
        content_length = 0
        for line in lines[1:]:
            lower = line.lower()
            if lower.startswith(b"proxy-connection:") or lower.startswith(b"connection:"):
                continue
            if lower.startswith(b"content-length:"):
                raw_len = line.split(b":", 1)[1].strip()
                with contextlib.suppress(ValueError):
                    content_length = max(0, int(raw_len))
            rewritten.append(line)
        rewritten.append(b"Connection: close")
        head_payload = b"\r\n".join(rewritten) + b"\r\n\r\n"
        upstream.sendall(head_payload)
        sent = len(head_payload)

        body_sent = 0
        if remainder:
            to_send = remainder[:content_length] if content_length else remainder
            if to_send:
                upstream.sendall(to_send)
                sent += len(to_send)
                body_sent += len(to_send)

        while body_sent < content_length:
            need = min(16_384, content_length - body_sent)
            chunk = client.recv(need)
            if not chunk:
                break
            upstream.sendall(chunk)
            sent += len(chunk)
            body_sent += len(chunk)

        while True:
            chunk = upstream.recv(16_384)
            if not chunk:
                break
            client.sendall(chunk)
        return sent

    @staticmethod
    def _tunnel(client: socket.socket, upstream: socket.socket, initial: bytes) -> int:
        sent = 0
        if initial:
            upstream.sendall(initial)
            sent += len(initial)
        sockets = [client, upstream]
        while True:
            readable, _, _ = select.select(sockets, [], [], 5.0)
            if not readable:
                break
            for ready in readable:
                chunk = ready.recv(16_384)
                if not chunk:
                    return sent
                if ready is client:
                    upstream.sendall(chunk)
                    sent += len(chunk)
                else:
                    client.sendall(chunk)
        return sent


_UNSHARE_NETNS_SUPPORTED: bool | None = None


def supports_linux_netns_isolation() -> bool:
    """Return True when ``unshare -rn`` is executable on this Linux host."""
    global _UNSHARE_NETNS_SUPPORTED
    if _UNSHARE_NETNS_SUPPORTED is not None:
        return _UNSHARE_NETNS_SUPPORTED
    if os.name != "posix" or shutil.which("unshare") is None:
        _UNSHARE_NETNS_SUPPORTED = False
        return False
    try:
        proc = subprocess.run(
            ["unshare", "-rn", "true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        _UNSHARE_NETNS_SUPPORTED = proc.returncode == 0
    except OSError:
        _UNSHARE_NETNS_SUPPORTED = False
    return _UNSHARE_NETNS_SUPPORTED


_RUNTIME_GUARD_LOCK = threading.Lock()
_RUNTIME_GUARD_CTX: Any = None
_RUNTIME_GUARD: EgressGuard | None = None
_RUNTIME_GUARD_POLICY: EgressPolicy | None = None


def _read_settings_without_side_effects() -> Any:
    """Load active profile settings without creating ``~/.isaac`` directories."""
    from isaac.config.profiles import get_active_profile
    from isaac.config.settings import load_profile_settings

    return load_profile_settings(get_active_profile())


def activate_runtime_egress_guard(
    settings: Any | None = None,
    *,
    policy: EgressPolicy | None = None,
    ledger: NetworkLedger | None = None,
) -> EgressGuard | None:
    """Activate a process-wide :class:`EgressGuard` when the active policy restricts egress.

    Safe to call repeatedly at CLI, web, desktop, gateway, MCP, cron, and agent
    entry points: idempotent when already active for the same policy, and
    re-arms if the policy changed. Returns ``None`` when the active policy is
    not restricting (default-allow mode).
    """
    global _RUNTIME_GUARD_CTX, _RUNTIME_GUARD, _RUNTIME_GUARD_POLICY
    if policy is not None:
        active_policy = policy
        resolved_settings = settings
    else:
        resolved_settings = (
            settings if settings is not None else _read_settings_without_side_effects()
        )
        active_policy = EgressPolicy.from_settings(resolved_settings)
    with _RUNTIME_GUARD_LOCK:
        if not active_policy.restricting:
            if _RUNTIME_GUARD_CTX is not None:
                with contextlib.suppress(Exception):
                    _RUNTIME_GUARD_CTX.__exit__(None, None, None)
                _RUNTIME_GUARD_CTX = None
                _RUNTIME_GUARD = None
                _RUNTIME_GUARD_POLICY = None
            return None
        if _RUNTIME_GUARD is not None and active_policy == _RUNTIME_GUARD_POLICY:
            return _RUNTIME_GUARD
        if _RUNTIME_GUARD_CTX is not None:
            with contextlib.suppress(Exception):
                _RUNTIME_GUARD_CTX.__exit__(None, None, None)
            _RUNTIME_GUARD_CTX = None
            _RUNTIME_GUARD = None
            _RUNTIME_GUARD_POLICY = None
        active_ledger = ledger if ledger is not None else get_network_ledger(resolved_settings)
        guard = EgressGuard(active_policy, active_ledger, default_surface="socket")
        ctx = guard.activate()
        ctx.__enter__()
        _RUNTIME_GUARD = guard
        _RUNTIME_GUARD_CTX = ctx
        _RUNTIME_GUARD_POLICY = active_policy
        return guard


def deactivate_runtime_egress_guard() -> None:
    """Tear down the process-wide runtime :class:`EgressGuard`, if active."""
    global _RUNTIME_GUARD_CTX, _RUNTIME_GUARD, _RUNTIME_GUARD_POLICY
    with _RUNTIME_GUARD_LOCK:
        if _RUNTIME_GUARD_CTX is not None:
            with contextlib.suppress(Exception):
                _RUNTIME_GUARD_CTX.__exit__(None, None, None)
        _RUNTIME_GUARD_CTX = None
        _RUNTIME_GUARD = None
        _RUNTIME_GUARD_POLICY = None


def runtime_egress_guard_active() -> bool:
    """Return True if the process-wide runtime :class:`EgressGuard` is installed."""
    with _RUNTIME_GUARD_LOCK:
        return _RUNTIME_GUARD is not None


def subprocess_isolation_status(policy: EgressPolicy | None = None) -> dict[str, Any]:
    """Describe honestly whether subprocess isolation is OS-enforced or cooperative."""
    active_policy = policy if policy is not None else EgressPolicy.from_settings()
    netns_available = supports_linux_netns_isolation()
    if active_policy.offline_mode and netns_available:
        return {
            "mode": "netns",
            "os_enforced": True,
            "detail": "Linux user+network namespace (`unshare -rn`) isolates offline subprocesses.",
        }
    if os.name == "nt":
        reason = (
            "Windows has no kernel network namespace wrapper; proxy+sitecustomize is cooperative."
        )
    elif not netns_available:
        reason = "`unshare -rn` is unavailable on this host; proxy+sitecustomize is cooperative."
    else:
        reason = (
            "Allowlist/default-deny mode uses cooperative proxy+sitecustomize for subprocesses."
        )
    return {
        "mode": "cooperative",
        "os_enforced": False,
        "detail": reason,
    }


_SITECUSTOMIZE_BODY = """\
import ipaddress, json, os, socket
_policy_raw = os.environ.get("ISAAC_EGRESS_POLICY_JSON", "")
if _policy_raw:
    _installed = False
    try:
        from isaac.security.egress import EgressGuard, EgressPolicy, NetworkLedger
        _policy = EgressPolicy.from_dict(json.loads(_policy_raw))
        _ledger_path = os.environ.get("ISAAC_EGRESS_LEDGER_PATH") or None
        _surface = os.environ.get("ISAAC_EGRESS_SURFACE", "subprocess")
        _guard = EgressGuard(
            _policy,
            NetworkLedger(_ledger_path) if _ledger_path else None,
            default_surface=_surface,
        )
        _ctx = _guard.activate()
        _ctx.__enter__()
        _installed = True
    except Exception:
        _installed = False

    if not _installed:
        # Fail closed using stdlib only when `isaac` cannot be imported (e.g. system python).
        try:
            _cfg = json.loads(_policy_raw)
        except Exception:
            _cfg = {"offline_mode": True, "allow_loopback": False, "allowlist": []}
        _offline = bool(_cfg.get("offline_mode", True))
        _allow_lo = bool(_cfg.get("allow_loopback", False))
        _allowlist = [str(x).strip().lower().rstrip(".") for x in (_cfg.get("allowlist") or [])]

        def _check(addr):
            host = addr[0] if isinstance(addr, tuple) and addr else addr
            if isinstance(host, (bytes, bytearray)):
                try:
                    host = host.decode("ascii")
                except UnicodeDecodeError as err:
                    raise PermissionError("Egress blocked (invalid_host_encoding)") from err
            norm = str(host or "").strip().lower().rstrip(".")
            if norm.startswith("[") and norm.endswith("]"):
                norm = norm[1:-1]
            if "%" in norm:
                norm = norm.split("%", 1)[0]
            if _allow_lo and (norm == "localhost" or _is_lo(norm)):
                return
            if _offline:
                raise PermissionError(f"Egress blocked (offline_mode, fail-closed): {norm}")
            for pat in _allowlist:
                if pat == "*" or norm == pat or (
                    pat.startswith("*.") and (norm == pat[2:] or norm.endswith("." + pat[2:]))
                ):
                    return
            raise PermissionError(f"Egress blocked (fail-closed sitecustomize): {norm}")

        def _is_lo(val):
            try:
                return ipaddress.ip_address(val).is_loopback
            except ValueError:
                return False

        _orig_connect = socket.socket.connect
        _orig_connect_ex = socket.socket.connect_ex
        _orig_sendto = socket.socket.sendto
        _orig_create_conn = socket.create_connection
        _orig_getaddrinfo = socket.getaddrinfo

        def _g_connect(sock, addr):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                _check(addr)
            return _orig_connect(sock, addr)

        def _g_connect_ex(sock, addr):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                _check(addr)
            return _orig_connect_ex(sock, addr)

        def _g_sendto(sock, data, *args):
            if sock.family in (socket.AF_INET, socket.AF_INET6) and args:
                _check(args[-1])
            return _orig_sendto(sock, data, *args)

        def _g_create_conn(addr, *args, **kwargs):
            _check(addr)
            return _orig_create_conn(addr, *args, **kwargs)

        def _g_getaddrinfo(host, port, *args, **kwargs):
            _check((host, port))
            return _orig_getaddrinfo(host, port, *args, **kwargs)

        socket.socket.connect = _g_connect
        socket.socket.connect_ex = _g_connect_ex
        socket.socket.sendto = _g_sendto
        socket.create_connection = _g_create_conn
        socket.getaddrinfo = _g_getaddrinfo
"""


def write_subprocess_sitecustomize(target_dir: Path) -> Path:
    """Write ``sitecustomize.py`` into *target_dir* to enforce egress inside Python children."""
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "sitecustomize.py"
    path.write_text(_SITECUSTOMIZE_BODY, encoding="utf-8")
    return path


def prepare_subprocess_egress(
    command: list[str],
    env: dict[str, str] | None = None,
    *,
    surface: str = "subprocess",
    policy: EgressPolicy | None = None,
    ledger: NetworkLedger | None = None,
    proxy_url: str | None = None,
    sitecustomize_dir: Path | None = None,
    enable_netns: bool = True,
) -> tuple[list[str], dict[str, str], str]:
    """Harden a child subprocess command and environment under :class:`EgressPolicy`.

    Returns ``(command, env, isolation_mode)`` where *isolation_mode* honestly
    reports OS-enforced ``"netns+..."`` when Linux ``unshare -rn`` is active or
    ``"cooperative:..."`` when enforcement relies on proxy env + ``sitecustomize``.
    """
    active_policy = policy if policy is not None else EgressPolicy.from_settings()
    active_ledger = ledger if ledger is not None else get_network_ledger()
    child_env = dict(os.environ if env is None else env)
    modes: list[str] = []

    if active_policy.restricting or proxy_url:
        for key in _PROXY_ENV_KEYS:
            child_env.pop(key, None)
        effective_proxy = proxy_url or "http://127.0.0.1:1"
        for key in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            child_env[key] = effective_proxy
        modes.append("proxy" if proxy_url else "proxy-blackhole")

    if active_policy.restricting or sitecustomize_dir is not None:
        child_env["ISAAC_EGRESS_POLICY_JSON"] = json.dumps(active_policy.to_dict())
        child_env["ISAAC_EGRESS_LEDGER_PATH"] = str(active_ledger.path)
        child_env["ISAAC_EGRESS_SURFACE"] = surface
        if sitecustomize_dir is not None:
            write_subprocess_sitecustomize(sitecustomize_dir)
            src_root = str(Path(__file__).resolve().parents[2])
            existing_pp = child_env.get("PYTHONPATH", "")
            parts = [str(sitecustomize_dir), src_root]
            if existing_pp:
                parts.append(existing_pp)
            child_env["PYTHONPATH"] = os.pathsep.join(parts)
            modes.append("sitecustomize")

    final_cmd = list(command)
    used_netns = False
    if enable_netns and active_policy.offline_mode and supports_linux_netns_isolation():
        final_cmd = ["unshare", "-rn", "--", *final_cmd]
        modes.insert(0, "netns")
        used_netns = True

    if not modes:
        isolation_mode = "ledger-only"
    elif used_netns:
        isolation_mode = "+".join(modes)
    else:
        isolation_mode = "cooperative:" + "+".join(modes)

    exe_name = Path(command[0]).name if command else "unknown"
    active_ledger.record(
        surface=surface,
        host="local-subprocess",
        port=None,
        protocol="subprocess",
        decision="allow",
        bytes_sent=0,
        byte_accounting="none",
        reason=isolation_mode,
        detail=exe_name,
    )
    return final_cmd, child_env, isolation_mode


@contextmanager
def managed_subprocess_egress(
    command: list[str],
    env: dict[str, str] | None = None,
    *,
    surface: str = "subprocess",
    policy: EgressPolicy | None = None,
    ledger: NetworkLedger | None = None,
) -> Iterator[tuple[list[str], dict[str, str], str]]:
    """Context manager providing a live loopback proxy and sitecustomize dir for subprocesses."""
    active_policy = policy if policy is not None else EgressPolicy.from_settings()
    active_ledger = ledger if ledger is not None else get_network_ledger()
    with (
        tempfile.TemporaryDirectory(prefix="isaac-egress-") as tmp_dir,
        EgressProxyServer(active_policy, active_ledger, surface=surface) as proxy,
    ):
        yield prepare_subprocess_egress(
            command,
            env,
            surface=surface,
            policy=active_policy,
            ledger=active_ledger,
            proxy_url=proxy.url,
            sitecustomize_dir=Path(tmp_dir),
        )
