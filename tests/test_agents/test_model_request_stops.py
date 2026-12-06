"""A model request must end with the run that started it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import AIMessage

from isaac.agents.agent_loop import AgentLoop
from isaac.llm.providers.ollama import build


class EndlessOllama(ThreadingHTTPServer):
    """Accepts a request and never finishes it, with or without sending tokens."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.started = threading.Event()
        self.disconnected = threading.Event()
        self.silent = False


class _Handler(BaseHTTPRequestHandler):
    server: EndlessOllama

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        if self.server.silent:
            self.server.started.set()
            self.connection.settimeout(10)
            with contextlib.suppress(TimeoutError):
                try:
                    closed = not self.connection.recv(1)
                except ConnectionError:
                    closed = True
                if closed:
                    self.server.disconnected.set()
            return
        part = {"model": "m", "message": {"role": "assistant", "content": "x"}, "done": False}
        deadline = time.monotonic() + 10
        try:
            while time.monotonic() < deadline:
                self.wfile.write(json.dumps(part).encode() + b"\n")
                self.wfile.flush()
                self.server.started.set()
                time.sleep(0.02)
        except OSError:
            self.server.disconnected.set()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def ollama() -> Iterator[EndlessOllama]:
    server = EndlessOllama()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("silent", [False, True], ids=["streaming", "no first token"])
@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
def test_stopped_run_closes_its_model_request(
    ollama: EndlessOllama, cancel: bool, silent: bool
) -> None:
    ollama.silent = silent
    result = AgentLoop(
        [],
        llm=build(model="m", base_url=f"http://127.0.0.1:{ollama.server_port}"),
        max_wall_seconds=0 if cancel else 2,
        should_stop=ollama.started.is_set if cancel else None,
    ).run("go")

    assert result.stopped_reason == ("cancelled" if cancel else "budget_exhausted")
    assert ollama.started.is_set()
    assert ollama.disconnected.wait(3)


class _AnsweringHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # Keeps the connection open between requests.

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        part = {"model": "m", "message": {"role": "assistant", "content": "ready"}, "done": True}
        body = json.dumps(part).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def test_streaming_works_after_a_run_with_the_same_client() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AnsweringHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm = build(model="m", base_url=f"http://127.0.0.1:{server.server_port}")

    async def stream() -> str:
        return "".join([c async for c in AgentLoop([], llm=llm, max_wall_seconds=5).astream("go")])

    try:
        for _ in range(3):
            assert AgentLoop([], llm=llm, max_wall_seconds=5).run("go").output == "ready"
            assert asyncio.run(stream()) == "ready"
    finally:
        server.shutdown()
        server.server_close()


def test_cut_off_answer_is_not_a_success() -> None:
    class CutOff:
        def bind_tools(self, schemas: object) -> CutOff:
            return self

        def invoke(self, messages: object) -> AIMessage:
            return AIMessage("Half an ans", response_metadata={"done_reason": "length"})

    result = AgentLoop([], llm=CutOff()).run("go")
    assert result.stopped_reason == "output_limit"
    assert not result.success
    assert "Half an ans" in result.output
