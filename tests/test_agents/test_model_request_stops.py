"""A model request must end with the run that started it."""

from __future__ import annotations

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
    """Generates tokens until the client disconnects."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.started = threading.Event()
        self.disconnected = threading.Event()


class _Handler(BaseHTTPRequestHandler):
    server: EndlessOllama

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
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


@pytest.mark.parametrize("cancel", [False, True])
def test_stopped_run_closes_its_model_request(ollama: EndlessOllama, cancel: bool) -> None:
    result = AgentLoop(
        [],
        llm=build(model="m", base_url=f"http://127.0.0.1:{ollama.server_port}"),
        max_wall_seconds=0 if cancel else 2,
        should_stop=ollama.started.is_set if cancel else None,
    ).run("go")

    assert result.stopped_reason == ("cancelled" if cancel else "budget_exhausted")
    assert ollama.started.is_set()
    assert ollama.disconnected.wait(3)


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
