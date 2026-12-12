"""Local HTTP origin for deterministic interrupted and concurrent transfers."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

Responder = Callable[[BaseHTTPRequestHandler], None]


class Origin:
    def __init__(self):
        self.requests: list[tuple[str, str | None]] = []
        self.routes: dict[str, deque[Responder | bytes | int]] = {}
        self.lock = threading.Lock()
        origin = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self):
                with origin.lock:
                    origin.requests.append((self.path, self.headers.get("Range")))
                    route = origin.routes.get(self.path)
                    reply = (
                        (route.popleft() if len(route) > 1 else route[0])
                        if route
                        else 404
                    )
                if isinstance(reply, int):
                    self.send_error(reply)
                elif isinstance(reply, bytes):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(reply)))
                    self.end_headers()
                    self.wfile.write(reply)
                else:
                    reply(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def route(self, path: str, *replies: Responder | bytes | int) -> str:
        self.routes[path] = deque(replies)
        return self.url + path


@pytest.fixture
def origin() -> Iterator[Origin]:
    source = Origin()
    thread = threading.Thread(
        target=source.server.serve_forever, args=(0.02,), daemon=True
    )
    thread.start()
    try:
        yield source
    finally:
        source.server.shutdown()
        source.server.server_close()
        thread.join(timeout=3)
