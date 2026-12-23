"""A streamed response reaches the caller event by event, not in 8 KB batches.

The server sends the next event only after the client has received the previous
one: a transport that waits to fill a buffer never gets the first event and the
test fails on the server's wait instead of hanging.
"""
import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from modmex_ai.http import AsyncHttpClient
from modmex_ai.http.client import HttpClient

EVENTS = [f'data: {{"n":{n}}}\n\n'.encode() for n in range(3)]
WAIT = 3.0


class _Server:
    def __init__(self):
        self.received = [threading.Event() for _ in EVENTS]
        self.timed_out = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                return None

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length") or 0))
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                for event, received in zip(EVENTS, server.received):
                    self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                    self.wfile.flush()
                    if not received.wait(WAIT):
                        server.timed_out = True
                        break
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/"

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_args):
        for received in self.received:
            received.set()
        self.http.shutdown()
        self.http.server_close()

    def got(self, chunks):
        """Tell the server which events the client already holds."""
        data = b"".join(chunks)
        for event, received in zip(EVENTS, self.received):
            if data.count(event):
                received.set()


def test_sync_stream_yields_each_event_as_it_arrives():
    with _Server() as server:
        chunks = []
        for chunk in HttpClient(timeout=10).post_json_stream(server.url, data={}):
            chunks.append(chunk)
            server.got(chunks)
    assert not server.timed_out
    assert b"".join(chunks) == b"".join(EVENTS)


def test_async_stream_yields_each_event_as_it_arrives():
    pytest.importorskip("httpx")

    async def run():
        chunks = []
        client = AsyncHttpClient(timeout=10)
        try:
            async for chunk in client.post_json_stream(server.url, data={}):
                chunks.append(chunk)
                server.got(chunks)
        finally:
            await client.close()
        return chunks

    with _Server() as server:
        chunks = asyncio.run(run())
    assert not server.timed_out
    assert b"".join(chunks) == b"".join(EVENTS)


def test_async_stream_still_caps_a_chunk_at_chunk_size(monkeypatch):
    class Response:
        status_code = 200
        headers = {}

        async def aiter_bytes(self, chunk_size=None):
            assert chunk_size is None
            yield b"abcdefghij"

    async def post(self, *_args, **_kwargs):
        yield Response()

    monkeypatch.setattr(AsyncHttpClient, "_post", post)

    async def run():
        return [c async for c in AsyncHttpClient().post_json_stream("https://x.test", chunk_size=4)]

    assert asyncio.run(run()) == [b"abcd", b"efgh", b"ij"]
