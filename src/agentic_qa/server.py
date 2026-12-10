from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
from pathlib import Path
import socket
import sys
import threading
from typing import Any, Iterator


class _QuietHandler(SimpleHTTPRequestHandler):
    """Static file handler that suppresses per-request stdout noise."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that ignores client-disconnect socket errors."""

    def handle_error(self, request: object, client_address: object) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class _QuietThreadingHTTPServerV6(_QuietThreadingHTTPServer):
    """IPv6 variant of _QuietThreadingHTTPServer for binds such as `::1`."""

    address_family = socket.AF_INET6


def create_quiet_http_server(
    host: str,
    port: int,
    handler: Any,
) -> _QuietThreadingHTTPServer:
    """Create an IPv4 or IPv6 quiet ThreadingHTTPServer matching *host*."""
    clean_host = host.strip().strip("[]")
    is_ipv6 = False
    if clean_host:
        try:
            is_ipv6 = ipaddress.ip_address(clean_host).version == 6
        except ValueError:
            is_ipv6 = ":" in clean_host
    server_cls = _QuietThreadingHTTPServerV6 if is_ipv6 else _QuietThreadingHTTPServer
    return server_cls((clean_host or host, port), handler)


@contextmanager
def serve_fixtures(fixtures_dir: str | Path) -> Iterator[str]:
    """Serve *fixtures_dir* over 127.0.0.1 on an ephemeral port and yield base URL."""
    directory = Path(fixtures_dir).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Fixtures directory does not exist: {directory}")
    if not (directory / "index.html").is_file():
        raise FileNotFoundError(f"Missing index.html in fixtures directory: {directory}")

    handler = partial(_QuietHandler, directory=str(directory))
    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
