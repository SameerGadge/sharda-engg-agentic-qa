from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import sys
import threading
from typing import Iterator
from urllib.parse import urlparse

import pytest
from playwright.sync_api import ConsoleMessage, Page, Request, Response, expect


LIVE_SITE_URL = "https://sharda-engg.in"
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that ignores client-disconnect socket errors."""

    def handle_error(self, request: object, client_address: object) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="Run read-only against the live site (https://sharda-engg.in) instead of local fixtures/.",
    )
    parser.addoption(
        "--target",
        action="store",
        choices=["fixtures", "live"],
        default=None,
        help="Target to test: 'fixtures' (local mirror, default) or 'live' (https://sharda-engg.in, read-only).",
    )
    parser.addoption(
        "--fixtures-dir",
        action="store",
        default=None,
        help="Optional path to local static fixtures directory (defaults to repo fixtures/).",
    )


@pytest.fixture(scope="session")
def base_url(request: pytest.FixtureRequest) -> Iterator[str]:
    """Resolve test target from --live, --target, or --base-url (defaults to local fixtures/)."""
    live_flag = bool(request.config.getoption("--live"))
    target = request.config.getoption("--target")
    explicit_url = request.config.getoption("--base-url")
    custom_fixtures = request.config.getoption("--fixtures-dir")

    if live_flag and target == "fixtures":
        raise pytest.UsageError("Cannot combine --live with --target fixtures.")
    if (live_flag or target) and explicit_url:
        raise pytest.UsageError("Pass either --live/--target or --base-url, not both.")
    if custom_fixtures and (live_flag or target == "live" or explicit_url):
        raise pytest.UsageError("Cannot combine --fixtures-dir with --live, --target live, or --base-url.")

    if explicit_url:
        yield explicit_url.rstrip("/")
        return

    if live_flag or target == "live":
        yield LIVE_SITE_URL
        return

    fixtures_dir = Path(custom_fixtures).resolve() if custom_fixtures else FIXTURES_DIR
    if not fixtures_dir.is_dir() or not (fixtures_dir / "index.html").is_file():
        raise pytest.UsageError(
            f"Local fixtures directory (with index.html) not found at {fixtures_dir}. "
            "Pass --live or --base-url <url>."
        )

    handler = partial(_QuietHandler, directory=str(fixtures_dir))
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


def is_first_party_url(url: str, base_url: str) -> bool:
    """Return True if *url* belongs to the same host as *base_url*."""
    if not url:
        return False
    parsed = urlparse(url)
    base_parsed = urlparse(base_url)
    if parsed.scheme in {"data", "blob", "about"}:
        return False
    if not parsed.hostname or not base_parsed.hostname:
        return False
    return parsed.hostname.lower() == base_parsed.hostname.lower()


@dataclass
class FirstPartyDiagnostics:
    """Collects first-party console errors, uncaught page errors, and network failures."""

    base_url: str
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)
    http_errors: list[str] = field(default_factory=list)

    def attach(self, page: Page) -> None:
        page.on("console", self._on_console)
        page.on("pageerror", self._on_page_error)
        page.on("requestfailed", self._on_request_failed)
        page.on("response", self._on_response)

    def _on_console(self, msg: ConsoleMessage) -> None:
        if msg.type != "error":
            return
        location_url = msg.location.get("url", "") if msg.location else ""
        # Only attribute to first-party when the source URL is on the first-party host
        # (or missing while not referencing third-party domains).
        if location_url and not is_first_party_url(location_url, self.base_url):
            return
        text_lower = str(msg.text or "").lower()
        if not location_url and any(
            host in text_lower
            for host in ("google.com", "gstatic.com", "googleapis.com", "cloudflare")
        ):
            return
        self.console_errors.append(f"{msg.text} ({location_url or 'unknown'})")

    def _on_page_error(self, error: Exception) -> None:
        stack = str(getattr(error, "stack", "") or "")
        text = f"{error}\n{stack}"
        urls = re.findall(r"https?://[^\s)\"'<>]+", text)
        if urls and not any(is_first_party_url(u, self.base_url) for u in urls):
            return
        if not urls and any(
            host in text.lower()
            for host in ("google.com", "gstatic.com", "googleapis.com", "cloudflare")
        ):
            return
        self.page_errors.append(str(error))

    def _on_request_failed(self, request: Request) -> None:
        if not is_first_party_url(request.url, self.base_url):
            return
        # Ignore aborted navigations/prefetches triggered by test teardown
        failure = request.failure or "unknown"
        if "ERR_ABORTED" in failure:
            return
        self.failed_requests.append(f"{request.method} {request.url}: {failure}")

    def _on_response(self, response: Response) -> None:
        if not is_first_party_url(response.url, self.base_url):
            return
        if response.status >= 400:
            self.http_errors.append(f"{response.status} {response.url}")

    def assert_clean(self) -> None:
        assert not self.console_errors, f"First-party console errors: {self.console_errors}"
        assert not self.page_errors, f"Uncaught page errors: {self.page_errors}"
        assert not self.failed_requests, f"First-party failed requests: {self.failed_requests}"
        assert not self.http_errors, f"First-party HTTP >= 400 responses: {self.http_errors}"


@pytest.fixture
def page(page: Page) -> Iterator[Page]:
    """Optionally tighten Playwright action/expect timeouts for local benchmark runs."""
    fast_ms = os.environ.get("QA_FAST_TIMEOUT_MS")
    overridden = False
    if fast_ms:
        try:
            ms = int(fast_ms)
        except ValueError as exc:
            raise pytest.UsageError(f"Invalid QA_FAST_TIMEOUT_MS={fast_ms!r}: must be a positive integer.") from exc
        if ms <= 0:
            raise pytest.UsageError(f"Invalid QA_FAST_TIMEOUT_MS={fast_ms!r}: must be > 0.")
        page.set_default_timeout(ms)
        page.set_default_navigation_timeout(max(ms, 15000))
        expect.set_options(timeout=ms)
        overridden = True
    try:
        yield page
    finally:
        if overridden:
            expect.set_options(timeout=5000)


@pytest.fixture
def diagnostics(page: Page, base_url: str) -> FirstPartyDiagnostics:
    """Attach first-party console/network diagnostics to *page*."""
    diag = FirstPartyDiagnostics(base_url=base_url)
    diag.attach(page)
    return diag


@pytest.fixture
def home_page(page: Page, base_url: str, diagnostics: FirstPartyDiagnostics) -> Page:
    """Navigate to *base_url* using load state (never networkidle)."""
    page.goto(base_url, wait_until="load")
    return page
