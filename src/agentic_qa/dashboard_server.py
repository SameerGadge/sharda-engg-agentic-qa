from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse

from agentic_qa import dashboard
from agentic_qa.enquiry_creation import cases_to_csv_text, starter_template_cases
from agentic_qa.enquiry_tests import run_enquiry_csv
from agentic_qa.server import _QuietThreadingHTTPServer, serve_fixtures


LIVE_SITE_URL = "https://sharda-engg.in"


def _starter_template_csv_text() -> str:
    return cases_to_csv_text(starter_template_cases())


def _safe_csv_filename(raw_name: str | None) -> str:
    candidate = Path(str(raw_name or "uploaded.csv")).name.strip()
    if not candidate or candidate in {".", ".."}:
        return "uploaded.csv"
    if not candidate.lower().endswith(".csv"):
        candidate += ".csv"
    return candidate


class _DashboardRequestHandler(SimpleHTTPRequestHandler):
    """Serves static dashboard files and JSON API endpoints for CSV enquiry testing."""

    def __init__(
        self,
        *args: Any,
        directory: str,
        artifacts_dir: Path,
        output_dir: Path,
        fixtures_dir: Path,
        phase1_junit: Path | None,
        run_lock: threading.Lock,
        **kwargs: Any,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.output_dir = output_dir
        self.fixtures_dir = fixtures_dir
        self.phase1_junit = phase1_junit
        self.run_lock = run_lock
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_csv_download(self, csv_text: str, filename: str) -> None:
        body = csv_text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _verify_same_origin(self) -> None:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return
        parsed = urlparse(origin)
        host = (parsed.hostname or "").lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"Rejected cross-origin request from {origin!r}.")
        req_host = (self.headers.get("Host") or "").strip()
        if req_host and parsed.netloc and parsed.netloc.lower() != req_host.lower():
            raise ValueError(f"Origin {origin!r} does not match Host {req_host!r}.")

    def _read_json_body(self) -> dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise ValueError("Content-Type must be application/json.")
        length_str = self.headers.get("Content-Length") or "0"
        length = int(length_str)
        if length <= 0 or length > 2_000_000:
            raise ValueError("Request body must be between 1 byte and 2 MB.")
        raw_bytes = self.rfile.read(length)
        if len(raw_bytes) != length:
            raise ValueError("Incomplete request body.")
        raw = raw_bytes.decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            index_file = self.output_dir / "index.html"
            if index_file.is_file():
                raw_html = index_file.read_text(encoding="utf-8")
                injected = raw_html.replace(
                    "</head>",
                    "  <script>window.__DASHBOARD_INTERACTIVE__ = true;</script>\n</head>",
                    1,
                )
                body = injected.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

        if path == "/api/enquiry/status":
            self._send_json({"interactive": True})
            return

        if path == "/api/enquiry/template":
            self._send_csv_download(_starter_template_csv_text(), "enquiry_template.csv")
            return

        if path == "/api/enquiry/results":
            results_path = self.artifacts_dir / "enquiry_tests" / "results.json"
            if results_path.is_file():
                payload = json.loads(results_path.read_text(encoding="utf-8"))
                self._send_json(payload)
            else:
                self._send_json({"results": []})
            return

        if path == "/api/enquiry/results.csv":
            csv_path = self.artifacts_dir / "enquiry_tests" / "results.csv"
            if csv_path.is_file():
                self._send_csv_download(
                    csv_path.read_text(encoding="utf-8"),
                    "enquiry_results.csv",
                )
            else:
                self._send_json(
                    {"ok": False, "error": "No enquiry CSV results found yet."},
                    status=HTTPStatus.NOT_FOUND,
                )
            return

        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/enquiry/run":
            self._handle_run()
            return
        self._send_json(
            {"ok": False, "error": f"Unknown endpoint: {path}"},
            status=HTTPStatus.NOT_FOUND,
        )

    def _handle_run(self) -> None:
        try:
            self._verify_same_origin()
            body = self._read_json_body()
            csv_text = str(body.get("csv_text") or "")
            if not csv_text.strip():
                raise ValueError("CSV content is empty. Upload or generate a CSV first.")
            target = str(body.get("target") or "fixtures").strip().lower()
            if target not in {"fixtures", "live"}:
                raise ValueError("target must be 'fixtures' or 'live'.")

            filename = _safe_csv_filename(body.get("dataset_name"))
            enquiry_dir = self.artifacts_dir / "enquiry_tests"
            uploads_dir = enquiry_dir / "uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            dataset_path = uploads_dir / filename
            dataset_path.write_text(csv_text, encoding="utf-8")

            with self.run_lock:
                url_ctx = (
                    nullcontext(LIVE_SITE_URL)
                    if target == "live"
                    else serve_fixtures(self.fixtures_dir)
                )
                with url_ctx as target_url:
                    payload = run_enquiry_csv(
                        dataset_path,
                        target_url,
                        output_dir=enquiry_dir,
                    )
                dashboard.generate_dashboard(
                    artifacts_dir=self.artifacts_dir,
                    output_dir=self.output_dir,
                    phase1_junit=self.phase1_junit,
                    append_history=False,
                )

            self._send_json({"ok": True, "payload": payload})
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def create_dashboard_server(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    fixtures_dir: Path = Path("fixtures"),
    phase1_junit: Path | None = None,
) -> _QuietThreadingHTTPServer:
    """Build static dashboard assets and return an interactive HTTP server."""
    dashboard.generate_dashboard(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        phase1_junit=phase1_junit,
        append_history=False,
    )
    run_lock = threading.Lock()
    handler = partial(
        _DashboardRequestHandler,
        directory=str(output_dir.resolve()),
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        fixtures_dir=fixtures_dir,
        phase1_junit=phase1_junit,
        run_lock=run_lock,
    )
    return _QuietThreadingHTTPServer((host, port), handler)


def serve_dashboard(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    fixtures_dir: Path = Path("fixtures"),
    phase1_junit: Path | None = None,
) -> int:
    """Serve the interactive QA dashboard until interrupted."""
    server = create_dashboard_server(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        host=host,
        port=port,
        fixtures_dir=fixtures_dir,
        phase1_junit=phase1_junit,
    )
    bound_port = server.server_address[1]
    print(f"Serving interactive QA dashboard on http://{host}:{bound_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0
