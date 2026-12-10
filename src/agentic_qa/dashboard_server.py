from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import uuid

from agentic_qa import dashboard
from agentic_qa.enquiry_creation import cases_to_csv_text, starter_template_cases
from agentic_qa.enquiry_dashboard import generate_enquiry_lab
from agentic_qa.enquiry_tests import load_enquiry_csv_text, load_enquiry_history, run_enquiry_csv
from agentic_qa.server import _QuietThreadingHTTPServer, create_quiet_http_server, serve_fixtures
from agentic_qa.utils import IST, LIVE_SITE_URL, atomic_write_text, read_json_if_exists


class _ForbiddenError(Exception):
    """Raised when a request fails Host/Origin/Sec-Fetch-Site validation."""


def _format_bind_url(host: str, port: int) -> str:
    clean = host.strip().strip("[]") or "127.0.0.1"
    display = f"[{clean}]" if ":" in clean else clean
    return f"http://{display}:{port}/"


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _starter_template_csv_text() -> str:
    return cases_to_csv_text(starter_template_cases())


def _safe_csv_filename(raw_name: str | None) -> str:
    # Strip both POSIX and Windows path separators, quotes, and control chars; cap length below POSIX NAME_MAX.
    normalized = str(raw_name or "uploaded.csv").replace("\\", "/")
    candidate = Path(normalized).name.strip()
    candidate = re.sub(r'[\x00-\x1f\x7f"<>:|?*]+', "_", candidate).strip(". ")
    if not candidate or candidate in {".", ".."}:
        return "uploaded.csv"
    stem = candidate[:-4] if candidate.lower().endswith(".csv") else candidate
    stem = _truncate_utf8_bytes(stem, 120).strip(". ") or "uploaded"
    return f"{stem}.csv"


def _unique_csv_path(directory: Path, filename: str, content: str | None = None) -> Path:
    """Return a non-clobbering path inside *directory* for *filename*.

    Reuses *directory / filename* if it does not exist yet or already has identical *content*;
    otherwise appends a timestamp + short UUID suffix so earlier history links stay intact.
    """
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    if content is not None:
        try:
            if candidate.read_text(encoding="utf-8") == content:
                return candidate
        except OSError:
            pass
    stem = candidate.stem
    suffix = candidate.suffix or ".csv"
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    return directory / f"{stem}_{stamp}_{uuid.uuid4().hex[:6]}{suffix}"


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_ALLOWED_STATIC_SUFFIXES = frozenset(
    {".html", ".json", ".csv", ".pdf", ".css", ".js", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".txt"}
)
MAX_INTERACTIVE_CSV_ROWS = 500
REQUEST_SOCKET_TIMEOUT_SECONDS = 30.0


def _allowed_hosts_for_bind(host: str) -> frozenset[str]:
    clean = host.strip().strip("[]").lower()
    if clean in _LOOPBACK_HOSTS or not clean:
        return _LOOPBACK_HOSTS
    return _LOOPBACK_HOSTS | {clean}


def _validate_generation_params(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("generation_params must be a JSON object.")
    clean: dict[str, Any] = {}
    for list_key in ("indic_languages", "edge_cases"):
        if list_key in raw and raw[list_key] is not None:
            val = raw[list_key]
            if not isinstance(val, list) or len(val) > 50 or not all(
                isinstance(item, str) and len(item) <= 100 for item in val
            ):
                raise ValueError(f"generation_params.{list_key} must be a list of strings (max 50 items).")
            cleaned_items = [item.strip() for item in val if item.strip()]
            if cleaned_items:
                clean[list_key] = cleaned_items
    if "model" in raw and raw["model"] is not None:
        model_val = raw["model"]
        if not isinstance(model_val, str) or len(model_val) > 200:
            raise ValueError("generation_params.model must be a string (max 200 chars).")
        if model_val.strip():
            clean["model"] = model_val.strip()
    return clean


class _DashboardRequestHandler(SimpleHTTPRequestHandler):
    """Serves static dashboard files and JSON API endpoints for CSV & synthetic enquiry testing."""

    default_page: str = "index.html"
    ensure_main_dashboard: bool = True
    allowed_hosts: frozenset[str] = _LOOPBACK_HOSTS
    enquiry_lab_href: str = "enquiry_lab.html"
    main_dashboard_href: str | None = None

    def __init__(
        self,
        *args: Any,
        directory: str,
        artifacts_dir: Path,
        output_dir: Path,
        fixtures_dir: Path,
        phase1_junit: Path | None,
        run_lock: threading.Lock,
        render_lock: threading.Lock | None = None,
        default_page: str = "index.html",
        ensure_main_dashboard: bool = True,
        allowed_hosts: frozenset[str] | None = None,
        enquiry_lab_href: str = "enquiry_lab.html",
        main_dashboard_href: str | None = None,
        fingerprint_cache: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.output_dir = output_dir
        self.fixtures_dir = fixtures_dir
        self.phase1_junit = phase1_junit
        self.run_lock = run_lock
        self.render_lock = render_lock or run_lock
        self.default_page = default_page
        self.ensure_main_dashboard = ensure_main_dashboard
        self.allowed_hosts = allowed_hosts if allowed_hosts is not None else _LOOPBACK_HOSTS
        self.enquiry_lab_href = enquiry_lab_href
        self.main_dashboard_href = main_dashboard_href
        self.fingerprint_cache = fingerprint_cache
        super().__init__(*args, directory=directory, **kwargs)

    def setup(self) -> None:
        try:
            self.request.settimeout(REQUEST_SOCKET_TIMEOUT_SECONDS)
        except OSError:
            pass
        super().setup()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )
        super().end_headers()

    def _allowed_host_set(self) -> frozenset[str]:
        return getattr(self, "allowed_hosts", _LOOPBACK_HOSTS)

    def _verify_host_header(self) -> None:
        get_all = getattr(self.headers, "get_all", None)
        if callable(get_all):
            host_vals = get_all("Host") or []
            if len(host_vals) > 1:
                raise _ForbiddenError("Rejected request with duplicate Host headers.")
            req_host = (host_vals[0] if host_vals else "").strip()
        else:
            req_host = (self.headers.get("Host") or "").strip()
        if not req_host:
            return
        if any(ch in req_host for ch in ("@", "/", "?", "#", " ", "\t", "\r", "\n")):
            raise _ForbiddenError(f"Rejected request with malformed Host header {req_host!r}.")
        try:
            parsed = urlparse(f"http://{req_host}")
            _ = parsed.port  # Validates numeric port range (0..65535) if present.
            hostname = (parsed.hostname or "").lower()
        except ValueError as exc:
            raise _ForbiddenError(f"Rejected request with invalid Host header {req_host!r}.") from exc
        if not hostname or hostname not in self._allowed_host_set():
            raise _ForbiddenError(f"Rejected request with disallowed Host header {req_host!r}.")

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def _send_csv_download(self, csv_text: str, filename: str) -> None:
        body = csv_text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def _verify_same_origin(self) -> None:
        self._verify_host_header()
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            raise _ForbiddenError("Rejected cross-site request.")
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return
        try:
            parsed = urlparse(origin)
            _ = parsed.port
            scheme = parsed.scheme.lower()
            host = (parsed.hostname or "").lower()
        except ValueError as exc:
            raise _ForbiddenError(f"Rejected malformed Origin header {origin!r}.") from exc
        if scheme not in {"http", "https"}:
            raise _ForbiddenError(f"Rejected origin with disallowed scheme {origin!r}.")
        if host not in self._allowed_host_set():
            raise _ForbiddenError(f"Rejected cross-origin request from {origin!r}.")
        req_host = (self.headers.get("Host") or "").strip()
        if not req_host:
            raise _ForbiddenError("Rejected request with Origin header but missing Host header.")
        if parsed.netloc and parsed.netloc.lower() != req_host.lower():
            raise _ForbiddenError(f"Origin {origin!r} does not match Host {req_host!r}.")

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

        def _reject_nonfinite(tok: str) -> Any:
            raise ValueError(f"Non-standard JSON numeric constant not allowed: {tok!r}.")

        data = json.loads(raw, parse_constant=_reject_nonfinite)
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object.")
        return data

    def _serve_interactive_html(self, html_file: Path) -> bool:
        try:
            if not html_file.is_file():
                return False
            raw_html = html_file.read_text(encoding="utf-8")
        except (OSError, ValueError):
            return False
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
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)
        return True

    def _serve_static_file(self, url_path: str) -> None:
        rel = unquote(url_path).lstrip("/")
        if not rel or "\x00" in rel:
            self._send_json({"ok": False, "error": "Not found."}, status=HTTPStatus.NOT_FOUND)
            return
        parts = Path(rel).parts
        if any(p in {".", ".."} or p.startswith(".") for p in parts):
            self._send_json({"ok": False, "error": "Not found."}, status=HTTPStatus.NOT_FOUND)
            return
        root = self.output_dir.resolve()
        try:
            candidate = (root / rel).resolve()
        except (OSError, ValueError):
            self._send_json({"ok": False, "error": "Not found."}, status=HTTPStatus.NOT_FOUND)
            return
        if (
            not candidate.is_relative_to(root)
            or not candidate.is_file()
            or candidate.suffix.lower() not in _ALLOWED_STATIC_SUFFIXES
        ):
            self._send_json({"ok": False, "error": "Not found."}, status=HTTPStatus.NOT_FOUND)
            return
        try:
            body = candidate.read_bytes()
        except OSError:
            self._send_json({"ok": False, "error": "Could not read file."}, status=HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(candidate.name)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def _resolved_main_dashboard_href(self) -> str | None:
        explicit = getattr(self, "main_dashboard_href", None)
        if explicit is not None:
            return explicit
        return "index.html" if (self.output_dir / "index.html").is_file() else None

    def _resolved_enquiry_lab_href(self) -> str:
        return getattr(self, "enquiry_lab_href", "enquiry_lab.html")

    def _resolved_phase1_junit(self) -> Path | None:
        if self.phase1_junit is not None:
            return self.phase1_junit
        default_junit = self.artifacts_dir / "phase1" / "junit.xml"
        return default_junit if default_junit.is_file() else None

    def _artifact_candidates(self, include_main: bool) -> list[Path]:
        candidates: list[Path] = [
            self.artifacts_dir / "enquiry_tests" / "results.json",
            self.artifacts_dir / "enquiry_tests" / "history.json",
        ]
        if include_main:
            candidates.extend(
                [
                    self.artifacts_dir / "phase2a" / "summary.json",
                    self.artifacts_dir / "phase2a" / "test_plan.json",
                    self.artifacts_dir / "phase2a" / "execution.json",
                    self.artifacts_dir / "phase2a" / "triage.json",
                    self.artifacts_dir / "phase2b" / "phase2b_summary.json",
                    self.artifacts_dir / "phase2b" / "a11y_report.json",
                    self.artifacts_dir / "phase2b" / "visual_review.json",
                    self.artifacts_dir / "phase2b" / "personas_report.json",
                    self.artifacts_dir / "phase3" / "benchmark_results.json",
                ]
            )
            p1_junit = self._resolved_phase1_junit()
            if p1_junit is not None:
                candidates.append(p1_junit)
            p3_dir = self.artifacts_dir / "phase3"
            if p3_dir.is_dir():
                try:
                    for sub in sorted(p3_dir.iterdir()):
                        if sub.is_dir():
                            candidates.append(sub / "phase1_junit.xml")
                            candidates.append(sub / "phase2a" / "execution.json")
                            candidates.append(sub / "phase2a" / "triage.json")
                except OSError:
                    pass
        return candidates

    def _latest_artifact_mtime(self, include_main: bool) -> float:
        latest = 0.0
        for p in self._artifact_candidates(include_main):
            try:
                if p.is_file():
                    latest = max(latest, p.stat().st_mtime)
            except OSError:
                continue
        return latest

    def _artifact_fingerprint(self, include_main: bool) -> tuple[tuple[str, bool, int, int], ...]:
        items: list[tuple[str, bool, int, int]] = []
        for p in self._artifact_candidates(include_main):
            try:
                if p.is_file():
                    st = p.stat()
                    items.append((str(p), True, st.st_mtime_ns, st.st_size))
                else:
                    items.append((str(p), False, 0, 0))
            except OSError:
                items.append((str(p), False, 0, 0))
        return tuple(items)

    def _get_render_lock(self) -> threading.Lock:
        return getattr(self, "render_lock", self.run_lock)

    def _ensure_fresh_page(self, target_file: Path, *, is_lab: bool) -> None:
        include_main = not is_lab
        fp_cache: dict[str, Any] | None = getattr(self, "fingerprint_cache", None)
        cache_key = "lab" if is_lab else "main"
        current_fp = self._artifact_fingerprint(include_main)
        try:
            file_mtime = target_file.stat().st_mtime if target_file.is_file() else -1.0
        except OSError:
            file_mtime = -1.0
        if (
            file_mtime >= 0.0
            and self._latest_artifact_mtime(include_main) <= file_mtime
            and (fp_cache is None or fp_cache.get(cache_key) == current_fp)
        ):
            return
        with self._get_render_lock():
            current_fp = self._artifact_fingerprint(include_main)
            try:
                file_mtime = target_file.stat().st_mtime if target_file.is_file() else -1.0
            except OSError:
                file_mtime = -1.0
            if (
                file_mtime >= 0.0
                and self._latest_artifact_mtime(include_main) <= file_mtime
                and (fp_cache is None or fp_cache.get(cache_key) == current_fp)
            ):
                return
            if is_lab:
                generate_enquiry_lab(
                    artifacts_dir=self.artifacts_dir,
                    output_path=target_file,
                    main_dashboard_href=self._resolved_main_dashboard_href(),
                )
            elif getattr(self, "ensure_main_dashboard", True):
                dashboard.generate_dashboard(
                    artifacts_dir=self.artifacts_dir,
                    output_dir=self.output_dir,
                    phase1_junit=self._resolved_phase1_junit(),
                    append_history=False,
                    enquiry_lab_href=self._resolved_enquiry_lab_href(),
                )
            if fp_cache is not None:
                fp_cache[cache_key] = current_fp

    def _refresh_pages(self) -> None:
        render_lock = self._get_render_lock()
        acquired_separate = render_lock is not self.run_lock
        lock_ctx = render_lock if acquired_separate else nullcontext()
        fp_cache: dict[str, Any] | None = getattr(self, "fingerprint_cache", None)
        with lock_ctx:
            if getattr(self, "ensure_main_dashboard", True):
                fp_main = self._artifact_fingerprint(True) if fp_cache is not None else None
                fp_lab = self._artifact_fingerprint(False) if fp_cache is not None else None
                dashboard.generate_dashboard(
                    artifacts_dir=self.artifacts_dir,
                    output_dir=self.output_dir,
                    phase1_junit=self._resolved_phase1_junit(),
                    append_history=False,
                    enquiry_lab_href=self._resolved_enquiry_lab_href(),
                )
                if fp_cache is not None:
                    fp_cache["main"] = fp_main
                    fp_cache["lab"] = fp_lab
                return
            fp_lab = self._artifact_fingerprint(False) if fp_cache is not None else None
            generate_enquiry_lab(
                artifacts_dir=self.artifacts_dir,
                output_path=self.output_dir / "enquiry_lab.html",
                main_dashboard_href=self._resolved_main_dashboard_href(),
            )
            if fp_cache is not None:
                fp_cache["lab"] = fp_lab

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_get_or_head(head_only=True)

    def do_GET(self) -> None:  # noqa: N802
        self._handle_get_or_head(head_only=False)

    def _handle_get_or_head(self, *, head_only: bool) -> None:
        self._head_only = head_only
        try:
            self._verify_host_header()
        except (_ForbiddenError, ValueError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
            return

        parsed = urlparse(self.path)
        path = parsed.path
        default_page = getattr(self, "default_page", "index.html")
        if path == "/":
            target_file = self.output_dir / default_page
            self._ensure_fresh_page(target_file, is_lab=(default_page == "enquiry_lab.html"))
            if self._serve_interactive_html(target_file):
                return

        if path == "/index.html":
            index_file = self.output_dir / "index.html"
            if getattr(self, "ensure_main_dashboard", True):
                self._ensure_fresh_page(index_file, is_lab=False)
            if self._serve_interactive_html(index_file):
                return

        if path in {"/enquiry-lab", "/enquiry-lab.html", "/enquiry_lab.html"}:
            lab_file = self.output_dir / "enquiry_lab.html"
            self._ensure_fresh_page(lab_file, is_lab=True)
            if self._serve_interactive_html(lab_file):
                return

        if path == "/api/enquiry/status":
            self._send_json({"interactive": True})
            return

        if path == "/api/enquiry/template":
            self._send_csv_download(_starter_template_csv_text(), "enquiry_template.csv")
            return

        if path == "/api/enquiry/results":
            results_path = self.artifacts_dir / "enquiry_tests" / "results.json"
            payload = read_json_if_exists(results_path) or {"results": []}
            self._send_json(payload)
            return

        if path == "/api/enquiry/results.csv":
            csv_path = self.artifacts_dir / "enquiry_tests" / "results.csv"
            if csv_path.is_file():
                try:
                    csv_body = csv_path.read_text(encoding="utf-8")
                except (OSError, ValueError):
                    self._send_json(
                        {"ok": False, "error": "Could not read enquiry CSV results."},
                        status=HTTPStatus.NOT_FOUND,
                    )
                    return
                self._send_csv_download(csv_body, "enquiry_results.csv")
            else:
                self._send_json(
                    {"ok": False, "error": "No enquiry CSV results found yet."},
                    status=HTTPStatus.NOT_FOUND,
                )
            return

        if path == "/api/enquiry/history":
            enquiry_dir = self.artifacts_dir / "enquiry_tests"
            self._send_json({"runs": load_enquiry_history(enquiry_dir)})
            return

        if path == "/api/enquiry/dataset":
            qs = parse_qs(parsed.query)
            rel_name = str((qs.get("name") or [""])[0]).strip()
            enquiry_dir = self.artifacts_dir / "enquiry_tests"
            allowed_dirs = {
                (enquiry_dir / "generated").resolve(),
                (enquiry_dir / "uploads").resolve(),
            }
            try:
                candidate = (enquiry_dir / rel_name).resolve() if rel_name else None
                is_valid = (
                    bool(rel_name)
                    and candidate is not None
                    and candidate.suffix.lower() == ".csv"
                    and candidate.is_file()
                    and candidate.parent in allowed_dirs
                )
                csv_text = candidate.read_text(encoding="utf-8") if (is_valid and candidate is not None) else None
            except (OSError, ValueError):
                is_valid = False
                csv_text = None
            if not is_valid or csv_text is None:
                self._send_json(
                    {"ok": False, "error": "Dataset not found or outside allowed directory."},
                    status=HTTPStatus.NOT_FOUND,
                )
                return
            self._send_json(
                {
                    "ok": True,
                    "dataset": rel_name,
                    "csv_text": csv_text,
                }
            )
            return

        self._serve_static_file(path)

    def do_POST(self) -> None:  # noqa: N802
        self._head_only = False
        try:
            self._verify_host_header()
        except (_ForbiddenError, ValueError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
            return
        path = urlparse(self.path).path
        if path == "/api/enquiry/prompt":
            self._handle_prompt()
            return
        if path == "/api/enquiry/generate":
            self._handle_generate()
            return
        if path == "/api/enquiry/run":
            self._handle_run()
            return
        self._send_json(
            {"ok": False, "error": f"Unknown endpoint: {path}"},
            status=HTTPStatus.NOT_FOUND,
        )

    def _validate_synthetic_bounds(self, body: dict[str, Any]) -> None:
        for list_key in ("indic_languages", "edge_cases"):
            val = body.get(list_key)
            if isinstance(val, list):
                if len(val) > 50 or any(not isinstance(item, str) or len(item) > 100 for item in val):
                    raise ValueError(f"{list_key} must be a list of strings (max 50 items, 100 chars each).")
            elif isinstance(val, str) and len(val) > 2000:
                raise ValueError(f"{list_key} exceeds maximum length.")
        raw_model = body.get("model")
        if raw_model is not None and (not isinstance(raw_model, str) or len(raw_model) > 200):
            raise ValueError("model must be a string (max 200 chars).")

    def _handle_prompt(self) -> None:
        try:
            self._verify_same_origin()
            body = self._read_json_body()
            self._validate_synthetic_bounds(body)
            from agentic_qa.enquiry_synthetic import build_synthetic_prompt

            prompt = build_synthetic_prompt(
                row_count=body.get("row_count", 20),
                indic_languages=body.get("indic_languages"),
                edge_cases=body.get("edge_cases"),
                extra_instructions=str(body.get("extra_instructions") or ""),
            )
            self._send_json({"ok": True, "prompt": prompt})
        except _ForbiddenError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_generate(self) -> None:
        from agentic_qa.enquiry_synthetic import (
            DEFAULT_TEMPERATURE,
            ModelOutputError,
            generate_synthetic_cases,
            validate_temperature,
        )

        try:
            self._verify_same_origin()
            body = self._read_json_body()
            self._validate_synthetic_bounds(body)

            raw_model = body.get("model")
            resolved_model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None

            temp_val = body.get("temperature")
            resolved_temp = (
                DEFAULT_TEMPERATURE
                if temp_val is None or temp_val == ""
                else validate_temperature(temp_val)
            )

            enquiry_dir = self.artifacts_dir / "enquiry_tests"
            generated_dir = enquiry_dir / "generated"
            raw_name = body.get("dataset_name")
            if raw_name:
                base_filename = _safe_csv_filename(str(raw_name))
            else:
                base_filename = f"synthetic_{datetime.now(IST).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.csv"

            with self.run_lock:
                generated_dir.mkdir(parents=True, exist_ok=True)
                out_path = _unique_csv_path(generated_dir, base_filename)
                filename = out_path.name
                rel_label = f"generated/{filename}"
                res = generate_synthetic_cases(
                    row_count=body.get("row_count", 20),
                    indic_languages=body.get("indic_languages"),
                    edge_cases=body.get("edge_cases"),
                    extra_instructions=str(body.get("extra_instructions") or ""),
                    model_name=resolved_model,
                    temperature=resolved_temp,
                    output_path=out_path,
                    history_dir=enquiry_dir,
                    dataset_label=rel_label,
                )
                self._refresh_pages()

            payload = res.to_dict()
            payload["dataset_filename"] = filename
            payload["dataset_relpath"] = rel_label
            self._send_json(
                {
                    "ok": True,
                    "payload": payload,
                    "history": load_enquiry_history(enquiry_dir),
                }
            )
        except _ForbiddenError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except ModelOutputError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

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

            base_filename = _safe_csv_filename(body.get("dataset_name"))
            enquiry_dir = self.artifacts_dir / "enquiry_tests"
            uploads_dir = enquiry_dir / "uploads"

            gen_params = _validate_generation_params(body.get("generation_params"))

            # Validate CSV structure and enforce interactive row cap BEFORE persisting to disk.
            parsed_cases = load_enquiry_csv_text(csv_text, source_name=base_filename)
            if len(parsed_cases) > MAX_INTERACTIVE_CSV_ROWS:
                raise ValueError(
                    f"CSV dataset has {len(parsed_cases)} rows; interactive runs are capped at "
                    f"{MAX_INTERACTIVE_CSV_ROWS} rows (use `agentic-enquiry-test run` CLI for larger files)."
                )

            with self.run_lock:
                uploads_dir.mkdir(parents=True, exist_ok=True)
                dataset_path = _unique_csv_path(uploads_dir, base_filename, content=csv_text)
                atomic_write_text(dataset_path, csv_text)
                run_params: dict[str, Any] = {
                    "target_mode": target,
                    "dataset": f"uploads/{dataset_path.name}",
                }
                run_params.update(gen_params)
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
                        run_params=run_params,
                    )
                self._refresh_pages()

            self._send_json(
                {
                    "ok": True,
                    "payload": payload,
                    "history": load_enquiry_history(enquiry_dir),
                }
            )
        except _ForbiddenError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_dashboard_server(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    fixtures_dir: Path = Path("fixtures"),
    phase1_junit: Path | None = None,
    default_page: str = "index.html",
    ensure_main_dashboard: bool = True,
    run_lock: threading.Lock | None = None,
    render_lock: threading.Lock | None = None,
    enquiry_lab_href: str = "enquiry_lab.html",
    main_dashboard_href: str | None = None,
    skip_initial_build: bool = False,
) -> _QuietThreadingHTTPServer:
    """Build dashboard assets and return an interactive HTTP server."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not skip_initial_build:
        if ensure_main_dashboard:
            dashboard.generate_dashboard(
                artifacts_dir=artifacts_dir,
                output_dir=output_dir,
                phase1_junit=phase1_junit,
                append_history=False,
                enquiry_lab_href=enquiry_lab_href,
            )
        else:
            resolved_main_href = (
                main_dashboard_href
                if main_dashboard_href is not None
                else ("index.html" if (output_dir / "index.html").is_file() else None)
            )
            generate_enquiry_lab(
                artifacts_dir=artifacts_dir,
                output_path=output_dir / "enquiry_lab.html",
                main_dashboard_href=resolved_main_href,
            )
    active_run_lock = run_lock or threading.Lock()
    active_render_lock = render_lock or threading.Lock()
    fingerprint_cache: dict[str, Any] = {}
    handler = partial(
        _DashboardRequestHandler,
        directory=str(output_dir.resolve()),
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        fixtures_dir=fixtures_dir,
        phase1_junit=phase1_junit,
        run_lock=active_run_lock,
        render_lock=active_render_lock,
        default_page=default_page,
        ensure_main_dashboard=ensure_main_dashboard,
        allowed_hosts=_allowed_hosts_for_bind(host),
        enquiry_lab_href=enquiry_lab_href,
        main_dashboard_href=main_dashboard_href,
        fingerprint_cache=fingerprint_cache,
    )
    return create_quiet_http_server(host, port, handler)


def create_enquiry_lab_server(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8010,
    fixtures_dir: Path = Path("fixtures"),
    run_lock: threading.Lock | None = None,
    render_lock: threading.Lock | None = None,
    main_dashboard_href: str | None = None,
    skip_initial_build: bool = False,
) -> _QuietThreadingHTTPServer:
    """Build standalone Enquiry Lab assets and return an interactive HTTP server."""
    return create_dashboard_server(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        host=host,
        port=port,
        fixtures_dir=fixtures_dir,
        phase1_junit=None,
        default_page="enquiry_lab.html",
        ensure_main_dashboard=False,
        run_lock=run_lock,
        render_lock=render_lock,
        main_dashboard_href=main_dashboard_href,
        skip_initial_build=skip_initial_build,
    )


def serve_enquiry_lab(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8010,
    fixtures_dir: Path = Path("fixtures"),
) -> int:
    """Serve the standalone Enquiry Lab dashboard until interrupted."""
    try:
        server = create_enquiry_lab_server(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            host=host,
            port=port,
            fixtures_dir=fixtures_dir,
        )
    except OSError as exc:
        print(f"Could not start Enquiry Lab server on {host}:{port}: {exc}", file=sys.stderr)
        return 1
    bound_port = server.server_address[1]
    print(f"Serving Enquiry Lab dashboard on {_format_bind_url(host, bound_port)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Enquiry Lab server.", flush=True)
    finally:
        server.server_close()
    return 0


def serve_dashboard(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    fixtures_dir: Path = Path("fixtures"),
    phase1_junit: Path | None = None,
    skip_initial_build: bool = False,
) -> int:
    """Serve the interactive QA dashboard until interrupted."""
    try:
        server = create_dashboard_server(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            host=host,
            port=port,
            fixtures_dir=fixtures_dir,
            phase1_junit=phase1_junit,
            skip_initial_build=skip_initial_build,
        )
    except OSError as exc:
        print(f"Could not start QA dashboard server on {host}:{port}: {exc}", file=sys.stderr)
        return 1
    bound_port = server.server_address[1]
    print(f"Serving interactive QA dashboard on {_format_bind_url(host, bound_port)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.server_close()
    return 0


def serve_dashboards(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    lab_output_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    lab_port: int = 8010,
    fixtures_dir: Path = Path("fixtures"),
    phase1_junit: Path | None = None,
) -> int:
    """Serve both the Main QA Dashboard and Standalone Enquiry Lab until interrupted."""
    if port != 0 and port == lab_port:
        print(
            f"Error: Main dashboard port ({port}) and Enquiry Lab port ({lab_port}) must differ.",
            file=sys.stderr,
        )
        return 2
    resolved_lab_dir = lab_output_dir or (artifacts_dir / "enquiry_lab")
    if output_dir.resolve() == resolved_lab_dir.resolve():
        print(
            "Error: Main dashboard output_dir and Enquiry Lab lab_output_dir must be distinct directories.",
            file=sys.stderr,
        )
        return 2

    shared_run_lock = threading.Lock()
    shared_render_lock = threading.Lock()

    try:
        main_server = create_dashboard_server(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            host=host,
            port=port,
            fixtures_dir=fixtures_dir,
            phase1_junit=phase1_junit,
            run_lock=shared_run_lock,
            render_lock=shared_render_lock,
            skip_initial_build=True,
        )
    except OSError as exc:
        print(f"Could not start Main QA Dashboard on {host}:{port}: {exc}", file=sys.stderr)
        return 1

    try:
        lab_server = create_enquiry_lab_server(
            artifacts_dir=artifacts_dir,
            output_dir=resolved_lab_dir,
            host=host,
            port=lab_port,
            fixtures_dir=fixtures_dir,
            run_lock=shared_run_lock,
            render_lock=shared_render_lock,
            skip_initial_build=True,
        )
    except OSError as exc:
        main_server.server_close()
        print(f"Could not start Standalone Enquiry Lab on {host}:{lab_port}: {exc}", file=sys.stderr)
        return 1
    except Exception:
        main_server.server_close()
        raise

    main_port = main_server.server_address[1]
    bound_lab_port = lab_server.server_address[1]
    main_url = _format_bind_url(host, main_port)
    lab_url = _format_bind_url(host, bound_lab_port)

    if isinstance(main_server.RequestHandlerClass, partial):
        main_server.RequestHandlerClass.keywords["enquiry_lab_href"] = lab_url
    if isinstance(lab_server.RequestHandlerClass, partial):
        lab_server.RequestHandlerClass.keywords["main_dashboard_href"] = main_url

    try:
        dashboard.generate_dashboard(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            phase1_junit=phase1_junit,
            append_history=False,
            enquiry_lab_href=lab_url,
        )
        generate_enquiry_lab(
            artifacts_dir=artifacts_dir,
            output_path=resolved_lab_dir / "enquiry_lab.html",
            main_dashboard_href=main_url,
        )
    except Exception:
        main_server.server_close()
        lab_server.server_close()
        raise

    lab_thread = threading.Thread(target=lab_server.serve_forever, daemon=True)
    lab_thread.start()
    print(f"Serving Main QA Dashboard on {main_url}", flush=True)
    print(f"Serving Standalone Enquiry Lab on {lab_url}", flush=True)
    print("Press Ctrl+C to stop both dashboards.", flush=True)
    try:
        main_server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down both dashboards.", flush=True)
    finally:
        lab_server.shutdown()
        lab_server.server_close()
        lab_thread.join(timeout=5)
        main_server.server_close()
    return 0
