from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler
import json
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid

from agentic_qa import dashboard
from agentic_qa.enquiry_creation import cases_to_csv_text, starter_template_cases
from agentic_qa.enquiry_dashboard import generate_enquiry_lab
from agentic_qa.enquiry_tests import load_enquiry_history, run_enquiry_csv
from agentic_qa.server import _QuietThreadingHTTPServer, serve_fixtures
from agentic_qa.utils import IST, LIVE_SITE_URL


def _starter_template_csv_text() -> str:
    return cases_to_csv_text(starter_template_cases())


def _safe_csv_filename(raw_name: str | None) -> str:
    # Strip both POSIX and Windows path separators, quotes, and control chars.
    normalized = str(raw_name or "uploaded.csv").replace("\\", "/")
    candidate = Path(normalized).name.strip()
    candidate = re.sub(r'[\x00-\x1f\x7f"<>:|?*]+', "_", candidate).strip(". ")
    if not candidate or candidate in {".", ".."}:
        return "uploaded.csv"
    if not candidate.lower().endswith(".csv"):
        candidate += ".csv"
    return candidate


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


class _DashboardRequestHandler(SimpleHTTPRequestHandler):
    """Serves static dashboard files and JSON API endpoints for CSV & synthetic enquiry testing."""

    default_page: str = "index.html"
    ensure_main_dashboard: bool = True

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

    def _serve_interactive_html(self, html_file: Path) -> bool:
        if not html_file.is_file():
            return False
        raw_html = html_file.read_text(encoding="utf-8")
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
        return True

    def _latest_artifact_mtime(self, include_main: bool) -> float:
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
                    self.artifacts_dir / "phase2b" / "healer" / "heal_summary.json",
                    self.artifacts_dir / "phase3" / "benchmark_results.json",
                ]
            )
            if self.phase1_junit is not None:
                candidates.append(self.phase1_junit)
        latest = 0.0
        for p in candidates:
            try:
                if p.is_file():
                    latest = max(latest, p.stat().st_mtime)
            except OSError:
                continue
        return latest

    def _get_render_lock(self) -> threading.Lock:
        return getattr(self, "render_lock", self.run_lock)

    def _ensure_fresh_page(self, target_file: Path, *, is_lab: bool) -> None:
        include_main = not is_lab
        try:
            file_mtime = target_file.stat().st_mtime if target_file.is_file() else -1.0
        except OSError:
            file_mtime = -1.0
        if file_mtime >= 0.0 and self._latest_artifact_mtime(include_main) <= file_mtime:
            return
        with self._get_render_lock():
            try:
                file_mtime = target_file.stat().st_mtime if target_file.is_file() else -1.0
            except OSError:
                file_mtime = -1.0
            if file_mtime >= 0.0 and self._latest_artifact_mtime(include_main) <= file_mtime:
                return
            if is_lab:
                generate_enquiry_lab(
                    artifacts_dir=self.artifacts_dir,
                    output_path=target_file,
                    main_dashboard_href="index.html" if (self.output_dir / "index.html").is_file() else None,
                )
            elif getattr(self, "ensure_main_dashboard", True):
                dashboard.generate_dashboard(
                    artifacts_dir=self.artifacts_dir,
                    output_dir=self.output_dir,
                    phase1_junit=self.phase1_junit,
                    append_history=False,
                )

    def _refresh_pages(self) -> None:
        render_lock = self._get_render_lock()
        acquired_separate = render_lock is not self.run_lock
        lock_ctx = render_lock if acquired_separate else nullcontext()
        with lock_ctx:
            if getattr(self, "ensure_main_dashboard", True):
                dashboard.generate_dashboard(
                    artifacts_dir=self.artifacts_dir,
                    output_dir=self.output_dir,
                    phase1_junit=self.phase1_junit,
                    append_history=False,
                )
                return
            generate_enquiry_lab(
                artifacts_dir=self.artifacts_dir,
                output_path=self.output_dir / "enquiry_lab.html",
                main_dashboard_href="index.html" if (self.output_dir / "index.html").is_file() else None,
            )

    def do_GET(self) -> None:  # noqa: N802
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
            if results_path.is_file():
                try:
                    payload = json.loads(results_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    payload = {"results": []}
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

        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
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

    def _handle_prompt(self) -> None:
        try:
            self._verify_same_origin()
            body = self._read_json_body()
            from agentic_qa.enquiry_synthetic import build_synthetic_prompt

            prompt = build_synthetic_prompt(
                row_count=body.get("row_count", 20),
                indic_languages=body.get("indic_languages"),
                edge_cases=body.get("edge_cases"),
                extra_instructions=str(body.get("extra_instructions") or ""),
            )
            self._send_json({"ok": True, "prompt": prompt})
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_generate(self) -> None:
        try:
            self._verify_same_origin()
            body = self._read_json_body()
            from agentic_qa.enquiry_synthetic import (
                DEFAULT_TEMPERATURE,
                generate_synthetic_cases,
                validate_temperature,
            )

            raw_model = body.get("model")
            if raw_model is not None and not isinstance(raw_model, str):
                raise ValueError("model must be a string.")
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
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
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

            gen_params = body.get("generation_params")

            with self.run_lock:
                uploads_dir.mkdir(parents=True, exist_ok=True)
                dataset_path = _unique_csv_path(uploads_dir, base_filename, content=csv_text)
                dataset_path.write_text(csv_text, encoding="utf-8")
                run_params: dict[str, Any] = {
                    "target_mode": target,
                    "dataset": f"uploads/{dataset_path.name}",
                }
                if isinstance(gen_params, dict):
                    for key in ("indic_languages", "edge_cases", "model"):
                        if gen_params.get(key):
                            run_params[key] = gen_params[key]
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
) -> _QuietThreadingHTTPServer:
    """Build dashboard assets and return an interactive HTTP server."""
    if ensure_main_dashboard:
        dashboard.generate_dashboard(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            phase1_junit=phase1_junit,
            append_history=False,
        )
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        generate_enquiry_lab(
            artifacts_dir=artifacts_dir,
            output_path=output_dir / "enquiry_lab.html",
            main_dashboard_href="index.html" if (output_dir / "index.html").is_file() else None,
        )
    active_run_lock = run_lock or threading.Lock()
    active_render_lock = render_lock or threading.Lock()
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
    )
    return _QuietThreadingHTTPServer((host, port), handler)


def create_enquiry_lab_server(
    *,
    artifacts_dir: Path,
    output_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8010,
    fixtures_dir: Path = Path("fixtures"),
    run_lock: threading.Lock | None = None,
    render_lock: threading.Lock | None = None,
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
    server = create_enquiry_lab_server(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        host=host,
        port=port,
        fixtures_dir=fixtures_dir,
    )
    bound_port = server.server_address[1]
    print(f"Serving Enquiry Lab dashboard on http://{host}:{bound_port}/", flush=True)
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
    shared_run_lock = threading.Lock()
    shared_render_lock = threading.Lock()
    resolved_lab_dir = lab_output_dir or (artifacts_dir / "enquiry_lab")

    main_server = create_dashboard_server(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        host=host,
        port=port,
        fixtures_dir=fixtures_dir,
        phase1_junit=phase1_junit,
        run_lock=shared_run_lock,
        render_lock=shared_render_lock,
    )
    try:
        lab_server = create_enquiry_lab_server(
            artifacts_dir=artifacts_dir,
            output_dir=resolved_lab_dir,
            host=host,
            port=lab_port,
            fixtures_dir=fixtures_dir,
            run_lock=shared_run_lock,
            render_lock=shared_render_lock,
        )
    except Exception:
        main_server.server_close()
        raise

    main_port = main_server.server_address[1]
    bound_lab_port = lab_server.server_address[1]
    lab_thread = threading.Thread(target=lab_server.serve_forever, daemon=True)
    lab_thread.start()
    print(f"Serving Main QA Dashboard on http://{host}:{main_port}/", flush=True)
    print(f"Serving Standalone Enquiry Lab on http://{host}:{bound_lab_port}/", flush=True)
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
