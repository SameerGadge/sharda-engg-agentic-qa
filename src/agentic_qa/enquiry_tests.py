from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime
import io
import json
from pathlib import Path
import threading
import time
from typing import Any, Iterator
import uuid

from agentic_qa.utils import IST, atomic_write_text

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]


WHATSAPP_NUMBER = "918975590977"
ERR_MISSING_NAME = "Please enter your name."
ERR_INVALID_NAME = "Please enter a valid name using letters only, for example Ramesh Patil."
ERR_MISSING_PHONE = "Please enter your phone number."
ERR_INVALID_PHONE = (
    "Please enter a valid 10-digit Indian mobile number, for example 98765 43210."
)

CSV_COLUMNS = ("case_id", "name", "phone", "expected_error")
ENQUIRY_HISTORY_FILENAME = "history.json"
MAX_ENQUIRY_HISTORY = 50
_NAME_ERROR_SET = frozenset({ERR_MISSING_NAME, ERR_INVALID_NAME})
_PHONE_ERROR_SET = frozenset({ERR_MISSING_PHONE, ERR_INVALID_PHONE})
_HISTORY_THREAD_LOCK = threading.Lock()


@contextmanager
def _history_file_lock(history_dir: Path) -> Iterator[None]:
    """Serialize read-modify-write updates to history.json across threads and processes."""
    history_dir.mkdir(parents=True, exist_ok=True)
    lock_path = history_dir / ".history.lock"
    with _HISTORY_THREAD_LOCK:
        if fcntl is None:
            yield
            return
        with lock_path.open("a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def load_enquiry_history(history_dir: str | Path = "artifacts/enquiry_tests") -> list[dict[str, Any]]:
    """Load persisted enquiry generation and CSV test run history from *history_dir*."""
    path = Path(history_dir) / ENQUIRY_HISTORY_FILENAME
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = raw.get("runs") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []
    return [dict(item) for item in entries if isinstance(item, dict)]


def _atomic_write_text(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def append_enquiry_history(
    history_dir: str | Path,
    entry: dict[str, Any],
    *,
    max_entries: int = MAX_ENQUIRY_HISTORY,
) -> list[dict[str, Any]]:
    """Append a run entry (with parameters & results) to *history_dir*/history.json."""
    out_dir = Path(history_dir)
    with _history_file_lock(out_dir):
        history = load_enquiry_history(out_dir)
        history.append(dict(entry))
        if max_entries > 0:
            history = history[-max_entries:]
        _atomic_write_text(
            out_dir / ENQUIRY_HISTORY_FILENAME,
            json.dumps({"runs": history}, indent=2, ensure_ascii=False),
        )
        return history


@dataclass
class EnquiryTestCase:
    """Single row matching the 4-column enquiry CSV schema."""

    case_id: str
    name: str
    phone: str
    expected_error: str = ""

    def __post_init__(self) -> None:
        self.case_id = str(self.case_id).strip()
        if not self.case_id:
            raise ValueError("case_id must be a non-empty string")
        self.name = str(self.name)
        self.phone = str(self.phone)
        self.expected_error = str(self.expected_error).strip()


def _normalize_header(name: str) -> str:
    return name.strip().lstrip("\ufeff").lower().replace("-", "_").replace(" ", "_")


def load_enquiry_csv_text(csv_text: str, *, source_name: str = "<input>") -> list[EnquiryTestCase]:
    """Parse and validate enquiry test cases from UTF-8 CSV text in memory."""
    cleaned_text = csv_text.lstrip("\ufeff")
    try:
        reader = csv.DictReader(io.StringIO(cleaned_text, newline=""))
        if not reader.fieldnames:
            raise ValueError(f"CSV dataset is empty or missing a header row: {source_name}")

        header_map: dict[str, str] = {}
        for col in reader.fieldnames:
            if not col:
                continue
            norm = _normalize_header(col)
            if norm in header_map:
                raise ValueError(
                    f"CSV dataset {source_name} contains duplicate column '{norm}' ({header_map[norm]!r} and {col!r})."
                )
            header_map[norm] = col

        missing = [col for col in CSV_COLUMNS if col not in header_map]
        if missing:
            raise ValueError(
                f"CSV dataset {source_name} is missing required column(s): {', '.join(missing)}. "
                f"Expected columns: {', '.join(CSV_COLUMNS)}"
            )

        cases: list[EnquiryTestCase] = []
        for row_idx, raw_row in enumerate(reader, start=2):
            extra_cols = raw_row.get(None)
            if extra_cols:
                case_hint = (raw_row.get(header_map["case_id"]) or "").strip() or f"row-{row_idx - 1}"
                raise ValueError(
                    f"Row {row_idx} ({case_hint}) in {source_name} has extra unquoted comma(s): {extra_cols!r}. "
                    "Wrap fields containing commas (such as expected_error messages) in double quotes."
                )
            raw_vals = [raw_row.get(header_map[c]) for c in CSV_COLUMNS]
            if all(v is None or not str(v).strip() for v in raw_vals):
                continue
            if any(v is None for v in raw_vals):
                case_hint = (raw_row.get(header_map["case_id"]) or "").strip() or f"row-{row_idx - 1}"
                raise ValueError(
                    f"Row {row_idx} ({case_hint}) in {source_name} is missing required column value(s) "
                    "(truncated row or unclosed quote)."
                )
            case_id = (raw_row.get(header_map["case_id"]) or "").strip()
            name = raw_row.get(header_map["name"]) or ""
            phone = raw_row.get(header_map["phone"]) or ""
            expected_error = (raw_row.get(header_map["expected_error"]) or "").strip()

            if not case_id and not name and not phone and not expected_error:
                continue

            if not case_id:
                case_id = f"row-{row_idx - 1}"

            try:
                cases.append(
                    EnquiryTestCase(
                        case_id=case_id,
                        name=name,
                        phone=phone,
                        expected_error=expected_error,
                    )
                )
            except Exception as exc:
                raise ValueError(f"Invalid row {row_idx} ({case_id}) in {source_name}: {exc}") from exc
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV in {source_name}: {exc}") from exc

    if not cases:
        raise ValueError(f"CSV dataset {source_name} contains no test rows.")
    return cases


def load_enquiry_csv(csv_path: str | Path) -> list[EnquiryTestCase]:
    """Load and validate enquiry test cases from a UTF-8 CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV dataset not found: {path}")

    try:
        csv_text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"CSV dataset {path} must be valid UTF-8 text: {exc}") from exc
    return load_enquiry_csv_text(csv_text, source_name=str(path))


def _evaluate_case_outcome(
    case: EnquiryTestCase,
    *,
    actual_error: str,
    err_visible: bool,
    name_invalid: str | None,
    phone_invalid: str | None,
    opened_windows: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Verify actual browser state against *case.expected_error*."""
    expected = case.expected_error
    if expected == "":
        if err_visible or actual_error:
            return False, f"Expected valid submit, but saw error {actual_error!r}"
        if name_invalid == "true" or phone_invalid == "true":
            return (
                False,
                f"Expected aria-invalid != 'true', got name={name_invalid!r}, phone={phone_invalid!r}",
            )
        if len(opened_windows) != 1:
            return False, f"Expected 1 WhatsApp window.open call, got {len(opened_windows)}"
        url = str(opened_windows[0].get("url") or "")
        expected_prefix = f"https://wa.me/{WHATSAPP_NUMBER}?text="
        if not url.startswith(expected_prefix):
            return False, f"Unexpected WhatsApp URL: {url!r}"
        if "target" in opened_windows[0] and opened_windows[0].get("target") != "_blank":
            return False, f"Expected window.open target='_blank', got {opened_windows[0].get('target')!r}"
        if "features" in opened_windows[0] and "noopener" not in str(opened_windows[0].get("features") or ""):
            return False, f"Expected 'noopener' in window.open features, got {opened_windows[0].get('features')!r}"
        return True, ""

    if not err_visible:
        return False, f"Expected error {expected!r}, but #form-error stayed hidden"
    if actual_error != expected:
        return False, f"Expected error {expected!r}, got {actual_error!r}"
    if opened_windows:
        return False, f"Expected no window.open call on error, got {len(opened_windows)}"
    if expected in _NAME_ERROR_SET:
        if name_invalid != "true" or phone_invalid == "true":
            return (
                False,
                f"Expected aria-invalid on name only, got name={name_invalid!r}, phone={phone_invalid!r}",
            )
    elif expected in _PHONE_ERROR_SET:
        if phone_invalid != "true" or name_invalid == "true":
            return (
                False,
                f"Expected aria-invalid on phone only, got name={name_invalid!r}, phone={phone_invalid!r}",
            )
    elif name_invalid != "true" and phone_invalid != "true":
        return False, "Expected aria-invalid='true' on failing input"
    return True, ""


def run_enquiry_csv(
    dataset_path: str | Path,
    base_url: str,
    *,
    output_dir: str | Path = "artifacts/enquiry_tests",
    headed: bool = False,
    slow_mo: int = 0,
    record_history: bool = True,
    run_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute all rows from *dataset_path* against *base_url* in a single Chromium session."""
    cases = load_enquiry_csv(dataset_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed, slow_mo=slow_mo)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.add_init_script(
                """
                window.__openedWindows = [];
                window.open = function(url, target, features) {
                    window.__openedWindows.push({ url, target, features });
                    return null;
                };
                """
            )
            page.goto(base_url, wait_until="load")

            form = page.locator("#enquiry-form")
            name_input = form.locator('input[name="name"]')
            phone_input = form.locator('input[name="phone"]')
            submit_btn = form.locator('button[type="submit"]')
            err = page.locator("#form-error")

            for case in cases:
                page.evaluate("() => { window.__openedWindows = []; }")
                name_input.fill(case.name)
                phone_input.fill(case.phone)
                submit_btn.click()

                err_visible = err.is_visible()
                actual_error = err.inner_text().strip() if err_visible else ""
                name_invalid = name_input.get_attribute("aria-invalid")
                phone_invalid = phone_input.get_attribute("aria-invalid")
                opened = page.evaluate("() => window.__openedWindows") or []

                passed, reason = _evaluate_case_outcome(
                    case,
                    actual_error=actual_error,
                    err_visible=err_visible,
                    name_invalid=name_invalid,
                    phone_invalid=phone_invalid,
                    opened_windows=opened,
                )
                results.append(
                    {
                        "case_id": case.case_id,
                        "name": case.name,
                        "phone": case.phone,
                        "expected_error": case.expected_error,
                        "actual_error": actual_error,
                        "passed": passed,
                        "wa_opened_count": len(opened),
                        "wa_url": str(opened[0].get("url") or "") if opened else "",
                        "name_aria_invalid": name_invalid,
                        "phone_aria_invalid": phone_invalid,
                        "failure_reason": reason,
                    }
                )
        finally:
            browser.close()

    duration = round(time.monotonic() - t0, 2)
    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count

    payload: dict[str, Any] = {
        "generated_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        "target": base_url,
        "dataset": str(dataset_path),
        "total": len(results),
        "passed": passed_count,
        "failed": failed_count,
        "duration_seconds": duration,
        "results": results,
    }

    _atomic_write_text(
        out_dir / "results.json",
        json.dumps(payload, indent=2, ensure_ascii=False),
    )

    result_cols = [
        "case_id",
        "name",
        "phone",
        "expected_error",
        "actual_error",
        "passed",
        "wa_opened_count",
        "wa_url",
        "name_aria_invalid",
        "phone_aria_invalid",
        "failure_reason",
    ]
    def _neutralize_formula_cell(val: Any) -> Any:
        if not isinstance(val, str):
            return val
        stripped = val.lstrip(" \t\r\n")
        if stripped and stripped[0] in ("=", "+", "-", "@"):
            return "'" + val
        if val and val[0] in ("\t", "\r"):
            return "'" + val
        return val

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=result_cols, lineterminator="\n")
    writer.writeheader()
    writer.writerows(
        {col: _neutralize_formula_cell(row.get(col, "")) for col in result_cols}
        for row in results
    )
    _atomic_write_text(out_dir / "results.csv", csv_buf.getvalue())

    if record_history:
        total_count = len(results)
        pass_rate = round(passed_count / total_count, 4) if total_count else 0.0
        dataset_ref = str(dataset_path)
        try:
            rel_ds = Path(dataset_path).resolve().relative_to(out_dir.resolve()).as_posix()
            if rel_ds.startswith(("generated/", "uploads/")):
                dataset_ref = rel_ds
        except ValueError:
            pass
        params: dict[str, Any] = {
            "target": base_url,
            "dataset": dataset_ref,
            "row_count": total_count,
        }
        if run_params:
            for key, value in run_params.items():
                if value is not None:
                    params[key] = value
        append_enquiry_history(
            out_dir,
            {
                "run_id": f"test-{datetime.now(IST).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}",
                "kind": "test",
                "timestamp": payload["generated_at"],
                "status": "passed" if failed_count == 0 else "failed",
                "parameters": params,
                "results": {
                    "passed": passed_count,
                    "failed": failed_count,
                    "total": total_count,
                    "pass_rate": pass_rate,
                    "duration_seconds": duration,
                },
            },
        )

    return payload
