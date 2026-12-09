from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

from playwright.sync_api import sync_playwright


WHATSAPP_NUMBER = "918975590977"
ERR_MISSING_NAME = "Please enter your name."
ERR_INVALID_NAME = "Please enter a valid name using letters only, for example Ramesh Patil."
ERR_MISSING_PHONE = "Please enter your phone number."
ERR_INVALID_PHONE = (
    "Please enter a valid 10-digit Indian mobile number, for example 98765 43210."
)

CSV_COLUMNS = ("case_id", "name", "phone", "expected_error")
IST = timezone(timedelta(hours=5, minutes=30))
_NAME_ERROR_SET = frozenset({ERR_MISSING_NAME, ERR_INVALID_NAME})
_PHONE_ERROR_SET = frozenset({ERR_MISSING_PHONE, ERR_INVALID_PHONE})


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


def load_enquiry_csv(csv_path: str | Path) -> list[EnquiryTestCase]:
    """Load and validate enquiry test cases from a UTF-8 CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV dataset not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV dataset is empty or missing a header row: {path}")

        header_map = {_normalize_header(col): col for col in reader.fieldnames if col}
        missing = [col for col in CSV_COLUMNS if col not in header_map]
        if missing:
            raise ValueError(
                f"CSV dataset {path} is missing required column(s): {', '.join(missing)}. "
                f"Expected columns: {', '.join(CSV_COLUMNS)}"
            )

        cases: list[EnquiryTestCase] = []
        for row_idx, raw_row in enumerate(reader, start=2):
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
                raise ValueError(f"Invalid row {row_idx} ({case_id}) in {path}: {exc}") from exc

    if not cases:
        raise ValueError(f"CSV dataset {path} contains no test rows.")
    return cases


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
) -> dict[str, Any]:
    """Execute all rows from *dataset_path* against *base_url* in a single Chromium session."""
    cases = load_enquiry_csv(dataset_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []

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

    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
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
    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result_cols)
        writer.writeheader()
        writer.writerows(results)

    return payload
