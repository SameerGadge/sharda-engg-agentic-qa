from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Sequence

from agentic_qa.enquiry_tests import (
    CSV_COLUMNS,
    EnquiryTestCase,
    ERR_INVALID_NAME,
    ERR_INVALID_PHONE,
    ERR_MISSING_NAME,
)


def cases_to_csv_text(cases: Sequence[EnquiryTestCase]) -> str:
    """Serialize *cases* as a UTF-8 CSV string using the 4-column schema."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for case in cases:
        writer.writerow(
            {
                "case_id": case.case_id,
                "name": case.name,
                "phone": case.phone,
                "expected_error": case.expected_error,
            }
        )
    return buf.getvalue()


def write_enquiry_csv(cases: Sequence[EnquiryTestCase], csv_path: str | Path) -> Path:
    """Write *cases* to a UTF-8 CSV file using the 4-column schema."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cases_to_csv_text(cases), encoding="utf-8")
    return path


def starter_template_cases() -> list[EnquiryTestCase]:
    """Return the default 5-row starter dataset for manual or non-technical editing."""
    return [
        EnquiryTestCase(
            case_id="valid-english",
            name="Ramesh Patil",
            phone="9876543210",
            expected_error="",
        ),
        EnquiryTestCase(
            case_id="valid-marathi",
            name="रमेश पाटील",
            phone="+91 98765 43210",
            expected_error="",
        ),
        EnquiryTestCase(
            case_id="missing-name",
            name="",
            phone="9876543210",
            expected_error=ERR_MISSING_NAME,
        ),
        EnquiryTestCase(
            case_id="invalid-name-digits",
            name="Ramesh123",
            phone="9876543210",
            expected_error=ERR_INVALID_NAME,
        ),
        EnquiryTestCase(
            case_id="invalid-phone-prefix",
            name="Ramesh Patil",
            phone="5876543210",
            expected_error=ERR_INVALID_PHONE,
        ),
    ]


def write_template_csv(csv_path: str | Path) -> Path:
    """Write a starter 4-column CSV template for manual or non-technical editing."""
    return write_enquiry_csv(starter_template_cases(), csv_path)
