from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from agentic_qa import enquiry_cli, enquiry_creation, enquiry_tests


def test_csv_load_normalizes_headers_preserves_whitespace_and_handles_bom(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "cases.csv"
    csv_path.write_text(
        "\ufeffcase_id,name,phone,Expected Error\n"
        'c-1,"  Amit   Sharma  ", 9876543210 ,\n'
        'c-2,"   ","9876543210","Please enter your name."\n'
        'c-3,"रमेश पाटील","+91 98765 43210",\n'
        ",,,\n",
        encoding="utf-8",
    )

    cases = enquiry_tests.load_enquiry_csv(csv_path)
    assert len(cases) == 3
    assert cases[0].case_id == "c-1"
    assert cases[0].name == "  Amit   Sharma  "
    assert cases[0].phone == " 9876543210 "
    assert cases[0].expected_error == ""
    assert cases[1].name == "   "
    assert cases[1].expected_error == enquiry_tests.ERR_MISSING_NAME
    assert cases[2].name == "रमेश पाटील"


def test_csv_load_rejects_missing_required_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("case_id,name,phone\n1,Amit,9876543210\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected_error"):
        enquiry_tests.load_enquiry_csv(bad_csv)


def test_csv_creation_roundtrips_starter_template_and_custom_cases(tmp_path: Path) -> None:
    tmpl = tmp_path / "template.csv"
    written = enquiry_creation.write_template_csv(tmpl)
    assert written == tmpl
    loaded = enquiry_tests.load_enquiry_csv(tmpl)
    assert len(loaded) == 5
    assert loaded[0].case_id == "valid-english"
    assert loaded[1].name == "रमेश पाटील"
    assert loaded[2].expected_error == enquiry_tests.ERR_MISSING_NAME

    text = enquiry_creation.cases_to_csv_text(loaded[:2])
    assert text.startswith("case_id,name,phone,expected_error\n")


def test_cli_refuses_non_local_base_url_without_flag(tmp_path: Path) -> None:
    tmpl = tmp_path / "tmpl.csv"
    enquiry_creation.write_template_csv(tmpl)
    rc = enquiry_cli.main(
        ["run", "--dataset", str(tmpl), "--base-url", "https://sharda-engg.in"]
    )
    assert rc == 2
    assert enquiry_cli.main(["run", "--dataset", str(tmpl), "--live", "--target", "fixtures"]) == 2
    assert enquiry_cli.main(["run", "--dataset", str(tmpl), "--live", "--base-url", "http://127.0.0.1:8000"]) == 2


def test_cli_live_flag_and_default_fixtures(tmp_path: Path) -> None:
    from unittest.mock import patch

    tmpl = tmp_path / "tmpl.csv"
    enquiry_creation.write_template_csv(tmpl)
    fake_payload = {
        "target": enquiry_cli.LIVE_SITE_URL,
        "total": 1,
        "passed": 1,
        "failed": 0,
        "duration_seconds": 0.1,
        "results": [],
    }
    with patch("agentic_qa.enquiry_cli.run_enquiry_csv", return_value=fake_payload) as mock_run:
        rc_default = enquiry_cli.main(["run", "--dataset", str(tmpl), "--output-dir", str(tmp_path / "out_def")])
        assert rc_default == 0
        assert mock_run.call_args[0][1].startswith("http://127.0.0.1:")
        assert mock_run.call_args.kwargs["run_params"] == {"target_mode": "fixtures"}

        rc_live = enquiry_cli.main(
            ["run", "--dataset", str(tmpl), "--live", "--output-dir", str(tmp_path / "out_live")]
        )
        assert rc_live == 0
        assert mock_run.call_args[0][1] == enquiry_cli.LIVE_SITE_URL
        assert mock_run.call_args.kwargs["run_params"] == {"target_mode": "live"}


def test_cli_template_and_run_against_fixtures(tmp_path: Path) -> None:
    tmpl_csv = tmp_path / "template.csv"
    out_dir = tmp_path / "out"

    rc_tmpl = enquiry_cli.main(["template", "--output", str(tmpl_csv)])
    assert rc_tmpl == 0
    assert tmpl_csv.is_file()

    rc_run = enquiry_cli.main(
        [
            "run",
            "--dataset",
            str(tmpl_csv),
            "--target",
            "fixtures",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_run == 0

    results_json = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results_json["total"] == 5
    assert results_json["passed"] == 5
    assert results_json["failed"] == 0
    assert results_json["generated_at"].endswith("IST")

    with (out_dir / "results.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert all(r["passed"] == "True" for r in rows)

    history = enquiry_tests.load_enquiry_history(out_dir)
    assert len(history) == 1
    assert history[0]["parameters"]["target_mode"] == "fixtures"


def test_cli_run_reports_row_mismatch_with_nonzero_exit(tmp_path: Path) -> None:
    bad_expect_csv = tmp_path / "mismatch.csv"
    enquiry_creation.write_enquiry_csv(
        [
            enquiry_tests.EnquiryTestCase(
                case_id="should-fail-expectation",
                name="Ramesh123",
                phone="9876543210",
                expected_error="",
            )
        ],
        bad_expect_csv,
    )
    out_dir = tmp_path / "mismatch_out"
    rc = enquiry_cli.main(
        [
            "run",
            "--dataset",
            str(bad_expect_csv),
            "--target",
            "fixtures",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 1
    results_json = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results_json["failed"] == 1
    assert "Expected valid submit" in results_json["results"][0]["failure_reason"]


def test_custom_expected_error_field_specific_aria_invalid_and_no_pydantic(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    custom_csv = tmp_path / "custom.csv"
    custom_csv.write_text(
        "case_id,name,phone,expected_error\n"
        "c-custom,Amit,9876543210,Custom site validation message\n",
        encoding="utf-8",
    )
    loaded = enquiry_tests.load_enquiry_csv(custom_csv)
    assert loaded[0].expected_error == "Custom site validation message"

    ok, reason = enquiry_tests._evaluate_case_outcome(
        enquiry_tests.EnquiryTestCase(
            case_id="wrong-field",
            name="",
            phone="9876543210",
            expected_error=enquiry_tests.ERR_MISSING_NAME,
        ),
        actual_error=enquiry_tests.ERR_MISSING_NAME,
        err_visible=True,
        name_invalid="false",
        phone_invalid="true",
        opened_windows=[],
    )
    assert ok is False
    assert "aria-invalid on name only" in reason

    bad_unquoted = tmp_path / "unquoted.csv"
    bad_unquoted.write_text(
        "case_id,name,phone,expected_error\n"
        "c-bad,Ramesh123,9876543210,Please enter a valid name using letters only, for example Ramesh Patil.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unquoted comma"):
        enquiry_tests.load_enquiry_csv(bad_unquoted)

    bad_target_ok, bad_target_reason = enquiry_tests._evaluate_case_outcome(
        enquiry_tests.EnquiryTestCase("c-ok", "Ramesh Patil", "9876543210", ""),
        actual_error="",
        err_visible=False,
        name_invalid="false",
        phone_invalid="false",
        opened_windows=[{"url": "https://wa.me/918975590977?text=hi", "target": "_self", "features": "noopener"}],
    )
    assert bad_target_ok is False
    assert "_blank" in bad_target_reason

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['pydantic'] = None; "
                "import agentic_qa.enquiry_cli, agentic_qa.dashboard, agentic_qa.dashboard_server"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_wave3_csv_truncated_duplicate_formula_neutralization_and_cli_errors(tmp_path: Path) -> None:
    # M6: duplicate headers and truncated rows are rejected cleanly
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("case_id,name,Name,phone,expected_error\nc1,A,B,9876543210,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate column"):
        enquiry_tests.load_enquiry_csv(dup_csv)

    trunc_csv = tmp_path / "trunc.csv"
    trunc_csv.write_text("case_id,name,phone,expected_error\nc1,Ramesh Patil\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        enquiry_tests.load_enquiry_csv(trunc_csv)

    # M6: formula payloads neutralized in exported results.csv report while raw JSON preserves exact input
    formula_csv = tmp_path / "formula.csv"
    enquiry_creation.write_enquiry_csv(
        [
            enquiry_tests.EnquiryTestCase(
                case_id="f-1",
                name="=CMD|'/C calc'!A0",
                phone="+91 98765 43210",
                expected_error=enquiry_tests.ERR_INVALID_NAME,
            )
        ],
        formula_csv,
    )
    out_dir = tmp_path / "formula_out"
    rc = enquiry_cli.main(["run", "--dataset", str(formula_csv), "--output-dir", str(out_dir)])
    assert rc == 0
    raw_json = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert raw_json["results"][0]["name"] == "=CMD|'/C calc'!A0"
    with (out_dir / "results.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["name"] == "'=CMD|'/C calc'!A0"
    assert rows[0]["phone"] == "'+91 98765 43210"

    # M6/M9: CLI catches missing file / invalid slowmo / non-http scheme cleanly with exit code 2
    assert enquiry_cli.main(["run", "--dataset", str(tmp_path / "missing.csv")]) == 2
    assert enquiry_cli.main(["run", "--dataset", str(formula_csv), "--slowmo", "-5"]) == 2
    assert enquiry_cli.main(
        ["run", "--dataset", str(formula_csv), "--base-url", "file:///etc/passwd", "--allow-live-readonly"]
    ) == 2

    # M15: additional _evaluate_case_outcome failure branches
    ok_hidden, reason_hidden = enquiry_tests._evaluate_case_outcome(
        enquiry_tests.EnquiryTestCase("c-h", "", "9876543210", enquiry_tests.ERR_MISSING_NAME),
        actual_error="",
        err_visible=False,
        name_invalid="true",
        phone_invalid="false",
        opened_windows=[],
    )
    assert not ok_hidden and "#form-error stayed hidden" in reason_hidden

    ok_phone_field, reason_phone_field = enquiry_tests._evaluate_case_outcome(
        enquiry_tests.EnquiryTestCase("c-p", "Ramesh Patil", "123", enquiry_tests.ERR_INVALID_PHONE),
        actual_error=enquiry_tests.ERR_INVALID_PHONE,
        err_visible=True,
        name_invalid="true",
        phone_invalid="false",
        opened_windows=[],
    )
    assert not ok_phone_field and "aria-invalid on phone only" in reason_phone_field
