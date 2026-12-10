from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright
import pytest

from agentic_qa import dashboard, enquiry_cli, enquiry_dashboard, enquiry_synthetic, enquiry_tests
from agentic_qa.dashboard_server import create_dashboard_server, create_enquiry_lab_server


def test_synthetic_and_enquiry_lab_import_without_pydantic_or_google_genai() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['pydantic'] = None; sys.modules['google'] = None; "
                "import agentic_qa.enquiry_synthetic, agentic_qa.enquiry_dashboard, "
                "agentic_qa.enquiry_cli, agentic_qa.dashboard, agentic_qa.dashboard_server; "
                "p = agentic_qa.enquiry_synthetic.build_synthetic_prompt(row_count=7, indic_languages='Marathi, Tamil'); "
                "assert '7' in p and 'Marathi, Tamil' in p"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_build_synthetic_prompt_is_parameterized_and_validated() -> None:
    prompt = enquiry_synthetic.build_synthetic_prompt(
        row_count=15,
        indic_languages="Marathi, Tamil, Marathi, Urdu",
        edge_cases=["incomplete_phones", "disallowed_phones"],
        extra_instructions="Focus on 9-digit mobile numbers.",
    )
    assert "Target total rows: 15" in prompt
    assert "Indic languages/scripts to cover: Marathi, Tamil, Urdu" in prompt
    assert "incomplete_phones" in prompt
    assert "disallowed_phones" in prompt
    assert "valid_indic" not in prompt
    assert "Focus on 9-digit mobile numbers." in prompt
    assert "NEVER repeat placeholder names or numbers across rows" in prompt
    assert 'maxlength="60"' in prompt
    assert "Name..Surname" in prompt
    assert enquiry_tests.ERR_INVALID_NAME in prompt
    assert enquiry_tests.ERR_INVALID_PHONE in prompt

    with pytest.raises(ValueError, match="row_count"):
        enquiry_synthetic.build_synthetic_prompt(row_count=0)
    with pytest.raises(ValueError, match="row_count"):
        enquiry_synthetic.build_synthetic_prompt(row_count=201)
    with pytest.raises(ValueError, match="row_count"):
        enquiry_synthetic.build_synthetic_prompt(row_count=True)
    with pytest.raises(ValueError, match="Indic language"):
        enquiry_synthetic.build_synthetic_prompt(row_count=5, indic_languages=" , ")
    with pytest.raises(ValueError, match="Unknown edge-case"):
        enquiry_synthetic.build_synthetic_prompt(row_count=5, edge_cases=["bad_key"])


def test_prompt_language_scoping_mirror_and_postprocess_fixes() -> None:
    scoped_prompt = enquiry_synthetic.build_synthetic_prompt(
        row_count=20,
        indic_languages="Hindi, Marathi, Punjabi",
    )
    assert "अनिता शर्मा" in scoped_prompt
    assert "विक्रम कुलकर्णी" in scoped_prompt
    assert "ਹਰਪ੍ਰੀਤ ਸਿੰਘ" in scoped_prompt
    assert '"ਕਿ"' in scoped_prompt
    for off_script in ("மி", "தமிழ்", "సునీత", "ಮಂಜುನಾಥ್", "ସୁବ୍ରତ"):
        assert off_script not in scoped_prompt

    assert enquiry_synthetic.evaluate_expected_error("रर", "7823456190") == ""
    assert enquiry_synthetic.evaluate_expected_error("कि", "7823456190") == enquiry_tests.ERR_INVALID_NAME
    assert enquiry_synthetic.evaluate_expected_error("Vikram\u200bJoshi", "7823456190") == enquiry_tests.ERR_INVALID_NAME
    assert enquiry_synthetic.evaluate_expected_error("A" * 65, "7823456190") == ""
    assert enquiry_synthetic.evaluate_expected_error("Vikram", "+91\xa084210\xa093571") == ""
    assert enquiry_synthetic.evaluate_expected_error("Vikram", "741852963") == enquiry_tests.ERR_INVALID_PHONE
    assert enquiry_synthetic.evaluate_expected_error("A", "123") == enquiry_tests.ERR_INVALID_NAME

    raw_cases = [
        enquiry_tests.EnquiryTestCase("c1", "रर", "9876543210", enquiry_tests.ERR_INVALID_NAME),
        enquiry_tests.EnquiryTestCase("c2", "Vikram Kulkarni", "+91 98765 43210", ""),
        enquiry_tests.EnquiryTestCase("c3", "कि", "09876543210", enquiry_tests.ERR_INVALID_NAME),
        enquiry_tests.EnquiryTestCase("c4", "Vikram..Joshi", "9876543210", enquiry_tests.ERR_INVALID_NAME),
        enquiry_tests.EnquiryTestCase("c5", "Meera Nair", "12345", enquiry_tests.ERR_INVALID_PHONE),
        enquiry_tests.EnquiryTestCase(
            "c6",
            "Sharda Engineering Works Heavy Industrial Fabrication Division",
            "7891234560",
            "",
        ),
    ]
    fixed = enquiry_synthetic._postprocess_cases(raw_cases)
    assert fixed[0].expected_error == ""
    assert fixed[2].expected_error == enquiry_tests.ERR_INVALID_NAME
    assert fixed[3].expected_error == ""
    assert fixed[4].expected_error == enquiry_tests.ERR_INVALID_PHONE
    assert fixed[4].phone == "12345"
    # Valid phones are deduplicated by normalized 10-digit number (not just raw string)
    norm_valid_phones = {
        enquiry_synthetic._normalise_phone_mirror(c.phone) for c in (fixed[0], fixed[1], fixed[2], fixed[3], fixed[5])
    }
    assert len(norm_valid_phones) == 5
    # Over-60 valid names are clamped within DOM maxlength='60' UTF-16 code units
    assert enquiry_synthetic._utf16_len(fixed[5].name) <= 60
    assert fixed[5].expected_error == ""

    # Surrogate-pair emoji counts as 2 UTF-16 code units (matching HTML maxlength & JS .length)
    assert enquiry_synthetic._utf16_len("🔧") == 2
    assert enquiry_synthetic._utf16_len(enquiry_synthetic._slice_utf16("A" * 59 + "🔧", 60)) == 59

    # Temperature validation bounds
    assert enquiry_synthetic.validate_temperature(0.0) == 0.0
    assert enquiry_synthetic.validate_temperature(None) is None
    with pytest.raises(ValueError, match="temperature"):
        enquiry_synthetic.validate_temperature(-0.1)
    with pytest.raises(ValueError, match="temperature"):
        enquiry_synthetic.validate_temperature(2.5)
    with pytest.raises(ValueError, match="temperature"):
        enquiry_synthetic.validate_temperature(float("nan"))
    with pytest.raises(ValueError, match="temperature"):
        enquiry_synthetic.validate_temperature(True)


def test_generate_synthetic_cases_calls_gemini_and_records_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    captured_call: dict = {}

    fake_json = json.dumps(
        {
            "cases": [
                {
                    "case_id": "syn-mr-01",
                    "name": "रमेश पाटील",
                    "phone": "9876543210",
                    "expected_error": "",
                },
                {
                    "case_id": "syn-mr-01",
                    "name": "कि",
                    "phone": "9876543210",
                    "expected_error": enquiry_tests.ERR_INVALID_NAME,
                },
                {
                    "case_id": "syn-phone-01",
                    "name": "Amit\nSharma",
                    "phone": "98765",
                    "expected_error": enquiry_tests.ERR_INVALID_PHONE,
                },
                {
                    "case_id": "extra-ignored",
                    "name": "Extra",
                    "phone": "9876543210",
                    "expected_error": "",
                },
            ]
        },
        ensure_ascii=False,
    )

    class _FakeInteractions:
        def create(self, **kwargs):
            captured_call.update(kwargs)
            return SimpleNamespace(
                output_text=f"```json\n{fake_json}\n```",
                usage=SimpleNamespace(
                    total_input_tokens=120,
                    total_output_tokens=80,
                    total_tokens=200,
                ),
            )

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            captured_call["api_key"] = api_key
            self.interactions = _FakeInteractions()

    import google.genai as real_genai

    with patch.object(real_genai, "Client", _FakeClient):
        out_csv = tmp_path / "synthetic.csv"
        result = enquiry_synthetic.generate_synthetic_cases(
            row_count=3,
            indic_languages=["Marathi", "Hindi"],
            edge_cases=["valid_indic", "invalid_unicode", "incomplete_phones"],
            model_name="gemini-4-hydrogen",
            output_path=out_csv,
            history_dir=tmp_path,
            dataset_label="generated/synthetic.csv",
        )

    assert captured_call["api_key"] == "test-key-123"
    assert captured_call["model"] == "gemini-4-hydrogen"
    assert captured_call["store"] is False
    assert captured_call["response_format"]["mime_type"] == "application/json"
    assert "Target total rows: 3" in captured_call["input"]
    assert "Marathi, Hindi" in captured_call["input"]
    assert "Variation seed:" in captured_call["input"]

    assert result.row_count_requested == 3
    assert result.row_count_generated == 3
    assert result.cases[0].case_id == "syn-mr-01"
    assert result.cases[1].case_id == "syn-mr-01-2"
    assert result.cases[2].name == "AmitSharma"
    assert out_csv.is_file()

    loaded = enquiry_tests.load_enquiry_csv(out_csv)
    assert len(loaded) == 3

    history = enquiry_tests.load_enquiry_history(tmp_path)
    assert len(history) == 1
    assert history[0]["kind"] == "generate"
    assert history[0]["parameters"]["row_count"] == 3
    assert history[0]["parameters"]["indic_languages"] == ["Marathi", "Hindi"]
    assert history[0]["parameters"]["model"] == "gemini-4-hydrogen"
    assert history[0]["results"]["generated_rows"] == 3
    assert history[0]["results"]["total_tokens"] == 200

    # Verify round-robin rotation and automatic failover to next model on transient 503/429
    from agentic_qa import model_rotation

    monkeypatch.setenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash,gemini-3.6-flash,gemini-3.5-flash-lite",
    )
    model_rotation.reset_model_rotation()
    tried_models: list[str] = []

    class _FailoverInteractions:
        def create(self, **kwargs):
            tried_models.append(kwargs["model"])
            if len(tried_models) == 1:
                raise RuntimeError("503 UNAVAILABLE: transient spike")
            return SimpleNamespace(
                output_text=fake_json,
                usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=20, total_tokens=30),
            )

    class _FailoverClient:
        def __init__(self, api_key: str) -> None:
            self.interactions = _FailoverInteractions()

    with patch.object(real_genai, "Client", _FailoverClient):
        _, _, used_first = enquiry_synthetic.call_synthetic_model(prompt="p1", model_name="rotate")
        _, _, used_second = enquiry_synthetic.call_synthetic_model(prompt="p2", model_name=None)
        _, _, used_third = enquiry_synthetic.call_synthetic_model(prompt="p3", model_name="rotate")

    # Call 1 started on 3.5-flash, failed over to 3.6-flash; calls 2-3 rotate through 3.6-flash, 3.5-flash-lite
    assert tried_models == [
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    assert (used_first, used_second, used_third) == (
        "gemini-3.6-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    )


def test_cli_prompt_only_and_subcommand_and_history_cap(tmp_path: Path, capsys) -> None:
    rc = enquiry_synthetic.main(
        ["--rows", "9", "--languages", "Tamil,Odia", "--prompt-only"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Target total rows: 9" in out
    assert "Tamil, Odia" in out

    rc_sub = enquiry_cli.main(
        ["generate", "--rows", "6", "--languages", "Bengali", "--prompt-only"]
    )
    assert rc_sub == 0
    out_sub = capsys.readouterr().out
    assert "Target total rows: 6" in out_sub
    assert "Bengali" in out_sub

    for idx in range(5):
        enquiry_tests.append_enquiry_history(
            tmp_path,
            {"run_id": f"r-{idx}", "kind": "test", "parameters": {}, "results": {}},
            max_entries=3,
        )
    capped = enquiry_tests.load_enquiry_history(tmp_path)
    assert [r["run_id"] for r in capped] == ["r-2", "r-3", "r-4"]


def test_main_dashboard_links_enquiry_lab_and_preserves_existing_csv_tester(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "dashboard"

    index_path = dashboard.generate_dashboard(artifacts_dir, out_dir)
    lab_path = out_dir / "enquiry_lab.html"
    assert index_path.is_file()
    assert lab_path.is_file()

    index_html = index_path.read_text(encoding="utf-8")
    assert 'href="enquiry_lab.html"' in index_html
    assert 'id="open-enquiry-lab-link"' in index_html
    assert 'id="enquiry-interactive-panel"' in index_html
    assert 'id="csv-editor"' in index_html
    assert 'id="csv-run-btn"' in index_html

    lab_html = lab_path.read_text(encoding="utf-8")
    assert 'href="index.html"' in lab_html
    assert 'id="back-main-dashboard-link"' in lab_html
    assert 'id="lab-history-table"' in lab_html


def test_separate_enquiry_lab_dashboard_e2e_generate_test_and_history(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    out_dir = tmp_path / "enquiry_lab"

    server = create_enquiry_lab_server(
        artifacts_dir=artifacts_dir,
        output_dir=out_dir,
        port=0,
        fixtures_dir=Path("fixtures"),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    synthetic_csv_cases = [
        enquiry_tests.EnquiryTestCase("syn-ur-01", "عمر فاروق", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("syn-mr-01", "रमेश पाटील", "+91 98765 43210", ""),
        enquiry_tests.EnquiryTestCase(
            "syn-inc-01",
            "Ramesh Patil",
            "98765",
            enquiry_tests.ERR_INVALID_PHONE,
        ),
        enquiry_tests.EnquiryTestCase(
            "syn-uni-01",
            "Ramesh\u200bPatil",
            "9876543210",
            enquiry_tests.ERR_INVALID_NAME,
        ),
    ]
    fake_raw_json = json.dumps(
        {
            "cases": [
                {
                    "case_id": c.case_id,
                    "name": c.name,
                    "phone": c.phone,
                    "expected_error": c.expected_error,
                }
                for c in synthetic_csv_cases
            ]
        },
        ensure_ascii=False,
    )

    console_errors: list[str] = []
    try:
        with (
            patch.object(
                enquiry_synthetic,
                "call_synthetic_model",
                return_value=(
                    fake_raw_json,
                    {"input_tokens": 111, "output_tokens": 222, "total_tokens": 333},
                    "gemini-3.5-flash-lite",
                ),
            ),
            sync_playwright() as pw,
        ):
            browser = pw.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 850})
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.goto(base, wait_until="load")

                assert page.locator("#lab-static-banner").is_hidden()
                page.locator("#syn-row-count").fill("4")
                page.locator("#syn-langs-none").click()
                page.locator('.syn-lang-cb[value="Marathi"]').check()
                page.locator("#syn-custom-langs").fill("Urdu")
                page.locator("#syn-extra-instructions").fill("Include ZWSP check")

                # 1. Preview prompt first before creation
                page.locator("#syn-preview-prompt-btn").click()
                page.wait_for_function(
                    "() => (document.getElementById('syn-prompt-preview')?.textContent || '').includes('Target total rows: 4')",
                    timeout=5000,
                )
                prompt_text = page.locator("#syn-prompt-preview").inner_text()
                assert "Marathi, Urdu" in prompt_text
                assert "Include ZWSP check" in prompt_text

                # 2. Generate synthetic CSV and verify history updates
                page.locator("#syn-generate-btn").click()
                page.wait_for_function(
                    "() => (document.getElementById('syn-status')?.innerText || '').includes('Generated 4 rows')",
                    timeout=10000,
                )
                csv_val = page.locator("#lab-csv-editor").input_value()
                assert "syn-ur-01" in csv_val
                assert "عمر فاروق" in csv_val
                assert page.locator("#lab-history-tbody tr[data-hist-kind='generate']").count() == 1
                gen_hist_text = page.locator("#lab-history-tbody tr[data-hist-kind='generate']").inner_text()
                assert "Marathi, Urdu" in gen_hist_text
                assert "4 rows" in gen_hist_text

                # 3. Run generated CSV against Local Fixtures and check results + test history
                page.locator("#lab-csv-target-select").select_option("fixtures")
                page.locator("#lab-csv-run-btn").click()
                page.wait_for_function(
                    "() => (document.getElementById('lab-summary-badge')?.innerText || '').includes('4/4 passed')",
                    timeout=15000,
                )
                assert page.locator("#lab-results-tbody tr").count() == 4
                assert page.locator("#lab-history-tbody tr[data-hist-kind='test']").count() == 1
                test_hist_text = page.locator("#lab-history-tbody tr[data-hist-kind='test']").inner_text()
                assert "fixtures" in test_hist_text
                assert "Marathi, Urdu" in test_hist_text
                assert "4/4 (100.0%)" in test_hist_text

                # 4. Verify history Load CSV button reloads dataset into editor & history collapses/expands
                assert page.locator("#lab-history-count").inner_text() == "2"
                page.locator("#lab-csv-editor").fill("")
                page.locator(".lab-load-history-btn").first.click()
                page.wait_for_function(
                    "() => (document.getElementById('lab-csv-editor')?.value || '').includes('syn-ur-01')",
                    timeout=5000,
                )
                assert page.locator("#lab-results-table").is_visible()
                assert page.locator("#lab-results-count").inner_text() == "4 rows"
                page.locator("#lab-results-toggle").click()
                assert page.locator("#lab-results-table").is_hidden()
                page.locator("#lab-results-toggle").click()
                assert page.locator("#lab-results-table").is_visible()

                assert page.locator("#lab-history-table").is_visible()
                page.locator("#lab-history-toggle").click()
                assert page.locator("#lab-history-table").is_hidden()
                page.locator("#lab-history-toggle").click()
                assert page.locator("#lab-history-table").is_visible()

                # 5. Mobile 375px zero-overflow check
                page.set_viewport_size({"width": 375, "height": 812})
                overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth > document.documentElement.clientWidth"
                )
                assert overflow is False
            finally:
                browser.close()

        # Verify path traversal guard on /api/enquiry/dataset
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/enquiry/dataset?name=../../pyproject.toml", timeout=5)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert console_errors == []


def test_main_dashboard_server_routes_to_enquiry_lab(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    out_dir = tmp_path / "dashboard"

    server = create_dashboard_server(
        artifacts_dir=artifacts_dir,
        output_dir=out_dir,
        port=0,
        fixtures_dir=Path("fixtures"),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.goto(base, wait_until="load")
                # Existing CSV tester remains intact
                assert page.locator("#enquiry-interactive-panel").is_visible()
                # Link navigates cleanly to separate Enquiry Lab dashboard
                page.locator("#open-enquiry-lab-link").click()
                page.wait_for_url("**/enquiry_lab.html", timeout=5000)
                assert page.locator("#synthetic-generator-card").is_visible()
                assert page.locator("#lab-history-table").is_visible()
                # Navigate back cleanly
                page.locator("#back-main-dashboard-link").click()
                page.wait_for_url("**/index.html", timeout=5000)
                assert page.locator("#enquiry-csv-section").is_visible()
            finally:
                browser.close()

        # Verify external artifact update auto-refreshes both / and /enquiry_lab.html on GET
        enquiry_tests.append_enquiry_history(
            artifacts_dir / "enquiry_tests",
            {
                "run_id": "ext-001",
                "kind": "test",
                "timestamp": "2026-12-09 12:30 IST",
                "status": "passed",
                "parameters": {"target_mode": "live", "dataset": "external.csv", "row_count": 3},
                "results": {"passed": 3, "failed": 0, "total": 3, "pass_rate": 1.0, "duration_seconds": 1.1},
            },
        )
        refreshed_lab = urllib.request.urlopen(f"{base}/enquiry_lab.html", timeout=5).read().decode("utf-8")
        assert "external.csv" in refreshed_lab
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    from agentic_qa.dashboard_server import _safe_csv_filename

    assert _safe_csv_filename('bad"name\r\n.csv') == "bad_name_.csv"
    assert _safe_csv_filename("..\\..\\evil.csv") == "evil.csv"


def test_synthetic_label_mismatches_are_logged_and_surfaced(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import logging

    # 1. Direct _postprocess_cases logs warnings and records mismatches_out
    raw_cases = [
        enquiry_tests.EnquiryTestCase("mm-1", "रर", "7823456190", enquiry_tests.ERR_INVALID_NAME),
        enquiry_tests.EnquiryTestCase("mm-ok", "Vikram Kulkarni", "9823456190", ""),
    ]
    mismatches: list[dict[str, str]] = []
    with caplog.at_level(logging.WARNING, logger="agentic_qa.enquiry_synthetic"):
        cleaned = enquiry_synthetic._postprocess_cases(raw_cases, mismatches_out=mismatches)
    assert cleaned[0].expected_error == ""
    assert len(mismatches) == 1
    assert mismatches[0]["case_id"] == "mm-1"
    assert mismatches[0]["model_expected_error"] == enquiry_tests.ERR_INVALID_NAME
    assert mismatches[0]["mirror_expected_error"] == ""
    assert any("Synthetic label mismatch for mm-1" in rec.message for rec in caplog.records)

    # 2. generate_synthetic_cases + CLI + Enquiry Lab HTML surface mismatches
    fake_raw_json = json.dumps(
        {
            "cases": [
                {
                    "case_id": "mm-cli-1",
                    "name": "Vikram..Joshi",
                    "phone": "8765432109",
                    "expected_error": enquiry_tests.ERR_INVALID_NAME,
                },
                {
                    "case_id": "mm-cli-2",
                    "name": "Meera Nair",
                    "phone": "9876543210",
                    "expected_error": "",
                },
            ]
        },
        ensure_ascii=False,
    )
    artifacts_dir = tmp_path / "artifacts"
    history_dir = artifacts_dir / "enquiry_tests"
    out_csv = history_dir / "generated" / "mm.csv"

    with patch.object(
        enquiry_synthetic,
        "call_synthetic_model",
        return_value=(
            fake_raw_json,
            {"input_tokens": 50, "output_tokens": 50, "total_tokens": 100},
            "gemini-3.5-flash-lite",
        ),
    ):
        rc = enquiry_synthetic.main(
            [
                "--rows",
                "2",
                "--languages",
                "Hindi",
                "--output",
                str(out_csv),
                "--history-dir",
                str(history_dir),
            ]
        )
    assert rc == 0
    captured = capsys.readouterr()
    assert "1 row(s) had model expected_error mismatches" in captured.err
    assert "mm-cli-1" in captured.err

    history = enquiry_tests.load_enquiry_history(history_dir)
    assert len(history) == 1
    assert history[0]["results"]["label_mismatches_count"] == 1
    assert history[0]["results"]["label_mismatches"][0]["case_id"] == "mm-cli-1"

    lab_html = enquiry_dashboard.render_enquiry_lab_html(
        enquiry_dashboard.build_enquiry_lab_data(artifacts_dir)
    )
    assert "1 label mismatch" in lab_html


def test_show_prompt_seed_alignment_api_timeout_and_concurrent_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import re

    # M2: call_synthetic_model passes explicit timeout to interactions.create
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured_kwargs: dict = {}

    class _TimeoutCheckInteractions:
        def create(self, **kwargs):
            captured_kwargs.update(kwargs)
            return SimpleNamespace(
                output_text='{"cases": []}',
                usage=SimpleNamespace(total_input_tokens=1, total_output_tokens=1, total_tokens=2),
            )

    class _TimeoutCheckClient:
        def __init__(self, api_key: str) -> None:
            self.interactions = _TimeoutCheckInteractions()

    import google.genai as real_genai

    with patch.object(real_genai, "Client", _TimeoutCheckClient):
        enquiry_synthetic.call_synthetic_model(prompt="p", model_name="gemini-3.5-flash")
    assert captured_kwargs["timeout"] == enquiry_synthetic.DEFAULT_API_TIMEOUT_SECONDS

    # M8: --show-prompt prints the exact same Variation seed sent to call_synthetic_model
    sent_prompts: list[str] = []
    fake_raw = json.dumps(
        {"cases": [{"case_id": "s1", "name": "Vikram Kulkarni", "phone": "9876543210", "expected_error": ""}]}
    )

    def fake_call(**kw):
        sent_prompts.append(kw["prompt"])
        return fake_raw, {"input_tokens": 10, "output_tokens": 10, "total_tokens": 20}, "gemini-3.5-flash"

    with patch.object(enquiry_synthetic, "call_synthetic_model", side_effect=fake_call):
        rc = enquiry_synthetic.main(
            [
                "--rows",
                "1",
                "--languages",
                "Hindi",
                "--show-prompt",
                "--no-history",
                "--output",
                str(tmp_path / "out.csv"),
            ]
        )
    assert rc == 0
    printed = capsys.readouterr().out
    printed_seed = re.search(r"Variation seed: `([^`]+)`", printed)
    sent_seed = re.search(r"Variation seed: `([^`]+)`", sent_prompts[0])
    assert printed_seed is not None and sent_seed is not None
    assert printed_seed.group(1) == sent_seed.group(1)

    # M2: concurrent append_enquiry_history calls do not lose updates
    hist_dir = tmp_path / "concurrent_hist"
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            enquiry_tests.append_enquiry_history(
                hist_dir,
                {"run_id": f"t-{idx}", "kind": "test", "parameters": {}, "results": {}},
                max_entries=50,
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert errors == []
    saved = enquiry_tests.load_enquiry_history(hist_dir)
    assert len(saved) == 12
    assert {r["run_id"] for r in saved} == {f"t-{i}" for i in range(12)}


def test_wave1_clamp_name_and_synthetic_failover_error_propagation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import google.genai as real_genai
    from agentic_qa import model_rotation

    # H5: _clamp_name_for_dom trims trailing separators on >60-char valid names
    hyphen_cut = "A" * 59 + "-Patil"
    clamped_h = enquiry_synthetic._clamp_name_for_dom(hyphen_cut)
    assert clamped_h == "A" * 59
    assert enquiry_synthetic.evaluate_expected_error(clamped_h, "9876543210") == ""

    space_dot_cut = "A" * 58 + " .Patil"
    clamped_sd = enquiry_synthetic._clamp_name_for_dom(space_dot_cut)
    assert clamped_sd == "A" * 58
    assert enquiry_synthetic.evaluate_expected_error(clamped_sd, "9876543210") == ""

    # H4: 503 on m1 followed by shared-bucket 429 on m2 covering m3 re-raises the real API error
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_COOLDOWN_PATH", str(tmp_path / "cd.json"))
    model_rotation.reset_model_rotation()

    calls: list[str] = []

    class _FakeInteractions:
        def create(self, **kw):
            m = kw["model"]
            calls.append(m)
            if m == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE")
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED {'quotaDimensions': {'model': 'gemini-3.6-flash'}, 'retryDelay': '120s'}"
            )

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            self.interactions = _FakeInteractions()

    with patch.object(real_genai, "Client", _FakeClient):
        with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
            enquiry_synthetic.call_synthetic_model(
                prompt="p",
                model_name="gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.6-flash",
            )
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]


def test_wave3_script_js_browser_parity_with_python_mirror(tmp_path: Path) -> None:
    """M15: Verify evaluate_expected_error() matches actual fixtures/script.js in Chromium."""
    from agentic_qa.server import serve_fixtures

    parity_cases = [
        enquiry_tests.EnquiryTestCase("p-1", "Ramesh Patil", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("p-2", "रमेश पाटील", "+91 98765 43210", ""),
        enquiry_tests.EnquiryTestCase("p-3", "डॉ. А. P. J. Kalam", "098230-12345", ""),
        enquiry_tests.EnquiryTestCase("p-4", "தமிழ் அழகன்", "91(60000)00000", ""),
        enquiry_tests.EnquiryTestCase("p-5", "   ", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("p-6", "Ramesh123", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("p-7", "Ramesh Patil", "5876543210", ""),
        enquiry_tests.EnquiryTestCase("p-8", "Ramesh Patil", "   ", ""),
        enquiry_tests.EnquiryTestCase("p-9", "=CMD|'/C calc'!A0", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("p-10", "A\u200bB", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("p-11", "S. K.", "9876543210", ""),
        enquiry_tests.EnquiryTestCase("p-12", "Ramesh-Patil.", "9876543210", ""),
    ]
    labeled = [
        enquiry_tests.EnquiryTestCase(
            c.case_id,
            c.name,
            c.phone,
            enquiry_synthetic.evaluate_expected_error(c.name, c.phone),
        )
        for c in parity_cases
    ]
    csv_path = tmp_path / "parity.csv"
    enquiry_synthetic.write_enquiry_csv(labeled, csv_path)
    with serve_fixtures("fixtures") as url:
        payload = enquiry_tests.run_enquiry_csv(
            csv_path,
            url,
            output_dir=tmp_path / "parity_out",
            record_history=False,
        )
    assert payload["failed"] == 0, [r for r in payload["results"] if not r["passed"]]
    assert payload["passed"] == len(labeled)
