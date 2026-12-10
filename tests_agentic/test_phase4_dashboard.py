from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from agentic_qa import dashboard
from agentic_qa.server import serve_fixtures


def _write_sample_artifacts(root: Path) -> Path:
    (root / "phase2a").mkdir(parents=True, exist_ok=True)
    (root / "phase2a" / "summary.json").write_text(
        json.dumps({"overall_status": "healthy", "passed": 5, "total": 5}),
        encoding="utf-8",
    )
    (root / "phase2a" / "test_plan.json").write_text(
        json.dumps(
            {
                "target_url": "http://127.0.0.1:8000",
                "summary": "Advisory plan",
                "cases": [{"id": "og-tags", "priority": "low", "title": "Check OG tags"}],
            }
        ),
        encoding="utf-8",
    )
    (root / "phase2a" / "triage.json").write_text(
        json.dumps({"summary": "All 5 advisory tests passed."}),
        encoding="utf-8",
    )

    (root / "phase2b").mkdir(parents=True, exist_ok=True)
    (root / "phase2b" / "phase2b_summary.json").write_text(
        json.dumps({"a11y_violations_count": 2, "visual_status": "pass"}),
        encoding="utf-8",
    )
    (root / "phase2b" / "a11y_report.json").write_text(
        json.dumps(
            {
                "violations": [
                    {
                        "id": "color-contrast",
                        "impact": "serious",
                        "help": "Elements must meet minimum contrast",
                        "nodes_count": 5,
                        "targets": [".eyebrow"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "phase2b" / "visual_review.json").write_text(
        json.dumps({"summary": "Layout clean on desktop and mobile."}),
        encoding="utf-8",
    )
    (root / "phase2b" / "personas_report.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "persona_name": "Walk-in Customer",
                        "viewport": "375x812",
                        "goal_completed": True,
                        "clarity_score": 5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    (root / "phase3").mkdir(parents=True, exist_ok=True)
    (root / "phase3" / "benchmark_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "detection_rate_combined": 1.0,
                    "false_positive_rate_phase1": 0.0,
                    "false_positive_rate_agentic": 0.0,
                    "healing_accuracy": 1.0,
                    "total_tokens": 100987,
                    "actual_free_tier_usd": 0.0,
                    "estimated_paid_equivalent_usd": 0.014966,
                    "total_latency_seconds": 362.66,
                },
                "scenarios": [
                    {
                        "scenario_id": "baseline",
                        "category": "baseline",
                        "phase1_passed": 13,
                        "phase1_total": 13,
                        "new_a11y_violations": [],
                        "agentic_ran": True,
                        "agentic_status": "healthy",
                        "agentic_passed": 4,
                        "agentic_total": 4,
                        "combined_detected": False,
                        "heal_attempted": False,
                        "total_tokens": 11258,
                        "latency_seconds": 30.14,
                    },
                    {
                        "scenario_id": "selector_drift_form_id",
                        "category": "selector_drift",
                        "phase1_passed": 5,
                        "phase1_total": 13,
                        "new_a11y_violations": [],
                        "agentic_ran": True,
                        "agentic_status": "issues_found",
                        "agentic_passed": 3,
                        "agentic_total": 6,
                        "combined_detected": True,
                        "heal_attempted": True,
                        "heal_verified_passing": True,
                        "heal_old_selector": "#enquiry-form",
                        "heal_new_selector": "#quote-enquiry-form",
                        "total_tokens": 22005,
                        "latency_seconds": 108.53,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_dashboard_generation_history_and_playwright_render(tmp_path: Path) -> None:
    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    junit_path = tmp_path / "phase1.xml"
    junit_path.write_text(
        '<testsuite tests="13" failures="0" errors="0" skipped="0"></testsuite>',
        encoding="utf-8",
    )

    out_dir = tmp_path / "dashboard"
    # Run twice to verify history appends cleanly
    dashboard.generate_dashboard(artifacts_root, out_dir, phase1_junit=junit_path)
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir, phase1_junit=junit_path)

    assert html_path.is_file()
    data = json.loads((out_dir / "dashboard_data.json").read_text(encoding="utf-8"))
    assert len(data["history"]) == 2
    assert data["phase1"]["passed"] == 13

    # Verify rendered dashboard in headless Chromium (desktop + 375px mobile, filter buttons)
    console_errors: list[str] = []
    with serve_fixtures(out_dir) as url:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.goto(url, wait_until="load")

                assert "Sharda Engineering Works" in page.title()
                assert page.locator("#benchmark-table tbody tr").count() == 2

                # Filter to selector_drift only
                page.locator('button.filter-btn[data-filter="selector_drift"]').click()
                visible_rows = page.locator("#benchmark-table tbody tr:visible").count()
                assert visible_rows == 1

                # Verify collapsible test result sections + Collapse all / Expand all header button
                assert page.locator("#benchmark-table").is_visible()
                page.locator("#phase3-toggle").click()
                assert page.locator("#benchmark-table").is_hidden()
                page.locator("#phase3-toggle").click()
                assert page.locator("#benchmark-table").is_visible()

                page.locator("#enquiry-results-toggle").click()
                assert page.locator("#enquiry-csv-table").is_hidden()
                page.locator("#enquiry-results-toggle").click()
                assert page.locator("#enquiry-csv-table").is_visible()

                page.locator("#toggle-sections-btn").click()
                assert page.locator("#benchmark-table").is_hidden()
                assert page.locator("#enquiry-csv-table").is_hidden()
                page.locator("#toggle-sections-btn").click()
                assert page.locator("#benchmark-table").is_visible()
                assert page.locator("#enquiry-csv-table").is_visible()

                # Mobile 375px overflow check
                page.set_viewport_size({"width": 375, "height": 812})
                overflow = page.evaluate(
                    "() => document.documentElement.scrollWidth > document.documentElement.clientWidth"
                )
                assert overflow is False
            finally:
                browser.close()

    assert console_errors == []


def test_dashboard_renders_failed_tests_for_phase1_phase2a_and_phase3(tmp_path: Path) -> None:
    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    (artifacts_root / "phase2a" / "execution.json").write_text(
        json.dumps(
            {
                "failures": [
                    {
                        "test_name": "test_advisory_form_select_options[chromium]",
                        "message": "AssertionError: expected option value attribute",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (artifacts_root / "phase2a" / "triage.json").write_text(
        json.dumps(
            {
                "summary": "1 test failed out of 4.",
                "findings": [
                    {
                        "test_name": "test_advisory_form_select_options",
                        "classification": "test_flaky_or_broken_script",
                        "severity": "low",
                        "root_cause": "Option elements omit explicit value attributes.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Fallback enrichment from phase3/<scenario>/phase1_junit.xml + phase2a artifacts
    scen_dir = artifacts_root / "phase3" / "selector_drift_form_id"
    (scen_dir / "phase2a").mkdir(parents=True, exist_ok=True)
    (scen_dir / "phase1_junit.xml").write_text(
        '<testsuite tests="13" failures="1" errors="0" skipped="0">'
        '<testcase name="test_enquiry_form_rejects_empty[chromium]">'
        '<failure message="TimeoutError: #enquiry-form not found"/>'
        "</testcase></testsuite>",
        encoding="utf-8",
    )
    (scen_dir / "phase2a" / "execution.json").write_text(
        json.dumps(
            {
                "failures": [
                    {
                        "test_name": "test_advisory_quote_submit[chromium]",
                        "message": "Timeout waiting for submit response",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (scen_dir / "phase2a" / "triage.json").write_text(
        json.dumps(
            {
                "findings": [
                    {
                        "test_name": "test_advisory_quote_submit[chromium]",
                        "classification": "real_bug",
                        "severity": "high",
                        "root_cause": "Form ID drifted breaking handler.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    junit_path = tmp_path / "phase1.xml"
    junit_path.write_text(
        '<testsuite tests="13" failures="1" errors="0" skipped="0">'
        '<testcase name="test_broken_nav_link[chromium]">'
        '<failure message="AssertionError: expected #services"/>'
        "</testcase></testsuite>",
        encoding="utf-8",
    )

    # Empty failure lists in benchmark_results.json must NOT be overwritten by stale disk files
    clean_scen_dir = artifacts_root / "phase3" / "baseline" / "phase2a"
    clean_scen_dir.mkdir(parents=True, exist_ok=True)
    (clean_scen_dir / "triage.json").write_text(
        json.dumps(
            {
                "findings": [
                    {
                        "test_name": "stale_aborted_run_error",
                        "classification": "test_flaky_or_broken_script",
                        "severity": "medium",
                        "root_cause": "Stale error from aborted run.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    p3_json = artifacts_root / "phase3" / "benchmark_results.json"
    p3_payload = json.loads(p3_json.read_text(encoding="utf-8"))
    p3_payload["scenarios"][0]["agentic_failures"] = []
    p3_payload["scenarios"][0]["phase1_failures"] = []
    p3_json.write_text(json.dumps(p3_payload), encoding="utf-8")

    out_dir = tmp_path / "dashboard"
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir, phase1_junit=junit_path)
    html_text = html_path.read_text(encoding="utf-8")
    data = json.loads((out_dir / "dashboard_data.json").read_text(encoding="utf-8"))

    assert data["phase3"]["scenarios"][0]["agentic_failures"] == []
    assert "stale_aborted_run_error" not in html_text

    assert data["phase1"]["failures"][0]["test_name"] == "test_broken_nav_link[chromium]"
    assert data["phase2a"]["failures"][0]["classification"] == "test_flaky_or_broken_script"
    drift_scen = data["phase3"]["scenarios"][1]
    assert drift_scen["phase1_failures"][0]["test_name"] == "test_enquiry_form_rejects_empty[chromium]"
    assert drift_scen["agentic_failures"][0]["test_name"] == "test_advisory_quote_submit[chromium]"

    assert "test_broken_nav_link[chromium]" in html_text
    assert "test_advisory_form_select_options[chromium]" in html_text
    assert "Option elements omit explicit value attributes." in html_text
    assert "test_enquiry_form_rejects_empty[chromium]" in html_text
    assert "test_advisory_quote_submit[chromium]" in html_text
    assert "Form ID drifted breaking handler." in html_text
    assert 'id="save-pdf-btn"' in html_text
    assert 'id="theme-toggle-btn"' in html_text
    assert ':root[data-theme="dark"]' in html_text
    assert "@media print" in html_text
    assert "Sharda_QA_Report_" in html_text
    assert "Phase 3 Scenario Breakdown (Expected Detections vs. Script Errors)" in html_text
    assert 'class="fail-pill fail-pill-ok no-print"' in html_text
    assert "1 detected ▾" in html_text
    assert "Phase 1 Expected Detections (Fault Caught)" in html_text
    assert "Agentic Expected Detections" in html_text
    assert 'class="p3-scenario-fail"' in html_text


def test_dashboard_distinguishes_script_errors_and_baseline_false_positives(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "artifacts"
    (artifacts_root / "phase3").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "phase3" / "benchmark_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "detection_rate_combined": 1.0,
                    "false_positive_rate_phase1": 1.0,
                    "false_positive_rate_agentic": 0.0,
                    "healing_accuracy": 1.0,
                },
                "scenarios": [
                    {
                        "scenario_id": "baseline",
                        "category": "baseline",
                        "phase1_passed": 15,
                        "phase1_total": 16,
                        "new_a11y_violations": [],
                        "agentic_ran": True,
                        "agentic_status": "healthy",
                        "agentic_passed": 5,
                        "agentic_total": 5,
                        "combined_detected": False,
                        "heal_attempted": False,
                        "phase1_failures": [
                            {"test_name": "test_flaky_nav[chromium]", "message": "Timeout"}
                        ],
                        "agentic_failures": [
                            {
                                "test_name": "test_advisory_baseline_script[chromium]",
                                "message": "AssertionError: bad input",
                                "classification": "test_flaky_or_broken_script",
                                "severity": "medium",
                                "root_cause": "Invalid name input in test script.",
                            },
                            {
                                "test_name": "test_advisory_baseline_fp[chromium]",
                                "message": "AssertionError: false bug",
                                "classification": "real_bug",
                                "severity": "high",
                                "root_cause": "Mistaken real_bug on baseline.",
                            },
                        ],
                    },
                    {
                        "scenario_id": "broken_image_path",
                        "category": "bug",
                        "phase1_passed": 15,
                        "phase1_total": 16,
                        "new_a11y_violations": [],
                        "agentic_ran": True,
                        "agentic_status": "issues_found",
                        "agentic_passed": 3,
                        "agentic_total": 5,
                        "combined_detected": True,
                        "heal_attempted": False,
                        "phase1_failures": [
                            {"test_name": "test_assets[chromium]", "message": "naturalWidth=0"}
                        ],
                        "agentic_failures": [
                            {
                                "test_name": "test_advisory_bad[chromium]",
                                "message": "AttributeError: toHave_count",
                                "classification": "test_flaky_or_broken_script",
                                "severity": "low",
                                "root_cause": "Wrong Playwright method casing.",
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "dashboard"
    html_text = dashboard.generate_dashboard(artifacts_root, out_dir).read_text(encoding="utf-8")

    assert 'class="fail-pill fail-pill-bad no-print"' in html_text
    assert 'class="fail-pill fail-pill-warn no-print"' in html_text
    assert 'class="fail-pill fail-pill-ok no-print"' in html_text
    assert "1 false pos, 1 script err ▾" in html_text
    assert "1 script error ▾" in html_text
    assert "Phase 1 Unexpected Failures (False Positive)" in html_text
    assert "Agentic Unexpected Failures (False Positive)" in html_text
    assert "Agentic Script Errors (Unexpected)" in html_text


def test_dashboard_uses_ist_history_targets_and_ascending_phase_order(tmp_path: Path) -> None:
    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    out_dir = tmp_path / "dashboard"
    data_path = out_dir / "dashboard_data.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path.write_text(
        json.dumps(
            {
                "history": [
                    {
                        "timestamp": "2026-12-08 19:46 UTC",
                        "phase1": "16/16",
                        "phase2a_status": "healthy",
                        "a11y_violations": 2,
                        "visual_status": "warnings",
                        "detection_rate": 1.0,
                        "healing_accuracy": 1.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    html_path = dashboard.generate_dashboard(artifacts_root, out_dir)
    html_text = html_path.read_text(encoding="utf-8")
    data = json.loads(data_path.read_text(encoding="utf-8"))

    assert data["generated_at"].endswith("IST")
    # 19:46 UTC converts to 01:16 IST (+05:30 next day)
    assert data["history"][0]["timestamp"] == "2026-12-09 01:16 IST"
    assert data["history"][1]["timestamp"].endswith("IST")
    assert data["history"][1]["target"] == "local fixtures / https://sharda-engg.in"

    assert "Time (IST)" in html_text
    assert "<th>Target</th>" in html_text
    assert "2026-12-09 01:16 IST" in html_text
    assert "<td><code>—</code></td>" in html_text

    # Sections appear in ascending phase order: Phase 2A -> Phase 2B -> Phase 3 -> History
    idx_p2a = html_text.index('id="phase2a-section"')
    idx_p2b = html_text.index('id="phase2b-section"')
    idx_p3 = html_text.index('id="phase3-section"')
    idx_hist = html_text.index('id="history-section"')
    assert idx_p2a < idx_p2b < idx_p3 < idx_hist


def test_dashboard_cli_exports_pdf_report(tmp_path: Path) -> None:
    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    out_dir = tmp_path / "dashboard"
    custom_pdf = tmp_path / "custom" / "report.pdf"

    rc = dashboard.main(
        [
            "--artifacts-dir",
            str(artifacts_root),
            "--output-dir",
            str(out_dir),
            "--pdf",
        ]
    )
    assert rc == 0
    default_pdfs = list(out_dir.glob("qa_report_*.pdf"))
    assert len(default_pdfs) == 1
    assert default_pdfs[0].read_bytes().startswith(b"%PDF-")

    rc_custom = dashboard.main(
        [
            "--artifacts-dir",
            str(artifacts_root),
            "--output-dir",
            str(out_dir),
            "--pdf-path",
            str(custom_pdf),
        ]
    )
    assert rc_custom == 0
    assert custom_pdf.is_file()
    assert custom_pdf.read_bytes().startswith(b"%PDF-")


def test_dashboard_renders_enquiry_csv_results_and_interactive_server(tmp_path: Path) -> None:
    import threading
    import urllib.request
    from agentic_qa.dashboard_server import create_dashboard_server

    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    (artifacts_root / "enquiry_tests").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "enquiry_tests" / "results.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-09 02:00 IST",
                "target": "https://sharda-engg.in",
                "dataset": "synthetic.csv",
                "total": 1,
                "passed": 1,
                "failed": 0,
                "duration_seconds": 1.2,
                "results": [
                    {
                        "case_id": "syn-001",
                        "name": "Ramesh Patil",
                        "phone": "9876543210",
                        "expected_error": "",
                        "actual_error": "",
                        "passed": True,
                        "wa_opened_count": 1,
                        "failure_reason": "",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "dashboard"
    server = create_dashboard_server(
        artifacts_dir=artifacts_root,
        output_dir=out_dir,
        port=0,
        fixtures_dir=Path("fixtures"),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        tmpl_text = urllib.request.urlopen(f"{base}/api/enquiry/template", timeout=5).read().decode("utf-8")
        assert tmpl_text.startswith("case_id,name,phone,expected_error")

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.goto(base, wait_until="load")

                panel = page.locator("#enquiry-interactive-panel")
                panel.wait_for(state="visible", timeout=5000)
                assert "1/1 passed" in page.locator("#enq-summary-badge").inner_text()

                page.locator("#csv-editor").fill(
                    "case_id,name,phone,expected_error\n"
                    "c-1,Ramesh Patil,9876543210,\n"
                    "c-2,,9876543210,Please enter your name.\n"
                )
                page.locator("#csv-target-select").select_option("fixtures")
                page.locator("#csv-run-btn").click()

                page.locator("#csv-status").wait_for(state="visible")
                page.wait_for_function(
                    "() => (document.getElementById('enq-summary-badge')?.innerText || '').includes('2/2 passed')",
                    timeout=15000,
                )
                assert page.locator("#enquiry-csv-tbody tr").count() == 2
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_dashboard_save_pdf_print_guard_and_server_security(tmp_path: Path) -> None:
    import io
    from unittest.mock import patch
    from agentic_qa.dashboard_server import _DashboardRequestHandler

    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    p3_json = artifacts_root / "phase3" / "benchmark_results.json"
    p3_data = json.loads(p3_json.read_text(encoding="utf-8"))
    p3_data["scenarios"][1]["phase1_failures"] = [
        {"test_name": "test_form_id[chromium]", "message": "TimeoutError: #enquiry-form"}
    ]
    p3_json.write_text(json.dumps(p3_data), encoding="utf-8")

    out_dir = tmp_path / "dashboard"
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir)
    html_text = html_path.read_text(encoding="utf-8")
    assert "printPrepared" in html_text
    assert ":root, :root[data-theme=\"dark\"]" not in html_text

    # Verify Save as PDF button restores closed <details> after afterprint even when beforeprint fires
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            page.evaluate("() => { window.print = () => window.dispatchEvent(new Event('beforeprint')); }")
            detail = page.locator("details.p3-scenario-fail").first
            assert detail.evaluate("el => el.open") is False
            page.locator("#save-pdf-btn").click()
            assert detail.evaluate("el => el.open") is True
            page.evaluate("() => window.dispatchEvent(new Event('afterprint'))")
            assert detail.evaluate("el => el.open") is False
        finally:
            browser.close()

    # Verify _DashboardRequestHandler security & uploads subdirectory without binding sockets
    handler = _DashboardRequestHandler.__new__(_DashboardRequestHandler)
    handler.artifacts_dir = artifacts_root
    handler.output_dir = out_dir
    handler.fixtures_dir = Path("fixtures")
    handler.phase1_junit = None
    handler.run_lock = __import__("threading").Lock()
    handler.headers = {"Origin": "https://evil.example", "Host": "127.0.0.1:8000"}
    sent: list[tuple[int, dict]] = []
    handler._send_json = lambda payload, status=200: sent.append((int(status), payload))
    handler._handle_run()
    assert sent[-1][0] == 403 and "cross-origin" in sent[-1][1]["error"]

    payload_bytes = json.dumps({"csv_text": "case_id,name,phone,expected_error\nc1,Ram,9876543210,\n", "dataset_name": "synthetic.csv", "target": "fixtures"}).encode("utf-8")
    handler.headers = {
        "Origin": "http://127.0.0.1:8000",
        "Host": "127.0.0.1:8000",
        "Content-Type": "text/plain",
        "Content-Length": str(len(payload_bytes)),
    }
    handler.rfile = io.BytesIO(payload_bytes)
    handler._handle_run()
    assert sent[-1][0] == 400 and "application/json" in sent[-1][1]["error"]

    handler.headers["Content-Type"] = "application/json"
    handler.rfile = io.BytesIO(payload_bytes)
    with patch("agentic_qa.dashboard_server.run_enquiry_csv", return_value={"total": 1, "passed": 1, "failed": 0}) as mock_run:
        handler._handle_run()
    assert sent[-1][0] == 200
    saved_dataset = Path(mock_run.call_args[0][0])
    assert saved_dataset.parent.name == "uploads"
    assert saved_dataset.name == "synthetic.csv"


def test_dashboard_resilience_escaping_print_storage_and_server_hardening(tmp_path: Path) -> None:
    import io
    import threading
    from unittest.mock import patch
    from agentic_qa.dashboard_server import _DashboardRequestHandler

    # M3: corrupt JSON, null numeric fields, HTML payloads in numeric/score fields
    artifacts_root = tmp_path / "artifacts"
    (artifacts_root / "phase2a").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "phase2a" / "triage.json").write_text("{not valid json", encoding="utf-8")
    (artifacts_root / "phase2b").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "phase2b" / "a11y_report.json").write_text(
        json.dumps({"violations": [{"id": "x", "impact": "serious", "help": "h", "nodes_count": "<img src=x onerror=1>", "targets": []}]}),
        encoding="utf-8",
    )
    (artifacts_root / "phase2b" / "personas_report.json").write_text(
        json.dumps({"results": [{"persona_name": "P", "viewport": "375x812", "goal_completed": True, "clarity_score": "<script>alert(1)</script>"}]}),
        encoding="utf-8",
    )
    (artifacts_root / "phase3").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "phase3" / "benchmark_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "total_tokens": None,
                    "actual_free_tier_usd": None,
                    "estimated_paid_equivalent_usd": None,
                    "total_latency_seconds": None,
                },
                "scenarios": [
                    {
                        "scenario_id": "../../outside",
                        "category": "bug",
                        "total_tokens": None,
                        "latency_seconds": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "dashboard"
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir)
    html_text = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "<img src=x onerror=1>" not in html_text
    assert "&lt;img src=x onerror=1&gt;" in html_text
    assert "if (storeKey && !printPrepared)" in html_text

    # M2: handler versioning, bool temperature rejection, non-csv/NUL dataset guard, 500 vs 400, artifact mtime
    handler = _DashboardRequestHandler.__new__(_DashboardRequestHandler)
    handler.artifacts_dir = artifacts_root
    handler.output_dir = out_dir
    handler.fixtures_dir = Path("fixtures")
    handler.phase1_junit = None
    handler.run_lock = threading.Lock()
    handler.render_lock = threading.Lock()
    sent: list[tuple[int, dict]] = []
    handler._send_json = lambda payload, status=200: sent.append((int(status), payload))

    # Reject boolean temperature (400) and non-string model (400)
    for bad_body in (
        {"row_count": 5, "temperature": True},
        {"row_count": 5, "model": ["bad"]},
    ):
        raw = json.dumps(bad_body).encode("utf-8")
        handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
        handler.rfile = io.BytesIO(raw)
        handler._handle_generate()
        assert sent[-1][0] == 400

    # RuntimeError during generate returns 500 (not 400)
    ok_body = json.dumps({"row_count": 5}).encode("utf-8")
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(ok_body))}
    handler.rfile = io.BytesIO(ok_body)
    with patch("agentic_qa.enquiry_synthetic.generate_synthetic_cases", side_effect=RuntimeError("API down")):
        handler._handle_generate()
    assert sent[-1][0] == 500

    # Modified CSV with same dataset_name does not clobber existing upload
    csv_v1 = "case_id,name,phone,expected_error\nc1,Ram,9876543210,\n"
    csv_v2 = "case_id,name,phone,expected_error\nc2,Shyam,9876543210,\n"
    saved_paths: list[Path] = []
    for content in (csv_v1, csv_v2):
        raw = json.dumps({"csv_text": content, "dataset_name": "edited.csv", "target": "fixtures"}).encode("utf-8")
        handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
        handler.rfile = io.BytesIO(raw)
        with patch("agentic_qa.dashboard_server.run_enquiry_csv", return_value={"total": 1, "passed": 1, "failed": 0}) as m_run:
            handler._handle_run()
            saved_paths.append(Path(m_run.call_args[0][0]))
    assert saved_paths[0].name == "edited.csv"
    assert saved_paths[1].name != "edited.csv"
    assert saved_paths[0].read_text(encoding="utf-8") == csv_v1
    assert saved_paths[1].read_text(encoding="utf-8") == csv_v2

    # Non-CSV file and NUL byte in /api/enquiry/dataset return 404 cleanly
    (artifacts_root / "enquiry_tests" / "uploads" / ".DS_Store").write_text("junk", encoding="utf-8")
    for bad_q in ("uploads/.DS_Store", "uploads/bad%00.csv"):
        handler.path = f"/api/enquiry/dataset?name={bad_q}"
        handler.do_GET()
        assert sent[-1][0] == 404

    # _latest_artifact_mtime includes phase2a/execution.json and phase2b/a11y_report.json
    exec_json = artifacts_root / "phase2a" / "execution.json"
    exec_json.write_text("{}", encoding="utf-8")
    assert handler._latest_artifact_mtime(include_main=True) >= exec_json.stat().st_mtime


def test_dashboard_cli_defaults_to_dual_dashboards_and_static_only(tmp_path: Path) -> None:
    import urllib.request
    from unittest.mock import patch
    from agentic_qa import dashboard_server

    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    p1_dir = artifacts_root / "phase1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    junit_path = p1_dir / "junit.xml"
    junit_path.write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0"><testcase name="test_ok"/></testsuite>',
        encoding="utf-8",
    )
    out_dir = tmp_path / "dashboard"

    # Default serves both dashboards and auto-detects artifacts/phase1/junit.xml.
    with patch("agentic_qa.dashboard_server.serve_dashboards", return_value=0) as mock_both:
        rc = dashboard.main(["--artifacts-dir", str(artifacts_root), "--output-dir", str(out_dir)])
    assert rc == 0
    mock_both.assert_called_once()
    assert mock_both.call_args.kwargs["phase1_junit"] == junit_path
    assert mock_both.call_args.kwargs["port"] == 8000
    assert mock_both.call_args.kwargs["lab_port"] == 8010

    # --no-lab serves only the Main QA Dashboard.
    with patch("agentic_qa.dashboard_server.serve_dashboard", return_value=0) as mock_single:
        rc_nolab = dashboard.main(
            ["--no-lab", "--artifacts-dir", str(artifacts_root), "--output-dir", str(out_dir)]
        )
    assert rc_nolab == 0
    mock_single.assert_called_once()
    assert mock_single.call_args.kwargs["phase1_junit"] == junit_path

    # --static-only builds index.html and exits without serving.
    with (
        patch("agentic_qa.dashboard_server.serve_dashboards", return_value=0) as mock_no_both,
        patch("agentic_qa.dashboard_server.serve_dashboard", return_value=0) as mock_no_single,
    ):
        rc_static = dashboard.main(
            ["--static-only", "--artifacts-dir", str(artifacts_root), "--output-dir", str(out_dir)]
        )
    assert rc_static == 0
    assert (out_dir / "index.html").is_file()
    mock_no_both.assert_not_called()
    mock_no_single.assert_not_called()

    # serve_dashboards starts both servers on ephemeral ports and shuts down cleanly on Ctrl+C.
    orig_create = dashboard_server.create_dashboard_server
    lab_server_holder: list[object] = []
    lab_status: list[dict] = []

    def _wrapped_create(*args, **kwargs):
        srv = orig_create(*args, **kwargs)
        if kwargs.get("ensure_main_dashboard", True):
            def _fake_main_serve():
                lab_port = lab_server_holder[0].server_address[1]
                raw = urllib.request.urlopen(f"http://127.0.0.1:{lab_port}/api/enquiry/status", timeout=5).read()
                lab_status.append(json.loads(raw.decode("utf-8")))
                raise KeyboardInterrupt()

            srv.serve_forever = _fake_main_serve  # type: ignore[method-assign]
        else:
            lab_server_holder.append(srv)
        return srv

    with patch.object(dashboard_server, "create_dashboard_server", side_effect=_wrapped_create):
        rc_srv = dashboard_server.serve_dashboards(
            artifacts_dir=artifacts_root,
            output_dir=out_dir,
            lab_output_dir=tmp_path / "enquiry_lab",
            port=0,
            lab_port=0,
            fixtures_dir=Path("fixtures"),
            phase1_junit=junit_path,
        )
    assert rc_srv == 0
    assert lab_status == [{"interactive": True}]
    assert (tmp_path / "enquiry_lab" / "enquiry_lab.html").is_file()
    # H3: Dual-dashboard mode wires cross-port links between Main QA Dashboard and Enquiry Lab
    main_html = (out_dir / "index.html").read_text(encoding="utf-8")
    lab_html = (tmp_path / "enquiry_lab" / "enquiry_lab.html").read_text(encoding="utf-8")
    assert f"http://127.0.0.1:{lab_server_holder[0].server_address[1]}/" in main_html
    assert "Main QA Dashboard" in lab_html


def test_wave1_server_security_headers_host_check_dotfiles_and_generation_params(tmp_path: Path) -> None:
    import http.client
    import threading
    from agentic_qa.dashboard_server import create_dashboard_server
    from agentic_qa.enquiry_dashboard import _format_params_html

    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    out_dir = tmp_path / "dashboard"
    server = create_dashboard_server(
        artifacts_dir=artifacts_root,
        output_dir=out_dir,
        port=0,
        fixtures_dir=Path("fixtures"),
    )
    (out_dir / ".secret").write_text("hidden", encoding="utf-8")
    (out_dir / "sub").mkdir(exist_ok=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # H1: Security headers present on GET/HEAD, dotfiles & directories return 404
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/enquiry/status", headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        assert resp.getheader("X-Frame-Options") == "DENY"
        assert resp.getheader("X-Content-Type-Options") == "nosniff"
        assert "frame-ancestors 'none'" in (resp.getheader("Content-Security-Policy") or "")

        conn.request("HEAD", "/index.html", headers={"Host": f"127.0.0.1:{port}"})
        hresp = conn.getresponse()
        hresp.read()
        assert hresp.status == 200

        for blocked_path in ("/.secret", "/sub", "/sub/"):
            conn.request("GET", blocked_path, headers={"Host": f"127.0.0.1:{port}"})
            bresp = conn.getresponse()
            bresp.read()
            assert bresp.status == 404, blocked_path

        # H1: Disallowed Host header rejected on GET (DNS rebinding protection)
        conn.request("GET", "/api/enquiry/status", headers={"Host": "evil.example:8000"})
        eresp = conn.getresponse()
        eresp.read()
        assert eresp.status == 403

        # H1: Sec-Fetch-Site: cross-site rejected on POST
        body = json.dumps({"csv_text": "case_id,name,phone,expected_error\nc1,Ram,9876543210,\n"}).encode("utf-8")
        conn.request(
            "POST",
            "/api/enquiry/run",
            body=body,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                "Sec-Fetch-Site": "cross-site",
            },
        )
        cs_resp = conn.getresponse()
        cs_resp.read()
        assert cs_resp.status == 403

        # H2: Non-list generation_params.indic_languages rejected with 400 (does not brick Enquiry Lab)
        bad_gen = json.dumps(
            {
                "csv_text": "case_id,name,phone,expected_error\nc1,Ram,9876543210,\n",
                "generation_params": {"indic_languages": 123},
            }
        ).encode("utf-8")
        conn.request(
            "POST",
            "/api/enquiry/run",
            body=bad_gen,
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(bad_gen)),
            },
        )
        gp_resp = conn.getresponse()
        gp_resp.read()
        assert gp_resp.status == 400
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # H2 defense-in-depth: _format_params_html handles malformed history entries gracefully
    rendered = _format_params_html("test", {"indic_languages": 123, "edge_cases": "oops"})
    assert "123" in rendered


def test_wave3_dashboard_corrupt_artifacts_infinity_502_row_cap_and_port_collision(
    tmp_path: Path,
) -> None:
    import io
    import threading
    from unittest.mock import patch
    from agentic_qa.dashboard_server import (
        MAX_INTERACTIVE_CSV_ROWS,
        _DashboardRequestHandler,
        _safe_csv_filename,
        serve_dashboards,
    )
    from agentic_qa.enquiry_dashboard import render_enquiry_lab_html
    from agentic_qa.enquiry_synthetic import ModelOutputError

    # M4: nested axe-core list targets, explicit null totals, non-numeric _pct, non-dict history
    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    (artifacts_root / "phase2b" / "a11y_report.json").write_text(
        json.dumps(
            {
                "violations": [
                    {
                        "id": "color-contrast",
                        "impact": "serious",
                        "help": "contrast",
                        "nodes_count": 1,
                        "targets": [["iframe", ".btn"]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (artifacts_root / "enquiry_tests").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "enquiry_tests" / "results.json").write_text(
        json.dumps({"total": None, "passed": None, "failed": None, "results": []}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "dash_resilient"
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir)
    html_txt = html_path.read_text(encoding="utf-8")
    assert "iframe &gt; .btn" in html_txt
    assert dashboard._pct("bad") == "n/a"

    # L3: unsafe javascript: href rejected in enquiry_dashboard
    lab_html = render_enquiry_lab_html(
        {"generated_at": "2026-12-10 10:00 IST", "enquiry_tests": {"total": None, "passed": None, "results": []}},
        main_dashboard_href="javascript:alert(1)",
    )
    assert "javascript:alert(1)" not in lab_html

    # M3: long filename capped, JSON Infinity rejected (400), ModelOutputError -> 502, >500 rows -> 400
    assert len(_safe_csv_filename("a" * 400 + ".csv")) <= 125

    handler = _DashboardRequestHandler.__new__(_DashboardRequestHandler)
    handler.artifacts_dir = artifacts_root
    handler.output_dir = out_dir
    handler.fixtures_dir = Path("fixtures")
    handler.phase1_junit = None
    handler.run_lock = threading.Lock()
    handler.render_lock = threading.Lock()
    sent: list[tuple[int, dict]] = []
    handler._send_json = lambda payload, status=200: sent.append((int(status), payload))

    inf_body = b'{"row_count": Infinity}'
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(inf_body))}
    handler.rfile = io.BytesIO(inf_body)
    handler._handle_prompt()
    assert sent[-1][0] == 400

    ok_gen = json.dumps({"row_count": 5}).encode("utf-8")
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(ok_gen))}
    handler.rfile = io.BytesIO(ok_gen)
    with patch("agentic_qa.enquiry_synthetic.generate_synthetic_cases", side_effect=ModelOutputError("empty")):
        handler._handle_generate()
    assert sent[-1][0] == 502

    big_csv = "case_id,name,phone,expected_error\n" + "".join(
        f"c-{i},Ramesh Patil,9876543210,\n" for i in range(MAX_INTERACTIVE_CSV_ROWS + 2)
    )
    big_body = json.dumps({"csv_text": big_csv, "target": "fixtures"}).encode("utf-8")
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(big_body))}
    handler.rfile = io.BytesIO(big_body)
    handler._handle_run()
    assert sent[-1][0] == 400 and "capped at" in sent[-1][1]["error"]

    # M3: port collision / same output dir returns clean exit code 2 (no raw exception)
    assert serve_dashboards(artifacts_dir=artifacts_root, output_dir=out_dir, port=8000, lab_port=8000) == 2
    assert serve_dashboards(
        artifacts_dir=artifacts_root,
        output_dir=out_dir,
        lab_output_dir=out_dir,
        port=0,
        lab_port=0,
    ) == 2


def test_wave_b_corrupt_phase3_uploads_not_persisted_host_strict_ipv6_and_safe_href(
    tmp_path: Path,
) -> None:
    import io
    import threading
    from agentic_qa import enquiry_cli
    from agentic_qa.dashboard_server import (
        MAX_INTERACTIVE_CSV_ROWS,
        _DashboardRequestHandler,
        _format_bind_url,
        _safe_csv_filename,
    )
    from agentic_qa.enquiry_synthetic import ModelOutputError, _parse_generated_cases
    from agentic_qa.enquiry_tests import ERR_INVALID_PHONE
    from agentic_qa.utils import collect_agentic_failures, safe_href

    # M6: corrupt Phase 3 summary/scenarios & non-dict findings do not crash rendering
    artifacts_root = _write_sample_artifacts(tmp_path / "artifacts")
    (artifacts_root / "phase3" / "benchmark_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "total_tokens": "bad",
                    "actual_free_tier_usd": "oops",
                    "estimated_paid_equivalent_usd": None,
                },
                "scenarios": [
                    "not-a-dict",
                    {
                        "scenario_id": "s1",
                        "category": "bug",
                        "new_a11y_violations": [123, "image-alt"],
                        "total_tokens": "bad",
                        "phase1_failures": ["not-a-dict"],
                        "agentic_failures": ["not-a-dict"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "dash_b"
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir, enquiry_lab_href="java\tscript:alert(1)")
    html_txt = html_path.read_text(encoding="utf-8")
    assert "image-alt" in html_txt
    assert "javascript:alert" not in html_txt
    assert 'href="enquiry_lab.html"' in html_txt
    assert collect_agentic_failures({"failures": ["bad"]}, {"findings": ["bad"]}) == []

    # L8: safe_href blocks control chars and protocol-relative URLs
    assert safe_href("java\tscript:alert(1)") is None
    assert safe_href("//evil.example/x") is None
    assert safe_href("http://127.0.0.1:8010/") == "http://127.0.0.1:8010/"
    assert safe_href("enquiry_lab.html") == "enquiry_lab.html"

    # M7 & M8 & M10 & L6: invalid / oversized CSV leaves ZERO files in uploads/; strict Host -> 403;
    # non-iterable indic_languages -> 400; UTF-8 byte cap for Indic filenames
    indic_name = _safe_csv_filename("शारदा" * 30 + ".csv")
    assert len(indic_name.encode("utf-8")) <= 125

    handler = _DashboardRequestHandler.__new__(_DashboardRequestHandler)
    handler.artifacts_dir = artifacts_root
    handler.output_dir = out_dir
    handler.fixtures_dir = Path("fixtures")
    handler.phase1_junit = None
    handler.run_lock = threading.Lock()
    handler.render_lock = threading.Lock()
    sent: list[tuple[int, dict]] = []
    handler._send_json = lambda payload, status=200: sent.append((int(status), payload))

    uploads_dir = artifacts_root / "enquiry_tests" / "uploads"
    assert not uploads_dir.exists()
    bad_csv_body = json.dumps({"csv_text": "bad_col\n1\n", "dataset_name": "bad.csv"}).encode("utf-8")
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(bad_csv_body))}
    handler.rfile = io.BytesIO(bad_csv_body)
    handler._handle_run()
    assert sent[-1][0] == 400
    assert not uploads_dir.exists() or list(uploads_dir.iterdir()) == []

    big_csv = "case_id,name,phone,expected_error\n" + "".join(
        f"c-{i},Ramesh Patil,9876543210,\n" for i in range(MAX_INTERACTIVE_CSV_ROWS + 1)
    )
    big_body = json.dumps({"csv_text": big_csv, "dataset_name": "big.csv"}).encode("utf-8")
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(big_body))}
    handler.rfile = io.BytesIO(big_body)
    handler._handle_run()
    assert sent[-1][0] == 400
    assert not uploads_dir.exists() or list(uploads_dir.iterdir()) == []

    # M8: userinfo, invalid port, Origin without Host, bad Host on unknown POST -> 403
    for bad_headers in (
        {"Host": "evil.com@127.0.0.1:8000"},
        {"Host": "127.0.0.1:abc"},
        {"Origin": "http://127.0.0.1:9999"},
    ):
        handler.headers = bad_headers
        handler._handle_prompt()
        assert sent[-1][0] == 403, f"Expected 403 for {bad_headers}, got {sent[-1]}"

    handler.path = "/api/does-not-exist"
    handler.headers = {"Host": "evil.example:8000"}
    handler.do_POST()
    assert sent[-1][0] == 403

    # M10: non-iterable indic_languages -> 400 (not 500); non-dict LLM cases -> ModelOutputError
    non_iter = json.dumps({"indic_languages": 123}).encode("utf-8")
    handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(non_iter))}
    handler.rfile = io.BytesIO(non_iter)
    handler._handle_prompt()
    assert sent[-1][0] == 400

    import pytest
    with pytest.raises(ModelOutputError):
        _parse_generated_cases('{"cases": ["not-a-dict"]}', row_count=5)

    # L7: integer 0 phone preserved as "0" (ERR_INVALID_PHONE, not ERR_MISSING_PHONE)
    parsed_zero = _parse_generated_cases(
        json.dumps({"cases": [{"case_id": "z1", "name": "Ramesh Patil", "phone": 0, "expected_error": ERR_INVALID_PHONE}]}),
        row_count=5,
    )
    assert parsed_zero[0].phone == "0"
    assert parsed_zero[0].expected_error == ERR_INVALID_PHONE

    # M9 & L8: IPv6 URL formatting & malformed bracketed URL in enquiry_cli exits 2
    assert _format_bind_url("::1", 8000) == "http://[::1]:8000/"
    assert _format_bind_url("127.0.0.1", 8010) == "http://127.0.0.1:8010/"
    assert enquiry_cli.main(["run", "--dataset", "x.csv", "--base-url", "http://[::1", "--allow-live-readonly"]) == 2
