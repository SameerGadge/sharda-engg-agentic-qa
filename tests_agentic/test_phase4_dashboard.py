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

    out_dir = tmp_path / "dashboard"
    html_path = dashboard.generate_dashboard(artifacts_root, out_dir, phase1_junit=junit_path)
    html_text = html_path.read_text(encoding="utf-8")
    data = json.loads((out_dir / "dashboard_data.json").read_text(encoding="utf-8"))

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
                        "agentic_failures": [],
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
    assert "1 script error ▾" in html_text
    assert "Phase 1 Unexpected Failures (False Positive)" in html_text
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
