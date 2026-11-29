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
