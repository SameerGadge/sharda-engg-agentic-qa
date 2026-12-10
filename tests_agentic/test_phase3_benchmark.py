from __future__ import annotations

import json
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

from agentic_qa.benchmark.mutations import BENCHMARK_SCENARIOS
from agentic_qa.benchmark.runner import run_benchmark
from agentic_qa.observability import langfuse_trace_scope, summarize_usage


def test_benchmark_scenario_catalog_matches_phase3_spec() -> None:
    ids = {s.id for s in BENCHMARK_SCENARIOS}
    assert {
        "baseline",
        "broken_anchor",
        "wrong_whatsapp_number",
        "removed_required_check",
        "missing_alt_text",
        "broken_image_path",
        "selector_drift_form_id",
        "selector_drift_nav_toggle",
    }.issubset(ids)


def test_observability_usage_and_langfuse_noop() -> None:
    handler = UsageMetadataCallbackHandler()
    handler.usage_metadata = {
        "gemini-3.5-flash-lite": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    }
    summary = summarize_usage(handler)
    assert summary.total_tokens == 1500
    assert summary.actual_free_tier_usd == 0.0
    assert summary.estimated_paid_equivalent_usd > 0.0

    with langfuse_trace_scope("unit-noop") as (client, cb):
        if client is None:
            assert cb is None


def test_deterministic_and_a11y_benchmark_against_fixtures(tmp_path: Path) -> None:
    fixtures_snapshot = (Path("fixtures/index.html").read_text(encoding="utf-8"))
    payload = run_benchmark(
        fixtures_dir=Path("fixtures"),
        output_dir=tmp_path / "bench",
        run_agentic=False,
    )
    summary = payload["summary"]
    by_id = {s["scenario_id"]: s for s in payload["scenarios"]}

    # Baseline must have zero false positives
    assert summary["false_positive_rate_phase1"] == 0.0
    assert by_id["baseline"]["combined_detected"] is False

    # All 5 injected bugs must be detected by Phase 1 + axe-core without mutating fixtures/
    assert by_id["broken_anchor"]["phase1_detected"] is True
    assert by_id["wrong_whatsapp_number"]["phase1_detected"] is True
    assert by_id["removed_required_check"]["phase1_detected"] is True
    assert by_id["broken_image_path"]["phase1_detected"] is True
    assert by_id["missing_alt_text"]["a11y_detected"] is True
    assert summary["detection_rate_combined"] == 1.0

    # Selector-drift mutations break existing selectors cleanly
    assert by_id["selector_drift_form_id"]["phase1_detected"] is True
    assert by_id["selector_drift_nav_toggle"]["phase1_detected"] is True

    # Original fixtures/index.html remains untouched
    assert Path("fixtures/index.html").read_text(encoding="utf-8") == fixtures_snapshot
    assert (tmp_path / "bench" / "benchmark_results.json").is_file()
    assert (tmp_path / "bench" / "benchmark_report.md").is_file()
    saved = json.loads((tmp_path / "bench" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert saved["summary"]["detection_rate_combined"] == 1.0


def test_benchmark_filtered_scenario_computes_clean_baseline_a11y_and_disables_traces(
    tmp_path: Path,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import patch

    seen_cmds: list[list[str]] = []

    def fake_subproc(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0)

    def fake_axe(url: str):
        if "clean" in url:
            return SimpleNamespace(violations=[SimpleNamespace(id="color-contrast")])
        return SimpleNamespace(
            violations=[SimpleNamespace(id="color-contrast"), SimpleNamespace(id="image-alt")]
        )

    urls = iter(["http://127.0.0.1:9001/clean", "http://127.0.0.1:9002/mutated"])
    with (
        patch("agentic_qa.benchmark.runner.serve_fixtures", side_effect=lambda _d: nullcontext(next(urls))),
        patch("agentic_qa.benchmark.runner.run_axe_scan", side_effect=fake_axe),
        patch("agentic_qa.benchmark.runner.subprocess.run", side_effect=fake_subproc),
        patch("agentic_qa.benchmark.runner.parse_junit_xml_records", return_value=(16, 16, 0, 0, 0, [])),
    ):
        payload = run_benchmark(
            fixtures_dir=Path("fixtures"),
            output_dir=tmp_path / "filtered_bench",
            run_agentic=False,
            scenario_filter=["missing_alt_text"],
        )

    scen = payload["scenarios"][0]
    assert scen["new_a11y_violations"] == ["image-alt"]
    assert scen["a11y_detected"] is True
    assert "--tracing" in seen_cmds[0] and "off" in seen_cmds[0]
    assert "--screenshot" in seen_cmds[0] and "off" in seen_cmds[0]


def test_benchmark_phase1_clears_stale_junit_and_handles_timeout(tmp_path: Path) -> None:
    import subprocess
    from unittest.mock import patch
    from agentic_qa.benchmark.runner import _run_phase1_suite

    stale_junit = tmp_path / "phase1_junit.xml"
    stale_junit.write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0"></testsuite>',
        encoding="utf-8",
    )
    with patch(
        "agentic_qa.benchmark.runner.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["pytest"], timeout=1),
    ):
        total, passed, failed, failures = _run_phase1_suite(
            "http://127.0.0.1:8000", stale_junit, tmp_path / "pw", timeout=1
        )
    assert not stale_junit.exists()
    assert (total, passed, failed) == (0, 0, 1)
    assert failures[0]["test_name"] == "phase1_timeout"
