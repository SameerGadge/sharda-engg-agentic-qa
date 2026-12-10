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


def test_observability_usage_and_langfuse_noop(monkeypatch) -> None:
    from unittest.mock import patch
    from agentic_qa import observability

    handler = UsageMetadataCallbackHandler()
    handler.usage_metadata = {
        "gemini-3.5-flash-lite": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
        "models/gemini-3.5-flash": {"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
    }
    summary = summarize_usage(handler)
    assert summary.total_tokens == 3500
    assert summary.actual_free_tier_usd == 0.0
    # 1k*0.10 + 0.5k*0.40 = 0.0003; 1k*0.30 + 1k*2.50 = 0.0028 -> total 0.0031
    assert summary.estimated_paid_equivalent_usd == 0.0031

    # Unconfigured Langfuse path must never hit Langfuse Cloud even if .env has keys
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with patch.object(observability, "load_dotenv", return_value=False):
        with langfuse_trace_scope("unit-noop") as (client, cb):
            assert client is None
            assert cb is None

    # Configured Langfuse path flushes strictly AFTER observation __exit__
    events: list[str] = []

    class _FakeSpan:
        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *args):
            events.append("exit")

    class _FakeLangfuse:
        def start_as_current_observation(self, **_kw):
            return _FakeSpan()

        def flush(self):
            events.append("flush")

    class _FakeCallbackHandler:
        pass

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    with (
        patch.object(observability, "load_dotenv", return_value=False),
        patch.dict(
            "sys.modules",
            {
                "langfuse": type("M", (), {"Langfuse": _FakeLangfuse})(),
                "langfuse.langchain": type("M", (), {"CallbackHandler": _FakeCallbackHandler})(),
            },
        ),
    ):
        with langfuse_trace_scope("unit-configured") as (client, cb):
            events.append("body")
            assert isinstance(client, _FakeLangfuse)
            assert isinstance(cb, _FakeCallbackHandler)
    assert events == ["enter", "body", "exit", "flush"]


def test_deterministic_and_a11y_benchmark_against_fixtures(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QA_FAST_TIMEOUT_MS", "2000")
    fixtures_snapshot = (Path("fixtures/index.html").read_text(encoding="utf-8"))
    payload = run_benchmark(
        fixtures_dir=Path("fixtures"),
        output_dir=tmp_path / "bench",
        run_agentic=False,
    )
    summary = payload["summary"]
    by_id = {s["scenario_id"]: s for s in payload["scenarios"]}

    # Baseline must have zero false positives; skipped agentic metrics report None (n/a), not 0.0%
    assert summary["false_positive_rate_phase1"] == 0.0
    assert summary["false_positive_rate_agentic"] is None
    assert summary["healing_accuracy"] is None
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
        return 0, "", ""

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
        patch("agentic_qa.benchmark.runner._run_pytest_subprocess", side_effect=fake_subproc),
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
    t_idx = seen_cmds[0].index("--tracing")
    s_idx = seen_cmds[0].index("--screenshot")
    assert seen_cmds[0][t_idx + 1] == "off"
    assert seen_cmds[0][s_idx + 1] == "off"


def test_benchmark_phase1_clears_stale_junit_handles_timeout_crash_and_scenario_isolation(
    tmp_path: Path,
) -> None:
    from contextlib import nullcontext
    import subprocess
    from types import SimpleNamespace
    from unittest.mock import patch
    from agentic_qa.benchmark.runner import _run_phase1_suite

    stale_junit = tmp_path / "phase1_junit.xml"
    stale_junit.write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0"></testsuite>',
        encoding="utf-8",
    )
    with patch(
        "agentic_qa.benchmark.runner._run_pytest_subprocess",
        side_effect=subprocess.TimeoutExpired(cmd=["pytest"], timeout=1),
    ):
        total, passed, failed, failures = _run_phase1_suite(
            "http://127.0.0.1:8000", stale_junit, tmp_path / "pw", timeout=1
        )
    assert not stale_junit.exists()
    assert (total, passed, failed) == (0, 0, 1)
    assert failures[0]["test_name"] == "phase1_timeout"

    # H10: non-zero pytest crash without JUnit XML surfaces as phase1_crash instead of failed=0
    with patch(
        "agentic_qa.benchmark.runner._run_pytest_subprocess",
        return_value=(2, "", "ModuleNotFoundError: boom"),
    ):
        c_total, c_passed, c_failed, c_failures = _run_phase1_suite(
            "http://127.0.0.1:8000", tmp_path / "missing.xml", tmp_path / "pw", timeout=1
        )
    assert (c_total, c_passed, c_failed) == (0, 0, 1)
    assert c_failures[0]["test_name"] == "phase1_crash"
    assert "ModuleNotFoundError" in c_failures[0]["message"]

    # H11: per-scenario exception isolation writes benchmark_results.json even if one scenario errors
    call_count = 0

    class _FlakyGraph:
        def invoke(self, _state, **_kw):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("Fatal parse failure")
            return {
                "triage": {"overall_status": "healthy", "should_open_issue": False, "findings": []},
                "execution": {"passed": 2, "total": 2, "failures": []},
            }

    with (
        patch("agentic_qa.benchmark.runner.serve_fixtures", side_effect=lambda _d: nullcontext("http://127.0.0.1:9111")),
        patch("agentic_qa.benchmark.runner.run_axe_scan", return_value=SimpleNamespace(violations=[])),
        patch("agentic_qa.benchmark.runner._run_phase1_suite", return_value=(16, 16, 0, [])),
        patch("agentic_qa.benchmark.runner.build_phase2a_graph", return_value=_FlakyGraph()),
        patch("agentic_qa.benchmark.runner.langfuse_configured", return_value=False),
    ):
        payload = run_benchmark(
            fixtures_dir=Path("fixtures"),
            output_dir=tmp_path / "iso_bench",
            run_agentic=True,
            scenario_filter=["baseline", "broken_anchor"],
        )
    assert len(payload["scenarios"]) == 2
    by_id = {s["scenario_id"]: s for s in payload["scenarios"]}
    assert by_id["baseline"]["agentic_status"] == "error"
    assert any("Fatal parse failure" in n for n in by_id["baseline"]["notes"])
    assert by_id["broken_anchor"]["agentic_status"] == "healthy"
    assert payload["summary"]["false_positive_rate_agentic"] is None
    assert payload["summary"]["agentic_errors"] == 1
    assert (tmp_path / "iso_bench" / "benchmark_results.json").is_file()


def test_wave_a_benchmark_phase1_infra_errors_not_credited_as_detections(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import patch
    from agentic_qa.benchmark.runner import _sanitize_fast_timeout_ms

    # H5: invalid host QA_FAST_TIMEOUT_MS falls back cleanly to 3000ms
    monkeypatch.setenv("QA_FAST_TIMEOUT_MS", "not-an-int")
    assert _sanitize_fast_timeout_ms(3000) == 3000
    monkeypatch.setenv("QA_FAST_TIMEOUT_MS", "0")
    assert _sanitize_fast_timeout_ms(3000) == 500

    # H5: Phase 1 timeout/crash (total==0) must NOT count as phase1_detected or combined_detected
    with (
        patch("agentic_qa.benchmark.runner.serve_fixtures", side_effect=lambda _d: nullcontext("http://127.0.0.1:9112")),
        patch("agentic_qa.benchmark.runner.run_axe_scan", return_value=SimpleNamespace(violations=[])),
        patch(
            "agentic_qa.benchmark.runner._run_phase1_suite",
            return_value=(0, 0, 1, [{"test_name": "phase1_crash", "message": "boom"}]),
        ),
        patch("agentic_qa.benchmark.runner.langfuse_configured", return_value=False),
    ):
        payload = run_benchmark(
            fixtures_dir=Path("fixtures"),
            output_dir=tmp_path / "crash_bench",
            run_agentic=False,
            scenario_filter=["baseline", "broken_anchor"],
        )

    by_id = {s["scenario_id"]: s for s in payload["scenarios"]}
    assert by_id["broken_anchor"]["phase1_error"] is True
    assert by_id["broken_anchor"]["phase1_detected"] is False
    assert by_id["broken_anchor"]["combined_detected"] is False
    assert payload["summary"]["phase1_errors"] == 2
    assert payload["summary"]["detection_rate_phase1"] is None
    assert payload["summary"]["false_positive_rate_phase1"] is None


def test_wave_b_benchmark_healer_repo_path_axe_isolation_unknown_scenarios_and_cli(
    tmp_path: Path,
) -> None:
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace
    from unittest.mock import patch
    import pytest
    from agentic_qa.benchmark.runner import main as bench_main

    # M12: unknown scenario IDs rejected by run_benchmark and exit 2 in CLI main()
    with pytest.raises(ValueError, match="Unknown benchmark scenario"):
        run_benchmark(
            fixtures_dir=Path("fixtures"),
            output_dir=tmp_path / "bad_filter",
            run_agentic=False,
            scenario_filter=["broken_anchor", "typo_id"],
        )
    assert bench_main(["--skip-agentic", "--scenarios", "broken_anchor", "typo_id"]) == 2

    # M11 & M12: selector_drift passes repo src_test directly to heal_test_file, cleans stale subdirs,
    # and isolates axe-core and Langfuse scoring errors per scenario
    out_dir = tmp_path / "drift_bench"
    stale_healer = out_dir / "selector_drift_form_id" / "healer" / "stale.txt"
    stale_healer.parent.mkdir(parents=True, exist_ok=True)
    stale_healer.write_text("old", encoding="utf-8")

    seen_heal_targets: list[Path] = []

    def fake_heal(**kw):
        seen_heal_targets.append(Path(kw["target_file"]))
        return SimpleNamespace(
            attempted=True,
            healed=True,
            verified_passing=True,
            old_selector="#enquiry-form",
            new_selector="#quote-enquiry-form",
        )

    class _FakeGraph:
        def invoke(self, _state, **_kw):
            return {
                "triage": {"overall_status": "healthy", "should_open_issue": False, "findings": []},
                "execution": {"passed": 2, "total": 2, "failures": []},
            }

    class _BadScorer:
        def score_current_trace(self, **_kw):
            raise RuntimeError("langfuse down")

    @contextmanager
    def _fake_lf_scope(_name, **_kw):
        yield _BadScorer(), None

    axe_calls = 0

    def _flaky_axe(_url: str):
        nonlocal axe_calls
        axe_calls += 1
        if axe_calls == 1:
            return SimpleNamespace(violations=[])
        raise RuntimeError("axe boom")

    with (
        patch("agentic_qa.benchmark.runner.serve_fixtures", side_effect=lambda _d: nullcontext("http://127.0.0.1:9113")),
        patch("agentic_qa.benchmark.runner.run_axe_scan", side_effect=_flaky_axe),
        patch("agentic_qa.benchmark.runner._run_phase1_suite", return_value=(16, 5, 11, [{"test_name": "t1", "message": "x"}])),
        patch("agentic_qa.benchmark.runner.build_phase2a_graph", return_value=_FakeGraph()),
        patch("agentic_qa.benchmark.runner.heal_test_file", side_effect=fake_heal),
        patch("agentic_qa.benchmark.runner.langfuse_configured", return_value=True),
        patch("agentic_qa.benchmark.runner.langfuse_trace_scope", side_effect=_fake_lf_scope),
    ):
        payload = run_benchmark(
            fixtures_dir=Path("fixtures"),
            output_dir=out_dir,
            run_agentic=True,
            scenario_filter=["selector_drift_form_id"],
        )

    assert not stale_healer.exists()
    assert seen_heal_targets and seen_heal_targets[0].resolve() == Path("tests/test_enquiry_form.py").resolve()
    scen = payload["scenarios"][0]
    assert scen["heal_verified_passing"] is True
    assert any("axe-core error" in n for n in scen["notes"])
    assert any("Langfuse score error" in n for n in scen["notes"])
    assert payload["summary"]["healing_accuracy"] == 1.0
