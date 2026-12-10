from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler

from agentic_qa.benchmark.mutations import (
    BENCHMARK_SCENARIOS,
    prepare_mutated_site,
)
from agentic_qa.graph import build_phase2a_graph
from agentic_qa.llm import ROTATION_MODELS
from agentic_qa.model_rotation import is_failover_error
from agentic_qa.nodes.a11y import run_axe_scan
from agentic_qa.nodes.executor import _run_pytest_subprocess, build_sandboxed_env
from agentic_qa.nodes.healer import heal_test_file
from agentic_qa.observability import langfuse_configured, langfuse_trace_scope, summarize_usage
from agentic_qa.server import serve_fixtures
from agentic_qa.utils import atomic_write_text, collect_agentic_failures, parse_junit_xml_records


def _resolve_repo_root() -> Path:
    """Resolve repository root containing `tests/` regardless of current working directory."""
    pkg_repo = Path(__file__).resolve().parents[3]
    if (pkg_repo / "tests").is_dir():
        return pkg_repo
    return Path.cwd()


@dataclass
class ScenarioResult:
    scenario_id: str
    category: str
    description: str
    latency_seconds: float
    phase1_total: int
    phase1_passed: int
    phase1_failed: int
    phase1_detected: bool
    a11y_violations: list[str]
    new_a11y_violations: list[str]
    a11y_detected: bool
    phase1_failures: list[dict[str, str]] = field(default_factory=list)
    agentic_failures: list[dict[str, Any]] = field(default_factory=list)
    agentic_ran: bool = False
    agentic_status: str | None = None
    agentic_should_open_issue: bool = False
    agentic_passed: int = 0
    agentic_total: int = 0
    agentic_detected: bool = False
    combined_detected: bool = False
    heal_attempted: bool = False
    heal_healed: bool = False
    heal_verified_passing: bool = False
    heal_old_selector: str | None = None
    heal_new_selector: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_paid_equivalent_usd: float = 0.0
    tokens_by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _run_phase1_suite(
    base_url: str, junit_path: Path, pw_out: Path, timeout: int = 180
) -> tuple[int, int, int, list[dict[str, str]]]:
    junit_path.unlink(missing_ok=True)
    repo_root = _resolve_repo_root()
    tests_dir = repo_root / "tests"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(tests_dir) if tests_dir.is_dir() else "tests",
        "-q",
        "--base-url",
        base_url,
        "--junitxml",
        str(junit_path),
        "--output",
        str(pw_out),
        "--tracing",
        "off",
        "--screenshot",
        "off",
    ]
    env = build_sandboxed_env()
    env.setdefault("QA_FAST_TIMEOUT_MS", "3000")
    try:
        returncode, raw_stdout, raw_stderr = _run_pytest_subprocess(
            cmd,
            env=env,
            cwd=repo_root if tests_dir.is_dir() else None,
            stream_output=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return (
            0,
            0,
            1,
            [
                {
                    "test_name": "phase1_timeout",
                    "message": f"Phase 1 pytest suite timed out after {timeout}s.",
                }
            ],
        )
    total, passed, failed, errors, _skipped, failure_dicts = parse_junit_xml_records(junit_path)
    if returncode != 0 and total == 0 and failed == 0 and errors == 0:
        detail = (raw_stderr or raw_stdout or f"Phase 1 pytest exited with code {returncode}.").strip()
        return (
            0,
            0,
            1,
            [{"test_name": "phase1_crash", "message": detail[-2000:]}],
        )
    return total, passed, failed + errors, failure_dicts


def _compute_summary(results: list[ScenarioResult], total_latency: float, lf_enabled: bool) -> dict[str, Any]:
    bugs = [r for r in results if r.category == "bug"]
    baselines = [r for r in results if r.category == "baseline"]
    agentic_baselines = [r for r in baselines if r.agentic_ran]
    drifts = [r for r in results if r.category == "selector_drift"]
    evaluated_drifts = [r for r in drifts if r.agentic_ran or r.heal_attempted]

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)
    total_tok = sum(r.total_tokens for r in results)
    total_est_usd = round(sum(r.estimated_paid_equivalent_usd for r in results), 6)

    return {
        "scenarios_total": len(results),
        "bugs_total": len(bugs),
        "drifts_total": len(drifts),
        "detection_rate_combined": _rate(sum(1 for r in bugs if r.combined_detected), len(bugs)),
        "detection_rate_phase1": _rate(sum(1 for r in bugs if r.phase1_detected), len(bugs)),
        "detection_rate_agentic_and_a11y": _rate(
            sum(1 for r in bugs if r.a11y_detected or r.agentic_detected), len(bugs)
        ),
        "false_positive_rate_phase1": _rate(
            sum(1 for r in baselines if r.phase1_detected), len(baselines)
        ),
        "false_positive_rate_agentic": _rate(
            sum(1 for r in agentic_baselines if r.agentic_detected), len(agentic_baselines)
        ),
        "healing_accuracy": _rate(
            sum(1 for r in evaluated_drifts if r.heal_healed and r.heal_verified_passing),
            len(evaluated_drifts),
        ),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_tok,
        "actual_free_tier_usd": 0.0,
        "estimated_paid_equivalent_usd": total_est_usd,
        "total_latency_seconds": round(total_latency, 2),
        "langfuse_enabled": lf_enabled,
    }


def _render_benchmark_markdown(summary: dict[str, Any], results: list[ScenarioResult]) -> str:
    def _pct(val: float | None) -> str:
        return "n/a" if val is None else f"{val * 100:.1f}%"

    lines = [
        "# Phase 3 Evaluation Benchmark Report",
        "",
        "## Aggregate Metrics",
        f"- **Combined Bug Detection Rate (Phase 1 + a11y + Phase 2A):** {_pct(summary['detection_rate_combined'])}",
        f"- **Phase 1 Deterministic Detection Rate:** {_pct(summary['detection_rate_phase1'])}",
        f"- **Agentic + a11y Detection Rate:** {_pct(summary['detection_rate_agentic_and_a11y'])}",
        f"- **Phase 1 False-Positive Rate (Baseline):** {_pct(summary['false_positive_rate_phase1'])}",
        f"- **Agentic False-Positive Rate (Baseline):** {_pct(summary['false_positive_rate_agentic'])}",
        f"- **Selector-Drift Healing Accuracy:** {_pct(summary['healing_accuracy'])}",
        f"- **Total Tokens:** {summary['total_tokens']} (in={summary['input_tokens']}, out={summary['output_tokens']})",
        f"- **Actual Spend (Free Tier):** ${summary['actual_free_tier_usd']:.2f} "
        f"(estimated paid-tier equivalent: ${summary['estimated_paid_equivalent_usd']:.6f})",
        f"- **Total Latency:** {summary['total_latency_seconds']}s",
        f"- **Langfuse Tracing Enabled:** `{summary['langfuse_enabled']}`",
        "",
        "## Per-Scenario Results",
        "",
        "| Scenario | Category | Phase 1 | New a11y | Agentic | Combined | Healer | Tokens | Latency |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        p1 = f"{r.phase1_passed}/{r.phase1_total}"
        a11y_col = ",".join(r.new_a11y_violations) if r.new_a11y_violations else "none"
        ag_col = (
            f"{r.agentic_status} ({r.agentic_passed}/{r.agentic_total})"
            if r.agentic_ran
            else "skipped"
        )
        heal_col = (
            f"verified={r.heal_verified_passing} (`{r.heal_old_selector}` -> `{r.heal_new_selector}`)"
            if r.heal_attempted
            else "-"
        )
        lines.append(
            f"| `{r.scenario_id}` | `{r.category}` | {p1} | `{a11y_col}` | {ag_col} | "
            f"`{r.combined_detected}` | {heal_col} | {r.total_tokens} | {r.latency_seconds}s |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    fixtures_dir: Path,
    output_dir: Path,
    model_name: str | None = None,
    run_agentic: bool = True,
    scenario_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Execute the Phase 3 bug-injection benchmark and emit JSON + Markdown reports."""
    if not fixtures_dir.is_dir():
        repo_fixtures = _resolve_repo_root() / fixtures_dir
        if repo_fixtures.is_dir():
            fixtures_dir = repo_fixtures

    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        s for s in BENCHMARK_SCENARIOS if not scenario_filter or s.id in scenario_filter
    ]
    if not scenarios:
        raise ValueError(f"No benchmark scenarios matched filter: {scenario_filter}")

    # Ensure baseline always runs first if present; otherwise measure clean fixtures once for a11y diffing.
    scenarios.sort(key=lambda s: 0 if s.category == "baseline" else 1)
    baseline_a11y_ids: set[str] | None = None
    if not any(s.category == "baseline" for s in scenarios):
        with serve_fixtures(fixtures_dir) as clean_url:
            baseline_a11y = run_axe_scan(clean_url)
            baseline_a11y_ids = {v.id for v in baseline_a11y.violations}
    results: list[ScenarioResult] = []

    compiled_graph = build_phase2a_graph() if run_agentic else None
    lf_enabled = langfuse_configured()
    bench_t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="sharda_bench_") as tmp_root:
        tmp_root_path = Path(tmp_root)

        for idx, scenario in enumerate(scenarios, start=1):
            print(f"[{idx}/{len(scenarios)}] Running scenario `{scenario.id}` ({scenario.category})...", flush=True)
            scen_t0 = time.monotonic()
            scen_out = output_dir / scenario.id
            scen_out.mkdir(parents=True, exist_ok=True)

            site_dir = prepare_mutated_site(
                fixtures_dir, tmp_root_path / scenario.id / "site", scenario
            )
            usage_cb = UsageMetadataCallbackHandler()

            with serve_fixtures(site_dir) as base_url:
                with langfuse_trace_scope(
                    f"phase3-{scenario.id}",
                    metadata={"category": scenario.category, "model": model_name or ",".join(ROTATION_MODELS)},
                ) as (lf_client, lf_cb):
                    callbacks: list[Any] = [usage_cb]
                    if lf_cb is not None:
                        callbacks.append(lf_cb)

                    # 1. Phase 1 deterministic suite
                    p1_total, p1_passed, p1_failed, p1_failures = _run_phase1_suite(
                        base_url,
                        scen_out / "phase1_junit.xml",
                        scen_out / "phase1_pw",
                    )
                    p1_detected = p1_failed > 0

                    # 2. axe-core a11y scan
                    a11y = run_axe_scan(base_url)
                    a11y_ids = sorted({v.id for v in a11y.violations})
                    if scenario.category == "baseline" or baseline_a11y_ids is None:
                        if scenario.category == "baseline":
                            baseline_a11y_ids = set(a11y_ids)
                        new_a11y: list[str] = []
                    else:
                        new_a11y = sorted(set(a11y_ids) - baseline_a11y_ids)
                    a11y_detected = len(new_a11y) > 0

                    # 3. Optional Phase 2A LangGraph loop
                    agentic_ran = False
                    agentic_status: str | None = None
                    agentic_should_open_issue = False
                    agentic_passed = 0
                    agentic_total = 0
                    agentic_detected = False
                    agentic_failures: list[dict[str, Any]] = []
                    notes: list[str] = []

                    if compiled_graph is not None:
                        agentic_ran = True
                        state = None
                        for attempt in range(2):
                            try:
                                state = compiled_graph.invoke(
                                    {
                                        "base_url": base_url,
                                        "fixtures_dir": str(site_dir),
                                        "output_dir": str(scen_out / "phase2a"),
                                        "model_name": model_name,
                                        "publish_issue": False,
                                    },
                                    config={"callbacks": callbacks},
                                )
                                break
                            except Exception as exc:
                                if attempt == 0 and is_failover_error(exc):
                                    time.sleep(5)
                                    continue
                                agentic_status = "error"
                                notes.append(f"Phase 2A error: {type(exc).__name__}: {exc}")
                                agentic_failures = [
                                    {
                                        "test_name": "phase2a_error",
                                        "message": f"{type(exc).__name__}: {exc}"[:2000],
                                    }
                                ]
                                state = None
                                break
                        if isinstance(state, dict):
                            triage = state.get("triage") or {}
                            execution = state.get("execution") or {}
                            agentic_status = triage.get("overall_status")
                            agentic_should_open_issue = bool(triage.get("should_open_issue"))
                            agentic_passed = int(execution.get("passed", 0))
                            agentic_total = int(execution.get("total", 0))
                            agentic_detected = agentic_should_open_issue or any(
                                f.get("classification") == "real_bug"
                                for f in triage.get("findings", [])
                            )
                            agentic_failures = collect_agentic_failures(execution, triage)

                    # 4. Selector-drift Healer evaluation
                    heal_attempted = heal_healed = heal_verified = False
                    heal_old = heal_new = None
                    if scenario.category == "selector_drift" and scenario.heal_source_test and run_agentic:
                        repo_root = _resolve_repo_root()
                        drift_dir = tmp_root_path / scenario.id
                        src_test = Path(scenario.heal_source_test)
                        if not src_test.is_file():
                            src_test = repo_root / scenario.heal_source_test
                        drift_test_copy = drift_dir / src_test.name
                        shutil.copy2(src_test, drift_test_copy)
                        src_conftest = src_test.parent / "conftest.py"
                        if src_conftest.is_file():
                            shutil.copy2(src_conftest, drift_dir / "conftest.py")
                        raw_fast = os.environ.get("QA_FAST_TIMEOUT_MS", "3000")
                        try:
                            heal_timeout_ms = max(500, int(raw_fast))
                        except ValueError:
                            heal_timeout_ms = 3000
                        for attempt in range(2):
                            try:
                                heal_res = heal_test_file(
                                    target_file=drift_test_copy,
                                    base_url=base_url,
                                    output_dir=scen_out,
                                    model_name=model_name,
                                    create_draft_pr=False,
                                    callbacks=callbacks,
                                    pytest_cwd=repo_root,
                                    fast_timeout_ms=heal_timeout_ms,
                                )
                                heal_attempted = heal_res.attempted
                                heal_healed = heal_res.healed
                                heal_verified = heal_res.verified_passing
                                heal_old = heal_res.old_selector
                                heal_new = heal_res.new_selector
                                break
                            except Exception as exc:
                                if attempt == 0 and is_failover_error(exc):
                                    time.sleep(5)
                                    continue
                                heal_attempted = True
                                notes.append(f"Healer error: {type(exc).__name__}: {exc}")
                                break

                    tok = summarize_usage(usage_cb)
                    combined_detected = p1_detected or a11y_detected or agentic_detected
                    latency = round(time.monotonic() - scen_t0, 2)

                    if lf_client is not None:
                        lf_client.score_current_trace(name="combined_detected", value=float(combined_detected))
                        lf_client.score_current_trace(name="latency_seconds", value=latency)
                        if heal_attempted:
                            lf_client.score_current_trace(
                                name="heal_verified_passing",
                                value=float(heal_verified),
                            )

                    results.append(
                        ScenarioResult(
                            scenario_id=scenario.id,
                            category=scenario.category,
                            description=scenario.description,
                            latency_seconds=latency,
                            phase1_total=p1_total,
                            phase1_passed=p1_passed,
                            phase1_failed=p1_failed,
                            phase1_detected=p1_detected,
                            phase1_failures=p1_failures,
                            a11y_violations=a11y_ids,
                            new_a11y_violations=new_a11y,
                            a11y_detected=a11y_detected,
                            agentic_ran=agentic_ran,
                            agentic_status=agentic_status,
                            agentic_should_open_issue=agentic_should_open_issue,
                            agentic_passed=agentic_passed,
                            agentic_total=agentic_total,
                            agentic_detected=agentic_detected,
                            agentic_failures=agentic_failures,
                            combined_detected=combined_detected,
                            heal_attempted=heal_attempted,
                            heal_healed=heal_healed,
                            heal_verified_passing=heal_verified,
                            heal_old_selector=heal_old,
                            heal_new_selector=heal_new,
                            input_tokens=tok.input_tokens,
                            output_tokens=tok.output_tokens,
                            total_tokens=tok.total_tokens,
                            estimated_paid_equivalent_usd=tok.estimated_paid_equivalent_usd,
                            tokens_by_model=tok.by_model,
                            notes=notes,
                        )
                    )

    total_latency = time.monotonic() - bench_t0
    summary = _compute_summary(results, total_latency, lf_enabled)
    payload = {
        "summary": summary,
        "scenarios": [asdict(r) for r in results],
    }
    atomic_write_text(output_dir / "benchmark_results.json", json.dumps(payload, indent=2))
    atomic_write_text(output_dir / "benchmark_report.md", _render_benchmark_markdown(summary, results))
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-benchmark",
        description="Phase 3 Bug-Injection Evaluation Benchmark against local fixtures/.",
    )
    parser.add_argument("--fixtures", default="fixtures", help="Local static snapshot directory.")
    parser.add_argument("--output-dir", default="artifacts/phase3", help="Benchmark artifact output dir.")
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Optional Gemini model name, comma-separated rotation list, or 'rotate' "
            f"(defaults to GEMINI_MODEL or rotating {', '.join(ROTATION_MODELS)})."
        ),
    )
    parser.add_argument(
        "--skip-agentic",
        action="store_true",
        help="Run only deterministic Phase 1 + axe-core checks (no Gemini API calls).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario IDs to run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_benchmark(
        fixtures_dir=Path(args.fixtures),
        output_dir=Path(args.output_dir),
        model_name=args.model,
        run_agentic=not args.skip_agentic,
        scenario_filter=args.scenarios,
    )
    s = payload["summary"]
    print(
        f"Benchmark complete | detection={s['detection_rate_combined']} | "
        f"fp_phase1={s['false_positive_rate_phase1']} | "
        f"fp_agentic={s['false_positive_rate_agentic']} | "
        f"heal_acc={s['healing_accuracy']} | "
        f"tokens={s['total_tokens']} | latency={s['total_latency_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
