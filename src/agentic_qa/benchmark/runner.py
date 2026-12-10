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

from agentic_qa.benchmark.mutations import (
    BENCHMARK_SCENARIOS,
    prepare_mutated_site,
)
from agentic_qa.model_rotation import ROTATION_MODELS, is_failover_error, resolve_model_pool
from agentic_qa.server import serve_fixtures
from agentic_qa.utils import atomic_write_text, collect_agentic_failures, parse_junit_xml_records


def _run_pytest_subprocess(*args: Any, **kwargs: Any):
    from agentic_qa.nodes.executor import _run_pytest_subprocess as _fn

    return _fn(*args, **kwargs)


def build_sandboxed_env(*args: Any, **kwargs: Any) -> dict[str, str]:
    from agentic_qa.nodes.executor import build_sandboxed_env as _fn

    return _fn(*args, **kwargs)


def build_phase2a_graph():
    from agentic_qa.graph import build_phase2a_graph as _fn

    return _fn()


def run_axe_scan(*args: Any, **kwargs: Any):
    from agentic_qa.nodes.a11y import run_axe_scan as _fn

    return _fn(*args, **kwargs)


def heal_test_file(*args: Any, **kwargs: Any):
    from agentic_qa.nodes.healer import heal_test_file as _fn

    return _fn(*args, **kwargs)


def langfuse_configured() -> bool:
    from agentic_qa.observability import langfuse_configured as _fn

    return _fn()


def langfuse_trace_scope(*args: Any, **kwargs: Any):
    from agentic_qa.observability import langfuse_trace_scope as _fn

    return _fn(*args, **kwargs)


def summarize_usage(*args: Any, **kwargs: Any):
    from agentic_qa.observability import summarize_usage as _fn

    return _fn(*args, **kwargs)


def _create_usage_callback() -> Any:
    try:
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        return UsageMetadataCallbackHandler()
    except ImportError:
        return None


def _resolve_repo_root() -> Path:
    """Resolve repository root containing `tests/` regardless of current working directory."""
    pkg_repo = Path(__file__).resolve().parents[3]
    if (pkg_repo / "tests").is_dir():
        return pkg_repo
    return Path.cwd()


_PHASE1_INFRA_ERRORS = frozenset({"phase1_timeout", "phase1_crash", "junit_parse_error"})


def _sanitize_fast_timeout_ms(default: int = 3000) -> int:
    raw = os.environ.get("QA_FAST_TIMEOUT_MS", str(default))
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return default
    return max(500, parsed)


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
    phase1_error: bool = False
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
    env["QA_FAST_TIMEOUT_MS"] = str(_sanitize_fast_timeout_ms(3000))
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
    valid_p1_bugs = [r for r in bugs if not r.phase1_error]
    baselines = [r for r in results if r.category == "baseline"]
    valid_p1_baselines = [r for r in baselines if not r.phase1_error]
    agentic_baselines = [r for r in baselines if r.agentic_ran and r.agentic_status != "error"]
    agentic_bugs = [r for r in bugs if r.agentic_ran and r.agentic_status != "error"]
    drifts = [r for r in results if r.category == "selector_drift"]
    evaluated_drifts = [r for r in drifts if r.agentic_ran or r.heal_attempted]
    phase1_errors = sum(1 for r in results if r.phase1_error)
    agentic_errors = sum(1 for r in results if r.agentic_ran and r.agentic_status == "error")

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)
    total_tok = sum(r.total_tokens for r in results)
    total_est_usd = round(sum(r.estimated_paid_equivalent_usd for r in results), 6)

    # Combined detection excludes bugs where every enabled detector errored out.
    evaluable_combined_bugs = [
        r for r in bugs if (not r.phase1_error) or (r.agentic_ran and r.agentic_status != "error") or r.a11y_detected
    ]
    agentic_and_a11y_pool = agentic_bugs if any(r.agentic_ran for r in bugs) else bugs

    return {
        "scenarios_total": len(results),
        "bugs_total": len(bugs),
        "drifts_total": len(drifts),
        "phase1_errors": phase1_errors,
        "agentic_errors": agentic_errors,
        "detection_rate_combined": _rate(
            sum(1 for r in evaluable_combined_bugs if r.combined_detected),
            len(evaluable_combined_bugs),
        ),
        "detection_rate_phase1": _rate(
            sum(1 for r in valid_p1_bugs if r.phase1_detected), len(valid_p1_bugs)
        ),
        "detection_rate_a11y": _rate(sum(1 for r in bugs if r.a11y_detected), len(bugs)),
        "detection_rate_agentic_and_a11y": _rate(
            sum(1 for r in agentic_and_a11y_pool if r.a11y_detected or r.agentic_detected),
            len(agentic_and_a11y_pool),
        ),
        "false_positive_rate_phase1": _rate(
            sum(1 for r in valid_p1_baselines if r.phase1_detected), len(valid_p1_baselines)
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
    if scenario_filter:
        valid_ids = {s.id for s in BENCHMARK_SCENARIOS}
        unknown_ids = sorted(set(scenario_filter) - valid_ids)
        if unknown_ids:
            raise ValueError(
                f"Unknown benchmark scenario ID(s): {', '.join(unknown_ids)}. "
                f"Valid IDs: {', '.join(s.id for s in BENCHMARK_SCENARIOS)}"
            )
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
    resolved_models_label = ",".join(resolve_model_pool(model_name))
    bench_t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="sharda_bench_") as tmp_root:
        tmp_root_path = Path(tmp_root)

        for idx, scenario in enumerate(scenarios, start=1):
            print(f"[{idx}/{len(scenarios)}] Running scenario `{scenario.id}` ({scenario.category})...", flush=True)
            scen_t0 = time.monotonic()
            scen_out = output_dir / scenario.id
            scen_out.mkdir(parents=True, exist_ok=True)
            # Clear stale subdirectories from previous runs so artifacts reflect only the current run.
            for stale_sub in ("phase2a", "healer"):
                shutil.rmtree(scen_out / stale_sub, ignore_errors=True)

            site_dir = prepare_mutated_site(
                fixtures_dir, tmp_root_path / scenario.id / "site", scenario
            )
            usage_cb = _create_usage_callback()

            with serve_fixtures(site_dir) as base_url:
                with langfuse_trace_scope(
                    f"phase3-{scenario.id}",
                    metadata={"category": scenario.category, "model": resolved_models_label},
                ) as (lf_client, lf_cb):
                    callbacks: list[Any] = []
                    if usage_cb is not None:
                        callbacks.append(usage_cb)
                    if lf_cb is not None:
                        callbacks.append(lf_cb)

                    # 1. Phase 1 deterministic suite
                    notes: list[str] = []
                    p1_total, p1_passed, p1_failed, p1_failures = _run_phase1_suite(
                        base_url,
                        scen_out / "phase1_junit.xml",
                        scen_out / "phase1_pw",
                    )
                    p1_error = (p1_total == 0 and p1_failed > 0) or any(
                        str(f.get("test_name") or "") in _PHASE1_INFRA_ERRORS for f in p1_failures
                    )
                    p1_detected = (not p1_error) and (p1_failed > 0)
                    if p1_error:
                        err_summary = p1_failures[0].get("test_name", "phase1_error") if p1_failures else "phase1_error"
                        notes.append(f"Phase 1 infrastructure error ({err_summary}); excluded from detection rate.")

                    # 2. axe-core a11y scan (isolated so one scenario failure doesn't discard others)
                    a11y_ids: list[str] = []
                    new_a11y: list[str] = []
                    try:
                        a11y = run_axe_scan(base_url)
                        a11y_ids = sorted({v.id for v in a11y.violations})
                        if scenario.category == "baseline" or baseline_a11y_ids is None:
                            if scenario.category == "baseline":
                                baseline_a11y_ids = set(a11y_ids)
                        else:
                            new_a11y = sorted(set(a11y_ids) - baseline_a11y_ids)
                    except Exception as exc:
                        notes.append(f"axe-core error: {type(exc).__name__}: {exc}")
                    a11y_detected = len(new_a11y) > 0

                    # 3. Optional Phase 2A LangGraph loop
                    agentic_ran = False
                    agentic_status: str | None = None
                    agentic_should_open_issue = False
                    agentic_passed = 0
                    agentic_total = 0
                    agentic_detected = False
                    agentic_failures: list[dict[str, Any]] = []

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

                    # 4. Selector-drift Healer evaluation (pass repo src_test directly so heal.patch uses
                    # repo-relative paths; heal_test_file verifies inside its own temp dir and never mutates in place).
                    heal_attempted = heal_healed = heal_verified = False
                    heal_old = heal_new = None
                    if scenario.category == "selector_drift" and scenario.heal_source_test and run_agentic:
                        repo_root = _resolve_repo_root()
                        src_test = Path(scenario.heal_source_test)
                        if not src_test.is_file():
                            src_test = repo_root / scenario.heal_source_test
                        heal_timeout_ms = _sanitize_fast_timeout_ms(3000)
                        for attempt in range(2):
                            try:
                                heal_res = heal_test_file(
                                    target_file=src_test,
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
                        try:
                            lf_client.score_current_trace(name="combined_detected", value=float(combined_detected))
                            lf_client.score_current_trace(name="latency_seconds", value=latency)
                            if heal_attempted:
                                lf_client.score_current_trace(
                                    name="heal_verified_passing",
                                    value=float(heal_verified),
                                )
                        except Exception as exc:
                            notes.append(f"Langfuse score error: {type(exc).__name__}: {exc}")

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
                            phase1_error=p1_error,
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
    try:
        payload = run_benchmark(
            fixtures_dir=Path(args.fixtures),
            output_dir=Path(args.output_dir),
            model_name=args.model,
            run_agentic=not args.skip_agentic,
            scenario_filter=args.scenarios,
        )
    except ModuleNotFoundError as exc:
        print(
            f"Missing optional dependency ({exc.name}). Install with: pip install -e '.[agentic]'",
            file=sys.stderr,
        )
        return 2
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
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
