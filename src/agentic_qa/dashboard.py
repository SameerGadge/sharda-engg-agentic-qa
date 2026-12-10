from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import html
import json
from pathlib import Path
import re
import threading
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from agentic_qa.utils import (
    IST,
    atomic_write_text,
    collect_agentic_failures,
    format_target_label,
    parse_junit_xml_records,
    read_json_if_exists,
    safe_href,
    to_ist_timestamp,
)


MAX_HISTORY_ENTRIES = 30


def _to_ist_timestamp(raw: str) -> str:
    return to_ist_timestamp(raw)


def _format_target_label(raw: Any, fallback: str = "n/a") -> str:
    return format_target_label(raw, fallback=fallback)


def _atomic_write_text(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    return read_json_if_exists(path)


def _read_phase1_junit(junit_path: Path | None) -> dict[str, Any] | None:
    if junit_path is None or not junit_path.is_file():
        return None
    total, passed, failed, errors, skipped, failures = parse_junit_xml_records(junit_path)
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "status": "passed" if (total > 0 and failed == 0 and errors == 0) else "failed",
        "failures": failures,
    }


def _enrich_phase3_scenarios(
    benchmark: dict[str, Any] | None,
    p3_dir: Path,
) -> dict[str, Any] | None:
    """Attach Phase 1 and Phase 2A failure details per scenario from saved artifacts."""
    if not benchmark:
        return None
    scenarios = benchmark.get("scenarios")
    if not isinstance(scenarios, list):
        return benchmark

    p3_root = p3_dir.resolve()
    enriched: list[dict[str, Any]] = []
    for raw in scenarios:
        if not isinstance(raw, dict):
            continue
        s = dict(raw)
        scen_id = str(s.get("scenario_id") or "").strip()
        try:
            scen_dir = (p3_dir / scen_id).resolve() if scen_id else None
        except (OSError, ValueError):
            scen_dir = None
        valid_scen_dir = scen_dir is not None and scen_dir.parent == p3_root

        if valid_scen_dir and scen_dir is not None and s.get("phase1_failures") is None:
            junit_path = scen_dir / "phase1_junit.xml"
            if junit_path.is_file():
                _, _, _, _, _, p1_fails = parse_junit_xml_records(junit_path)
                s["phase1_failures"] = p1_fails

        if valid_scen_dir and scen_dir is not None and s.get("agentic_failures") is None:
            scen_exec = _read_json_if_exists(scen_dir / "phase2a" / "execution.json")
            scen_triage = _read_json_if_exists(scen_dir / "phase2a" / "triage.json")
            if scen_exec or scen_triage:
                s["agentic_failures"] = collect_agentic_failures(scen_exec, scen_triage)

        enriched.append(s)

    return {**benchmark, "scenarios": enriched}


def build_dashboard_data(
    artifacts_dir: Path,
    phase1_junit: Path | None = None,
    previous_data_path: Path | None = None,
    *,
    append_history: bool = True,
) -> dict[str, Any]:
    """Collect Phase 1, 2A, 2B, and 3 JSON artifacts into a unified dashboard payload."""
    generated_at = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")

    phase1 = _read_phase1_junit(phase1_junit)

    p2a_dir = artifacts_dir / "phase2a"
    phase2a_summary = _read_json_if_exists(p2a_dir / "summary.json")
    phase2a_plan = _read_json_if_exists(p2a_dir / "test_plan.json")
    phase2a_execution = _read_json_if_exists(p2a_dir / "execution.json")
    phase2a_triage = _read_json_if_exists(p2a_dir / "triage.json")
    phase2a_failures = collect_agentic_failures(phase2a_execution, phase2a_triage)

    p2b_dir = artifacts_dir / "phase2b"
    phase2b_summary = _read_json_if_exists(p2b_dir / "phase2b_summary.json")
    a11y_report = _read_json_if_exists(p2b_dir / "a11y_report.json")
    visual_review = _read_json_if_exists(p2b_dir / "visual_review.json")
    personas_report = _read_json_if_exists(p2b_dir / "personas_report.json")

    p3_dir = artifacts_dir / "phase3"
    benchmark = _enrich_phase3_scenarios(_read_json_if_exists(p3_dir / "benchmark_results.json"), p3_dir)
    enquiry_tests = _read_json_if_exists(artifacts_dir / "enquiry_tests" / "results.json")

    target_site = _format_target_label(
        (phase2a_summary or {}).get("base_url") or (phase2b_summary or {}).get("base_url"),
        fallback="local fixtures / https://sharda-engg.in",
    )

    history: list[dict[str, Any]] = []
    if previous_data_path and previous_data_path.is_file():
        prev = _read_json_if_exists(previous_data_path) or {}
        if isinstance(prev.get("history"), list):
            for entry in prev["history"]:
                if not isinstance(entry, dict):
                    continue
                normalized = dict(entry)
                if normalized.get("timestamp"):
                    normalized["timestamp"] = _to_ist_timestamp(str(normalized["timestamp"]))
                history.append(normalized)

    raw_bench_sum = (benchmark or {}).get("summary")
    bench_sum = raw_bench_sum if isinstance(raw_bench_sum, dict) else {}
    if append_history:
        history_entry = {
            "timestamp": generated_at,
            "target": target_site,
            "phase1": f"{phase1['passed']}/{phase1['total']}" if phase1 else "n/a",
            "phase2a_status": (phase2a_summary or {}).get("overall_status", "n/a"),
            "a11y_violations": (phase2b_summary or {}).get("a11y_violations_count"),
            "visual_status": (phase2b_summary or {}).get("visual_status", "n/a"),
            "detection_rate": bench_sum.get("detection_rate_combined"),
            "healing_accuracy": bench_sum.get("healing_accuracy"),
        }
        history.append(history_entry)
        history = history[-MAX_HISTORY_ENTRIES:]

    return {
        "generated_at": generated_at,
        "target_site": target_site,
        "phase1": phase1,
        "phase2a": {
            "summary": phase2a_summary,
            "plan": phase2a_plan,
            "triage": phase2a_triage,
            "failures": phase2a_failures,
        },
        "phase2b": {
            "summary": phase2b_summary,
            "a11y": a11y_report,
            "visual": visual_review,
            "personas": personas_report,
        },
        "phase3": benchmark,
        "enquiry_tests": enquiry_tests,
        "history": history,
    }


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _pct(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "n/a"
    try:
        return f"{float(val) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="badge badge-{html.escape(tone)}">{html.escape(text)}</span>'


def _status_tone(status: str | None) -> str:
    if status in {"passed", "healthy", "pass", "True", "true"}:
        return "ok"
    if status in {"warnings", "partial"}:
        return "warn"
    if status in {"failed", "issues_found", "test_generation_error", "False", "false"}:
        return "bad"
    return "neutral"


def _summarize_failure_message(text: str, limit: int = 240) -> str:
    """Distill a verbose pytest/Playwright failure trace into a concise 1-2 line summary."""
    raw = text.strip()
    if not raw:
        return ""

    waiting_match = re.search(r"waiting for (locator\([^\n]+\))", raw)
    # Drop verbose Playwright Aria snapshots and multi-line call logs after the first error headline
    head = raw.split("Aria snapshot:", 1)[0]
    if "Call log:" in head:
        head = head.split("Call log:", 1)[0]

    lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    # Skip pytest's noisy "Skipping N identical trailing characters" line when a diff follows
    filtered = [ln for ln in lines if not ln.startswith("Skipping ") and ln != "Use -v to get more diff"]
    summary = " ".join(filtered or lines)

    if waiting_match:
        target = f"waiting for {waiting_match.group(1)}"
        if target not in summary:
            summary = f"{summary} — {target}" if summary else target

    if len(summary) <= limit:
        return summary
    return summary[: limit - 1].rstrip() + "…"


def _render_failure_list(
    failures: list[dict[str, Any]],
    *,
    wide: bool = False,
) -> str:
    """Render failed test items with concise failure/triage details."""
    items_html = ""
    for f in failures:
        if not isinstance(f, dict):
            continue
        name = html.escape(str(f.get("test_name") or "unknown"))
        badges = ""
        if f.get("classification"):
            badges += f" {_badge(str(f['classification']), 'bad' if f['classification'] == 'real_bug' else 'warn')}"
        if f.get("severity"):
            badges += f" {_badge(str(f['severity']), 'neutral')}"
        detail_parts = [
            _summarize_failure_message(str(part))
            for part in (f.get("root_cause"), f.get("message"))
            if part and str(part).strip()
        ]
        detail_html = (
            f"<div class='fail-msg'>{html.escape(' — '.join(detail_parts))}</div>"
            if detail_parts
            else ""
        )
        items_html += f"<li><code>{name}</code>{badges}{detail_html}</li>"
    cls = "fail-list fail-list-wide" if wide else "fail-list"
    return f'<ul class="{cls}">{items_html}</ul>'


def _render_failure_details(
    failures: list[dict[str, Any]],
    summary_label: str,
    *,
    open_by_default: bool = False,
    extra_class: str = "",
) -> str:
    """Render a collapsible list of failed tests and error/triage details."""
    if not failures:
        return ""
    open_attr = " open" if open_by_default else ""
    cls = f"fail-details {extra_class}".strip()
    return (
        f'<details class="{html.escape(cls)}"{open_attr}>'
        f"<summary>{html.escape(summary_label)}</summary>"
        f"{_render_failure_list(failures, wide=True)}"
        "</details>"
    )


def render_dashboard_html(
    data: dict[str, Any],
    *,
    enquiry_lab_href: str = "enquiry_lab.html",
) -> str:
    """Render a self-contained static HTML dashboard from *data*."""
    safe_lab_href = html.escape(safe_href(enquiry_lab_href) or "enquiry_lab.html", quote=True)
    p1 = data.get("phase1") if isinstance(data.get("phase1"), dict) else None
    p2a_block = data.get("phase2a") if isinstance(data.get("phase2a"), dict) else {}
    p2a_sum = p2a_block.get("summary") if isinstance(p2a_block.get("summary"), dict) else {}
    p2a_plan = p2a_block.get("plan") if isinstance(p2a_block.get("plan"), dict) else {}
    p2a_triage = p2a_block.get("triage") if isinstance(p2a_block.get("triage"), dict) else {}
    p2a_failures = [f for f in (p2a_block.get("failures") or []) if isinstance(f, dict)] if isinstance(p2a_block.get("failures"), list) else []
    p2b_block = data.get("phase2b") if isinstance(data.get("phase2b"), dict) else {}
    p2b_sum = p2b_block.get("summary") if isinstance(p2b_block.get("summary"), dict) else {}
    a11y = p2b_block.get("a11y") if isinstance(p2b_block.get("a11y"), dict) else {}
    visual = p2b_block.get("visual") if isinstance(p2b_block.get("visual"), dict) else {}
    personas = p2b_block.get("personas") if isinstance(p2b_block.get("personas"), dict) else {}
    p3 = data.get("phase3") if isinstance(data.get("phase3"), dict) else {}
    p3_sum = p3.get("summary") if isinstance(p3.get("summary"), dict) else {}
    p3_scenarios = [s for s in (p3.get("scenarios") or []) if isinstance(s, dict)] if isinstance(p3.get("scenarios"), list) else []

    p1_val = f"{p1['passed']}/{p1['total']}" if p1 else "No JUnit input"
    p1_tone = _status_tone(p1["status"]) if p1 else "neutral"
    p1_failures = (p1 or {}).get("failures") or []
    p1_fail_html = _render_failure_details(
        p1_failures,
        f"{len(p1_failures)} failed test{'s' if len(p1_failures) != 1 else ''}",
        open_by_default=False,
    )

    p2a_status = p2a_sum.get("overall_status", "not run")
    p2a_sub = (
        f"{p2a_sum.get('passed', 0)}/{p2a_sum.get('total', 0)} advisory tests passed"
        if p2a_sum
        else "Run agentic-qa to populate"
    )

    a11y_count = p2b_sum.get("a11y_violations_count")
    a11y_val = f"{a11y_count} violations" if a11y_count is not None else "not run"
    a11y_tone = "ok" if a11y_count == 0 else ("warn" if a11y_count is not None else "neutral")

    vis_status = p2b_sum.get("visual_status", "not run")

    # Phase 3 benchmark cards
    det_rate = _pct(p3_sum.get("detection_rate_combined"))
    fp_p1 = _pct(p3_sum.get("false_positive_rate_phase1"))
    fp_ag = _pct(p3_sum.get("false_positive_rate_agentic"))
    heal_acc = _pct(p3_sum.get("healing_accuracy"))
    tokens = _safe_int(p3_sum.get("total_tokens"), 0)
    actual_usd = _safe_float(p3_sum.get("actual_free_tier_usd"), 0.0)
    est_usd = _safe_float(p3_sum.get("estimated_paid_equivalent_usd"), 0.0)
    latency = p3_sum.get("total_latency_seconds")
    latency_str = html.escape(str(0.0 if latency is None else latency))

    # Benchmark scenario rows + full-width failure breakdown cards
    scenario_rows_html = ""
    p3_failure_cards = ""
    for s in p3_scenarios:
        cat = str(s.get("category", ""))
        is_baseline = cat == "baseline"
        scen_id = str(s.get("scenario_id", ""))
        p1_cell = f"{_safe_int(s.get('phase1_passed'), 0)}/{_safe_int(s.get('phase1_total'), 0)}"
        raw_p1_fails = s.get("phase1_failures")
        s_p1_fails = [f for f in raw_p1_fails if isinstance(f, dict)] if isinstance(raw_p1_fails, list) else []
        if s_p1_fails:
            p1_pill_cls = "fail-pill-bad" if is_baseline else "fail-pill-ok"
            p1_pill_lbl = (
                f"{len(s_p1_fails)} failed ▾"
                if is_baseline
                else f"{len(s_p1_fails)} detected ▾"
            )
            p1_pill = (
                f' <button type="button" class="fail-pill {p1_pill_cls} no-print" '
                f'data-scenario="{html.escape(scen_id)}" aria-expanded="false">'
                f"{p1_pill_lbl}</button>"
            )
        else:
            p1_pill = ""
        raw_new_a11y = s.get("new_a11y_violations")
        new_a11y = (
            ", ".join(str(v) for v in raw_new_a11y) if isinstance(raw_new_a11y, list) and raw_new_a11y else "none"
        )
        ag_cell = (
            f"{s.get('agentic_status')} ({_safe_int(s.get('agentic_passed'), 0)}/{_safe_int(s.get('agentic_total'), 0)})"
            if s.get("agentic_ran")
            else "skipped"
        )
        raw_ag_fails = s.get("agentic_failures")
        s_ag_fails = [af for af in raw_ag_fails if isinstance(af, dict)] if isinstance(raw_ag_fails, list) else []
        ag_expected: list[dict[str, Any]] = []
        ag_false_positives: list[dict[str, Any]] = []
        ag_script_errors: list[dict[str, Any]] = []
        for af in s_ag_fails:
            cls_name = str(af.get("classification") or "")
            if is_baseline:
                if cls_name in {"test_flaky_or_broken_script", "environment_or_third_party"}:
                    ag_script_errors.append(af)
                else:
                    ag_false_positives.append(af)
            elif cls_name in {"real_bug", "selector_drift"}:
                ag_expected.append(af)
            else:
                ag_script_errors.append(af)
        if s_ag_fails:
            if ag_false_positives:
                ag_pill_cls = "fail-pill-bad"
                if ag_script_errors:
                    ag_pill_lbl = (
                        f"{len(ag_false_positives)} false pos, "
                        f"{len(ag_script_errors)} script err ▾"
                    )
                else:
                    ag_pill_lbl = f"{len(ag_false_positives)} failed ▾"
            elif ag_script_errors and not ag_expected:
                ag_pill_cls = "fail-pill-warn"
                ag_pill_lbl = (
                    f"{len(ag_script_errors)} script error"
                    f"{'s' if len(ag_script_errors) != 1 else ''} ▾"
                )
            elif ag_expected and not ag_script_errors:
                ag_pill_cls = "fail-pill-ok"
                ag_pill_lbl = f"{len(ag_expected)} detected ▾"
            else:
                ag_pill_cls = "fail-pill-warn"
                ag_pill_lbl = (
                    f"{len(ag_expected)} detected, {len(ag_script_errors)} script err ▾"
                )
            ag_pill = (
                f' <button type="button" class="fail-pill {ag_pill_cls} no-print" '
                f'data-scenario="{html.escape(scen_id)}" aria-expanded="false">'
                f"{ag_pill_lbl}</button>"
            )
        else:
            ag_pill = ""
        comb = "Yes" if s.get("combined_detected") else "No"
        if s.get("heal_attempted"):
            heal_cell = (
                f"{'Verified' if s.get('heal_verified_passing') else 'Failed'}: "
                f"<code>{html.escape(str(s.get('heal_old_selector') or ''))}</code> → "
                f"<code>{html.escape(str(s.get('heal_new_selector') or ''))}</code>"
            )
        else:
            heal_cell = "—"
        s_tokens = _safe_int(s.get("total_tokens"), 0)
        s_lat = s.get("latency_seconds")
        s_lat_str = html.escape(str(0 if s_lat is None else s_lat))
        scenario_rows_html += (
            f'<tr data-category="{html.escape(cat)}">'
            f"<td><code>{html.escape(scen_id)}</code></td>"
            f"<td>{_badge(cat, 'neutral')}</td>"
            f'<td class="nowrap-cell">{html.escape(p1_cell)}{p1_pill}</td>'
            f"<td><code>{html.escape(new_a11y)}</code></td>"
            f"<td>{html.escape(ag_cell)}{ag_pill}</td>"
            f"<td>{_badge(comb, 'ok' if (cat == 'baseline' and comb == 'No') or (cat != 'baseline' and comb == 'Yes') else 'bad')}</td>"
            f"<td>{heal_cell}</td>"
            f"<td>{s_tokens:,}</td>"
            f"<td>{s_lat_str}s</td>"
            "</tr>\n"
        )
        if s_p1_fails or s_ag_fails:
            summary_badges: list[str] = []
            sub_lists = ""
            if s_p1_fails:
                if is_baseline:
                    summary_badges.append(
                        _badge(
                            f"{len(s_p1_fails)} Phase 1 false positive{'s' if len(s_p1_fails) != 1 else ''}",
                            "bad",
                        )
                    )
                    sub_lists += (
                        "<div class='p3-subhead p3-subhead-bad'>Phase 1 Unexpected Failures (False Positive)</div>"
                        f"{_render_failure_list(s_p1_fails, wide=True)}"
                    )
                else:
                    summary_badges.append(
                        _badge(
                            f"{len(s_p1_fails)} Phase 1 expected detection{'s' if len(s_p1_fails) != 1 else ''}",
                            "ok",
                        )
                    )
                    sub_lists += (
                        "<div class='p3-subhead p3-subhead-ok'>Phase 1 Expected Detections (Fault Caught)</div>"
                        f"{_render_failure_list(s_p1_fails, wide=True)}"
                    )
            if ag_expected:
                summary_badges.append(
                    _badge(
                        f"{len(ag_expected)} Agentic expected detection{'s' if len(ag_expected) != 1 else ''}",
                        "ok",
                    )
                )
                sub_lists += (
                    "<div class='p3-subhead p3-subhead-ok'>Agentic Expected Detections</div>"
                    f"{_render_failure_list(ag_expected, wide=True)}"
                )
            if ag_false_positives:
                summary_badges.append(
                    _badge(
                        f"{len(ag_false_positives)} Agentic false positive{'s' if len(ag_false_positives) != 1 else ''}",
                        "bad",
                    )
                )
                sub_lists += (
                    "<div class='p3-subhead p3-subhead-bad'>Agentic Unexpected Failures (False Positive)</div>"
                    f"{_render_failure_list(ag_false_positives, wide=True)}"
                )
            if ag_script_errors:
                summary_badges.append(
                    _badge(
                        f"{len(ag_script_errors)} Agentic script error{'s' if len(ag_script_errors) != 1 else ''}",
                        "warn",
                    )
                )
                sub_lists += (
                    "<div class='p3-subhead p3-subhead-warn'>Agentic Script Errors (Unexpected)</div>"
                    f"{_render_failure_list(ag_script_errors, wide=True)}"
                )
            p3_failure_cards += (
                f'<details class="p3-scenario-fail" id="fail-{html.escape(scen_id)}" '
                f'data-scenario="{html.escape(scen_id)}" data-category="{html.escape(cat)}">'
                "<summary class='p3-scenario-fail-head'>"
                f"<code>{html.escape(scen_id)}</code> "
                f"{_badge(cat, 'neutral')} "
                f"{' '.join(summary_badges)}"
                "</summary>"
                f"<div class='p3-scenario-body'>{sub_lists}</div>"
                "</details>\n"
            )
    if not scenario_rows_html:
        scenario_rows_html = '<tr><td colspan="9" class="muted">No Phase 3 benchmark results found.</td></tr>'
    p3_failures_section_html = (
        '<section class="card section" id="p3-failures-section">'
        '<details id="p3-failures-details" class="section-details" open>'
        '<summary class="section-summary" id="p3-failures-toggle">'
        f'<span class="section-title">Phase 3 Scenario Breakdown (Expected Detections vs. Script Errors) {_badge(str(sum(1 for s in p3_scenarios if (s.get("phase1_failures") or s.get("agentic_failures")))), "neutral")}</span>'
        '<span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>'
        "</summary>"
        '<div class="section-body">'
        '<div class="section-head" style="margin-bottom:8px;">'
        '<p class="small muted" style="margin: 0;">In bug and selector-drift scenarios, failing tests confirm the injected fault was caught (expected detections). Baseline failures and script errors indicate real test issues.</p>'
        '<button type="button" id="toggle-all-fails-btn" class="filter-btn no-print">Expand all</button>'
        "</div>"
        f"{p3_failure_cards}"
        "</div>"
        "</details>"
        "</section>"
        if p3_failure_cards
        else ""
    )

    # A11y violations list
    a11y_items_html = ""
    for v in a11y.get("violations") or []:
        if not isinstance(v, dict):
            continue
        raw_targets = v.get("targets") or []
        if not isinstance(raw_targets, list):
            raw_targets = [raw_targets]
        formatted_targets = [
            " > ".join(str(part) for part in t) if isinstance(t, list) else str(t)
            for t in raw_targets
        ]
        targets = ", ".join(f"<code>{html.escape(t)}</code>" for t in formatted_targets)
        a11y_items_html += (
            "<li>"
            f"<strong><code>{html.escape(str(v.get('id', '')))}</code></strong> "
            f"{_badge(str(v.get('impact') or 'unknown'), 'warn')} — "
            f"{html.escape(str(v.get('help', '')))} "
            f"<div class='small muted'>Nodes ({html.escape(str(v.get('nodes_count', 0)))}): {targets}</div>"
            "</li>"
        )
    if not a11y_items_html:
        a11y_items_html = "<li class='muted'>No axe-core violations recorded.</li>"

    # Personas list
    persona_items_html = ""
    for r in personas.get("results") or []:
        if not isinstance(r, dict):
            continue
        persona_items_html += (
            "<li>"
            f"<strong>{html.escape(str(r.get('persona_name', '')))}</strong> "
            f"<code>{html.escape(str(r.get('viewport', '')))}</code> — "
            f"Goal completed: {_badge(str(r.get('goal_completed')), _status_tone(str(r.get('goal_completed'))))}, "
            f"Clarity: <strong>{html.escape(str(r.get('clarity_score', 'n/a')))}/5</strong>"
            "</li>"
        )
    if not persona_items_html:
        persona_items_html = "<li class='muted'>Persona agents not run.</li>"

    # Phase 2A planned cases & failed tests
    p2a_fail_html = _render_failure_details(
        p2a_failures,
        f"Failed tests ({len(p2a_failures)})",
        open_by_default=True,
    )
    plan_items_html = ""
    for c in p2a_plan.get("cases") or []:
        if not isinstance(c, dict):
            continue
        plan_items_html += (
            "<li>"
            f"<code>{html.escape(str(c.get('id', '')))}</code> "
            f"{_badge(str(c.get('priority', '')), 'neutral')} — "
            f"{html.escape(str(c.get('title', '')))}"
            "</li>"
        )
    if not plan_items_html:
        plan_items_html = "<li class='muted'>No Phase 2A plan loaded.</li>"

    # Enquiry Form CSV Dataset results
    enq = data.get("enquiry_tests") or {}
    if not isinstance(enq, dict):
        enq = {}
    raw_enq_results = enq.get("results") or []
    enq_results = [r for r in raw_enq_results if isinstance(r, dict)] if isinstance(raw_enq_results, list) else []
    if enq:
        enq_total = _safe_int(enq.get("total"), len(enq_results))
        enq_passed = _safe_int(enq.get("passed"), 0)
        enq_failed = _safe_int(enq.get("failed"), max(0, enq_total - enq_passed))
        enq_badge = _badge(
            f"{enq_passed}/{enq_total} passed",
            "ok" if enq_total > 0 and enq_failed == 0 else ("bad" if enq_failed > 0 else "neutral"),
        )
        enq_meta = (
            f"Target: {_format_target_label(enq.get('target'))} · "
            f"Dataset: {enq.get('dataset', 'n/a')} · "
            f"Run: {_to_ist_timestamp(str(enq.get('generated_at', '')))} · "
            f"{enq.get('duration_seconds', 0)}s"
        )
    else:
        enq_badge = _badge("not run", "neutral")
        enq_meta = "Run `agentic-enquiry-test run` or launch `agentic-dashboard` to test CSV datasets."

    enq_rows_html = ""
    for r in enq_results:
        r_passed = bool(r.get("passed"))
        status_badge = _badge("PASS" if r_passed else "FAIL", "ok" if r_passed else "bad")
        exp_err = str(r.get("expected_error") or "")
        act_err = str(r.get("actual_error") or "")
        detail_txt = str(r.get("failure_reason") or "")
        if not detail_txt and r_passed:
            detail_txt = "WhatsApp opened" if _safe_int(r.get("wa_opened_count"), 0) == 1 else "Validation matched"
        exp_cell = html.escape(exp_err) if exp_err else '<span class="muted">valid submit</span>'
        act_cell = html.escape(act_err) if act_err else '<span class="muted">—</span>'
        enq_rows_html += (
            f'<tr data-enq-status="{"pass" if r_passed else "fail"}">'
            f"<td><code>{html.escape(str(r.get('case_id', '')))}</code></td>"
            f"<td>{html.escape(str(r.get('name', '')))}</td>"
            f"<td><code>{html.escape(str(r.get('phone', '')))}</code></td>"
            f"<td>{exp_cell}</td>"
            f"<td>{act_cell}</td>"
            f"<td>{status_badge}</td>"
            f'<td class="small">{html.escape(detail_txt)}</td>'
            "</tr>\n"
        )
    if not enq_rows_html:
        enq_rows_html = (
            '<tr><td colspan="7" class="muted">No CSV enquiry dataset run recorded yet.</td></tr>'
        )

    # History rows
    history_rows_html = ""
    for h in reversed(data.get("history") or []):
        det_str = _pct(h.get("detection_rate"))
        heal_str = _pct(h.get("healing_accuracy"))
        ts_str = _to_ist_timestamp(str(h.get("timestamp", "")))
        target_str = str(h.get("target") or "—")
        history_rows_html += (
            "<tr>"
            f"<td>{html.escape(ts_str)}</td>"
            f"<td><code>{html.escape(target_str)}</code></td>"
            f"<td>{html.escape(str(h.get('phase1', 'n/a')))}</td>"
            f"<td>{html.escape(str(h.get('phase2a_status', 'n/a')))}</td>"
            f"<td>{html.escape(str(h.get('a11y_violations') if h.get('a11y_violations') is not None else 'n/a'))}</td>"
            f"<td>{html.escape(str(h.get('visual_status', 'n/a')))}</td>"
            f"<td>{html.escape(det_str)}</td>"
            f"<td>{html.escape(heal_str)}</td>"
            "</tr>\n"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sharda Engineering Works — Agentic QA Dashboard</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #14213d;
      --heading: #1b3154;
      --muted: #5c6b82;
      --line: #dde3ee;
      --accent: #e09f1f;
      --navy: #1b3154;
      --header-bg: #1b3154;
      --header-sub: #cbd5e1;
      --th-bg: #f1f5f9;
      --code-bg: #eef2f7;
      --btn-bg: #ffffff;
      --btn-fg: #1b3154;
      --btn-active-bg: #1b3154;
      --btn-active-fg: #ffffff;
      --ok-bg: #e6f6ec;
      --ok-fg: #146c38;
      --ok-border: #9ae6b4;
      --warn-bg: #fff5db;
      --warn-fg: #8a5800;
      --warn-border: #f3d078;
      --bad-bg: #fde8e8;
      --bad-fg: #9b1c1c;
      --bad-border: #f5b5b5;
      --neu-bg: #eef2f7;
      --neu-fg: #334155;
      --highlight-ring: rgba(27, 49, 84, 0.14);
    }}
    @media screen {{
      :root[data-theme="dark"] {{
        --bg: #0b1220;
        --card: #111a2e;
        --text: #e6edf7;
        --heading: #e2e8f0;
        --muted: #94a3b8;
        --line: #23324d;
        --navy: #93c5fd;
        --header-bg: #16243f;
        --header-sub: #cbd5e1;
        --th-bg: #18253f;
        --code-bg: #1c2b47;
        --btn-bg: #17243d;
        --btn-fg: #e2e8f0;
        --btn-active-bg: #e09f1f;
        --btn-active-fg: #0f172a;
        --ok-bg: #123824;
        --ok-fg: #6ee7b7;
        --ok-border: #166534;
        --warn-bg: #3b2a0a;
        --warn-fg: #fcd34d;
        --warn-border: #854d0e;
        --bad-bg: #3b151a;
        --bad-fg: #fca5a5;
        --bad-border: #7f1d1d;
        --neu-bg: #1e293b;
        --neu-fg: #cbd5e1;
        --highlight-ring: rgba(224, 159, 31, 0.28);
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px 16px 48px; }}
    header {{
      background: var(--header-bg);
      color: #fff;
      padding: 20px 24px;
      border-radius: 12px;
      margin-bottom: 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    header h1 {{ margin: 0; font-size: 1.35rem; }}
    header p {{ margin: 4px 0 0; color: var(--header-sub); font-size: 0.9rem; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
      min-width: 0;
    }}
    .card h2 {{
      margin: 0 0 8px;
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .metric {{ font-size: 1.5rem; font-weight: 700; margin-bottom: 6px; }}
    .sub {{ font-size: 0.85rem; color: var(--muted); }}
    .section {{ margin-bottom: 20px; }}
    .section h3 {{ margin: 0 0 12px; font-size: 1.05rem; color: var(--heading); }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    @media (max-width: 820px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ text-align: left; padding: 10px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ background: var(--th-bg); font-weight: 600; color: var(--heading); white-space: nowrap; }}
    code {{ background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 0.84em; overflow-wrap: break-word; }}
    #benchmark-table td:first-child code,
    #benchmark-table td:nth-child(4) code {{ white-space: nowrap; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .badge-bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
    .badge-neutral {{ background: var(--neu-bg); color: var(--neu-fg); }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
    .filter-btn {{
      border: 1px solid var(--line);
      background: var(--btn-bg);
      color: var(--btn-fg);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.85rem;
    }}
    .filter-btn.active {{ background: var(--btn-active-bg); color: var(--btn-active-fg); border-color: var(--btn-active-bg); }}
    ul.clean {{ margin: 0; padding-left: 18px; display: grid; gap: 8px; }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 0.84rem; margin-top: 3px; }}
    .fail-details {{ margin-top: 6px; font-size: 0.82rem; }}
    .fail-details summary {{
      cursor: pointer;
      color: var(--bad-fg);
      font-weight: 600;
      user-select: none;
    }}
    .fail-list {{
      margin: 6px 0 0;
      padding-left: 16px;
      display: grid;
      gap: 6px;
      max-width: 340px;
    }}
    .fail-list code {{ overflow-wrap: anywhere; }}
    .fail-list-wide {{ max-width: none; gap: 6px; }}
    .card > .fail-details {{ margin-bottom: 10px; }}
    .card > .fail-details .fail-list {{ max-width: none; }}
    .fail-list li {{ min-width: 0; }}
    .fail-msg {{
      color: var(--muted);
      font-size: 0.78rem;
      margin-top: 2px;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .nowrap-cell {{ white-space: nowrap; }}
    .fail-pill {{
      display: inline-flex;
      align-items: center;
      margin-left: 4px;
      padding: 1px 7px;
      border-radius: 999px;
      border: 1px solid var(--bad-border);
      background: var(--bad-bg);
      color: var(--bad-fg);
      font-size: 0.74rem;
      font-weight: 600;
      cursor: pointer;
      vertical-align: middle;
    }}
    .fail-pill:hover, .fail-pill[aria-expanded="true"] {{
      background: var(--bad-fg);
      color: var(--bg);
      border-color: var(--bad-fg);
    }}
    .fail-pill-ok {{
      border-color: var(--ok-border);
      background: var(--ok-bg);
      color: var(--ok-fg);
    }}
    .fail-pill-ok:hover, .fail-pill-ok[aria-expanded="true"] {{
      background: var(--ok-fg);
      color: var(--bg);
      border-color: var(--ok-fg);
    }}
    .fail-pill-warn {{
      border-color: var(--warn-border);
      background: var(--warn-bg);
      color: var(--warn-fg);
    }}
    .fail-pill-warn:hover, .fail-pill-warn[aria-expanded="true"] {{
      background: var(--warn-fg);
      color: var(--bg);
      border-color: var(--warn-fg);
    }}
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }}
    .section-head h3 {{ margin: 0; }}
    .section-details {{ min-width: 0; max-width: 100%; }}
    .section-summary {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      cursor: pointer;
      list-style: none;
      user-select: none;
    }}
    .section-summary::-webkit-details-marker {{ display: none; }}
    .section-title {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      color: var(--heading);
      font-size: 1.05rem;
      font-weight: 700;
    }}
    .section-title::before {{
      content: "▸";
      color: var(--muted);
      font-size: 0.9rem;
      width: 12px;
      display: inline-block;
    }}
    .section-details[open] > .section-summary .section-title::before {{ content: "▾"; }}
    .section-toggle-hint::after {{ content: "Expand"; }}
    .section-details[open] > .section-summary .section-toggle-hint::after {{ content: "Collapse"; }}
    .section-body {{ margin-top: 12px; min-width: 0; max-width: 100%; }}
    .sub-results-details {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 12px;
      background: var(--bg);
      margin-top: 8px;
    }}
    .sub-results-details .section-title {{ font-size: 0.95rem; }}
    .p3-scenario-fail {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 10px;
      break-inside: avoid;
      transition: border-color 0.2s, box-shadow 0.2s;
    }}
    .p3-scenario-fail.highlight {{
      border-color: var(--accent);
      box-shadow: 0 0 0 2px var(--highlight-ring);
    }}
    .p3-scenario-fail:last-child {{ margin-bottom: 0; }}
    .p3-scenario-fail-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      cursor: pointer;
      list-style: none;
    }}
    .p3-scenario-fail-head::-webkit-details-marker {{ display: none; }}
    .p3-scenario-fail-head::before {{
      content: "▸";
      color: var(--muted);
      font-size: 0.85rem;
      width: 12px;
      display: inline-block;
    }}
    .p3-scenario-fail[open] > .p3-scenario-fail-head::before {{ content: "▾"; }}
    .p3-scenario-body {{ margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--line); }}
    .p3-subhead {{
      font-size: 0.76rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--heading);
      margin-top: 6px;
    }}
    .p3-subhead:first-child {{ margin-top: 0; }}
    .p3-subhead-ok {{ color: var(--ok-fg); }}
    .p3-subhead-warn {{ color: var(--warn-fg); }}
    .p3-subhead-bad {{ color: var(--bad-fg); }}
    .header-actions {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
    .theme-btn {{
      border: 1px solid rgba(255, 255, 255, 0.28);
      background: rgba(255, 255, 255, 0.12);
      color: #fff;
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.85rem;
    }}
    .theme-btn:hover {{ background: rgba(255, 255, 255, 0.2); }}
    .pdf-btn {{
      border: 1px solid rgba(255, 255, 255, 0.35);
      background: var(--accent);
      color: #14213d;
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 700;
      font-size: 0.85rem;
    }}
    .pdf-btn:hover {{ filter: brightness(1.06); }}
    .enquiry-panel {{
      background: var(--th-bg);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      margin: 10px 0 14px;
      display: grid;
      gap: 10px;
    }}
    .enquiry-panel[hidden] {{ display: none; }}
    .enquiry-controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .enquiry-input, .enquiry-select, .enquiry-textarea {{
      border: 1px solid var(--line);
      background: var(--card);
      color: var(--text);
      border-radius: 6px;
      padding: 6px 10px;
      font: inherit;
      font-size: 0.85rem;
    }}
    .enquiry-input-sm {{ width: 78px; }}
    .enquiry-textarea {{
      width: 100%;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
      resize: vertical;
    }}
    a.filter-btn {{ text-decoration: none; display: inline-block; }}
    a.theme-btn {{ text-decoration: none; display: inline-block; }}
    @page {{ size: A4; margin: 10mm; }}
    @media print {{
      * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
      body {{ background: #fff; color: #14213d; font-size: 11px; line-height: 1.38; }}
      .wrap {{ max-width: none; padding: 0; }}
      header {{ padding: 12px 16px; margin-bottom: 12px; }}
      header h1 {{ font-size: 1.15rem; }}
      .grid {{
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 8px;
        margin-bottom: 12px;
      }}
      .grid .card {{ padding: 10px; break-inside: avoid; }}
      .grid .card h2 {{ font-size: 0.7rem; margin-bottom: 4px; }}
      .metric {{ font-size: 1.05rem; margin-bottom: 3px; }}
      .sub {{ font-size: 0.74rem; }}
      .section {{ margin-bottom: 12px; }}
      .card {{ padding: 12px; }}
      .two-col {{ grid-template-columns: 1fr; gap: 12px; }}
      .no-print, .filters {{ display: none !important; }}
      .table-scroll {{ overflow: visible; }}
      table {{ font-size: 0.76rem; }}
      th, td {{ padding: 6px 6px; }}
      #benchmark-table tr, .fail-list li, ul.clean li {{ break-inside: avoid; }}
      .two-col .card {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Sharda Engineering Works — Agentic QA Dashboard</h1>
        <p>Target: {html.escape(str(data.get('target_site', '')))} · Generated: {html.escape(str(data.get('generated_at', '')))}</p>
      </div>
      <div class="header-actions">
        {_badge('Phase 1–4A Static Report', 'neutral')}
        <button type="button" id="toggle-sections-btn" class="theme-btn no-print">Collapse all</button>
        <a href="{safe_lab_href}" id="header-enquiry-lab-link" class="theme-btn no-print">Enquiry Lab ↗</a>
        <button type="button" id="theme-toggle-btn" class="theme-btn no-print" aria-pressed="false">Dark mode</button>
        <button type="button" id="save-pdf-btn" class="pdf-btn no-print">Save as PDF</button>
      </div>
    </header>

    <section class="grid" aria-label="Pipeline Summary Metrics">
      <article class="card">
        <h2>Phase 1 CI Gate</h2>
        <div class="metric">{html.escape(p1_val)}</div>
        <div class="sub">{_badge(p1['status'] if p1 else 'offline', p1_tone)} Deterministic suite</div>
        {p1_fail_html}
      </article>
      <article class="card">
        <h2>Phase 2A Advisory</h2>
        <div class="metric">{_badge(str(p2a_status), _status_tone(str(p2a_status)))}</div>
        <div class="sub">{html.escape(p2a_sub)}</div>
      </article>
      <article class="card">
        <h2>Phase 2B Accessibility &amp; Visual</h2>
        <div class="metric">{_badge(a11y_val, a11y_tone)}</div>
        <div class="sub">Visual review: {_badge(str(vis_status), _status_tone(str(vis_status)))}</div>
      </article>
      <article class="card">
        <h2>Phase 3 Detection &amp; Healing</h2>
        <div class="metric">{html.escape(det_rate)} / {html.escape(heal_acc)}</div>
        <div class="sub">FP (P1/Agentic): {html.escape(fp_p1)} / {html.escape(fp_ag)}</div>
      </article>
      <article class="card">
        <h2>Token Cost &amp; Latency</h2>
        <div class="metric">${actual_usd:.2f} <span class="sub">(est. ${est_usd:.4f})</span></div>
        <div class="sub">{tokens:,} tokens · {latency_str}s total</div>
      </article>
    </section>

    <section class="card section" id="phase2a-section">
      <details id="phase2a-details" class="section-details" open>
        <summary class="section-summary" id="phase2a-toggle">
          <span class="section-title">Phase 2A Advisory Plan &amp; Triage {_badge(str(p2a_status), _status_tone(str(p2a_status)))}</span>
          <span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>
        </summary>
        <div class="section-body">
          <p class="small">{html.escape(str(p2a_triage.get('summary') or 'No triage summary available.'))}</p>
          {p2a_fail_html}
          <ul class="clean">{plan_items_html}</ul>
        </div>
      </details>
    </section>

    <div class="two-col section" id="phase2b-section">
      <section class="card">
        <details id="phase2b-a11y-details" class="section-details" open>
          <summary class="section-summary" id="phase2b-a11y-toggle">
            <span class="section-title">Phase 2B Accessibility (<code>axe-core</code>, <code>iframes: false</code>)</span>
            <span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>
          </summary>
          <div class="section-body">
            <ul class="clean">{a11y_items_html}</ul>
          </div>
        </details>
      </section>
      <section class="card">
        <details id="phase2b-visual-details" class="section-details" open>
          <summary class="section-summary" id="phase2b-visual-toggle">
            <span class="section-title">Phase 2B Personas &amp; Visual Summary</span>
            <span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>
          </summary>
          <div class="section-body">
            <p class="small">{html.escape(str(visual.get('summary') or 'Visual review not run.'))}</p>
            <ul class="clean">{persona_items_html}</ul>
          </div>
        </details>
      </section>
    </div>

    <section class="card section" id="phase3-section">
      <details id="phase3-details" class="section-details" open>
        <summary class="section-summary" id="phase3-toggle">
          <span class="section-title">Phase 3 Bug-Injection Benchmark {_badge(f"{len(p3_scenarios)} scenarios", "neutral")}</span>
          <span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>
        </summary>
        <div class="section-body">
          <div class="filters" role="group" aria-label="Filter scenarios by category">
            <button class="filter-btn active" data-filter="all">All ({len(p3_scenarios)})</button>
            <button class="filter-btn" data-filter="baseline">Baseline</button>
            <button class="filter-btn" data-filter="bug">Bugs</button>
            <button class="filter-btn" data-filter="selector_drift">Selector Drift</button>
          </div>
          <div class="table-scroll">
            <table id="benchmark-table">
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th>Category</th>
                  <th>Phase 1</th>
                  <th>New a11y</th>
                  <th>Agentic</th>
                  <th>Detected</th>
                  <th>Healer</th>
                  <th>Tokens</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {scenario_rows_html}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>

    {p3_failures_section_html}

    <section class="card section" id="enquiry-csv-section">
      <div class="section-head">
        <h3>Enquiry Form CSV Dataset Tests <span id="enq-summary-badge">{enq_badge}</span></h3>
        <div class="filters no-print" role="group" aria-label="Enquiry Lab actions" style="margin:0;">
          <a href="{safe_lab_href}" id="open-enquiry-lab-link" class="filter-btn">Open Enquiry Lab (Synthetic + History) ↗</a>
        </div>
      </div>
      <p class="small muted" id="enq-meta" style="margin: 0 0 10px;">{html.escape(enq_meta)}</p>

      <div id="enquiry-interactive-panel" class="enquiry-panel no-print" hidden>
        <div class="enquiry-controls">
          <label class="small" for="csv-file-input">Upload CSV:</label>
          <input id="csv-file-input" class="enquiry-input" type="file" accept=".csv,text/csv">
          <a href="/api/enquiry/template" class="filter-btn" download="enquiry_template.csv">Download Template</a>
          <button type="button" id="csv-download-btn" class="filter-btn" hidden>Download Current CSV</button>
          <a href="/api/enquiry/results.csv" id="csv-results-link" class="filter-btn" download="enquiry_results.csv"{"" if enq_results else " hidden"}>Download Results CSV</a>
        </div>
        <div class="enquiry-controls">
          <label class="small" for="csv-target-select">Target:</label>
          <select id="csv-target-select" class="enquiry-select">
            <option value="fixtures">Local Fixtures</option>
            <option value="live">Live Site (read-only)</option>
          </select>
          <button type="button" id="csv-run-btn" class="pdf-btn">Run CSV Tests</button>
          <span id="csv-status" class="small muted" role="status"></span>
        </div>
        <textarea id="csv-editor" class="enquiry-textarea" rows="5" placeholder="case_id,name,phone,expected_error&#10;valid-1,Ramesh Patil,9876543210,"></textarea>
      </div>

      <details id="enquiry-results-details" class="section-details sub-results-details" open>
        <summary class="section-summary" id="enquiry-results-toggle">
          <span class="section-title">CSV Test Results <span id="enq-results-count" class="badge badge-neutral">{len(enq_results)} rows</span></span>
          <span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>
        </summary>
        <div class="section-body">
          <div class="filters no-print" role="group" aria-label="Filter CSV enquiry rows">
            <button type="button" class="filter-btn active" data-enq-filter="all">All</button>
            <button type="button" class="filter-btn" data-enq-filter="pass">Passed</button>
            <button type="button" class="filter-btn" data-enq-filter="fail">Failed</button>
          </div>
          <div class="table-scroll">
            <table id="enquiry-csv-table">
              <thead>
                <tr>
                  <th>Case ID</th>
                  <th>Name</th>
                  <th>Phone</th>
                  <th>Expected Error</th>
                  <th>Actual Error</th>
                  <th>Status</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody id="enquiry-csv-tbody">{enq_rows_html}</tbody>
            </table>
          </div>
        </div>
      </details>
    </section>

    <section class="card section" id="history-section">
      <details id="history-details" class="section-details" open>
        <summary class="section-summary" id="history-toggle">
          <span class="section-title">Recent Run History {_badge(str(len(data.get("history") or [])), "neutral")}</span>
          <span class="small muted section-toggle-hint no-print" aria-hidden="true"></span>
        </summary>
        <div class="section-body">
          <div class="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Time (IST)</th>
                  <th>Target</th>
                  <th>Phase 1</th>
                  <th>P2A</th>
                  <th>a11y</th>
                  <th>Visual</th>
                  <th>Detect</th>
                  <th>Heal</th>
                </tr>
              </thead>
              <tbody>{history_rows_html}</tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  </div>
  <script>
    (function () {{
      var themeBtn = document.getElementById('theme-toggle-btn');
      var rootEl = document.documentElement;
      function applyTheme(theme) {{
        rootEl.setAttribute('data-theme', theme);
        if (themeBtn) {{
          var isDark = theme === 'dark';
          themeBtn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
          themeBtn.textContent = isDark ? 'Light mode' : 'Dark mode';
        }}
      }}
      var initialTheme = 'light';
      try {{
        var savedTheme = localStorage.getItem('sharda_qa_theme');
        if (savedTheme === 'dark' || savedTheme === 'light') {{
          initialTheme = savedTheme;
        }} else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {{
          initialTheme = 'dark';
        }}
      }} catch (e) {{}}
      applyTheme(initialTheme);
      if (themeBtn) {{
        themeBtn.addEventListener('click', function () {{
          var nextTheme = rootEl.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
          applyTheme(nextTheme);
          try {{ localStorage.setItem('sharda_qa_theme', nextTheme); }} catch (e) {{}}
        }});
      }}
      var buttons = document.querySelectorAll('.filter-btn[data-filter]');
      var rows = document.querySelectorAll('#benchmark-table tbody tr[data-category]');
      var failCards = document.querySelectorAll('.p3-scenario-fail[data-category]');
      buttons.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          buttons.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          var filter = btn.getAttribute('data-filter');
          rows.forEach(function (row) {{
            var cat = row.getAttribute('data-category');
            row.style.display = (filter === 'all' || cat === filter) ? '' : 'none';
          }});
          failCards.forEach(function (card) {{
            var cat = card.getAttribute('data-category');
            card.style.display = (filter === 'all' || cat === filter) ? '' : 'none';
          }});
          syncToggleAllFailsLabel();
        }});
      }});
      var toggleAllBtn = document.getElementById('toggle-all-fails-btn');
      function syncToggleAllFailsLabel() {{
        if (!toggleAllBtn) return;
        var anyClosed = Array.prototype.some.call(failCards, function (c) {{
          return c.style.display !== 'none' && !c.open;
        }});
        toggleAllBtn.textContent = anyClosed ? 'Expand all' : 'Collapse all';
      }}
      function syncPills(scen, isOpen) {{
        document.querySelectorAll('.fail-pill[data-scenario]').forEach(function (p) {{
          if (p.getAttribute('data-scenario') === scen) {{
            p.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
          }}
        }});
      }}
      function findFailCard(scen) {{
        for (var i = 0; i < failCards.length; i++) {{
          if (failCards[i].getAttribute('data-scenario') === scen) {{
            return failCards[i];
          }}
        }}
        return null;
      }}
      failCards.forEach(function (card) {{
        card.addEventListener('toggle', function () {{
          syncPills(card.getAttribute('data-scenario'), card.open);
          syncToggleAllFailsLabel();
        }});
      }});
      document.querySelectorAll('.fail-pill[data-scenario]').forEach(function (pill) {{
        pill.addEventListener('click', function () {{
          var scen = pill.getAttribute('data-scenario');
          var target = findFailCard(scen);
          if (!target) return;
          var p3Parent = document.getElementById('p3-failures-details');
          if (p3Parent && !p3Parent.open) p3Parent.open = true;
          target.open = !target.open;
          syncPills(scen, target.open);
          if (target.open) {{
            target.classList.add('highlight');
            target.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
            setTimeout(function () {{ target.classList.remove('highlight'); }}, 1400);
          }}
        }});
      }});
      var sectionDetails = document.querySelectorAll('details.section-details');
      var toggleSectionsBtn = document.getElementById('toggle-sections-btn');
      function syncToggleSectionsLabel() {{
        if (!toggleSectionsBtn || !sectionDetails.length) return;
        var anyOpen = Array.prototype.some.call(sectionDetails, function (d) {{ return d.open; }});
        toggleSectionsBtn.textContent = anyOpen ? 'Collapse all' : 'Expand all';
      }}
      sectionDetails.forEach(function (d) {{
        var storeKey = d.id ? ('sharda_qa_sec_' + d.id) : '';
        if (storeKey) {{
          try {{
            var saved = localStorage.getItem(storeKey);
            if (saved === 'closed') d.open = false;
            else if (saved === 'open') d.open = true;
          }} catch (e) {{}}
        }}
        d.addEventListener('toggle', function () {{
          if (storeKey && !printPrepared) {{
            try {{ localStorage.setItem(storeKey, d.open ? 'open' : 'closed'); }} catch (e) {{}}
          }}
          syncToggleSectionsLabel();
        }});
      }});
      syncToggleSectionsLabel();
      if (toggleSectionsBtn) {{
        toggleSectionsBtn.addEventListener('click', function () {{
          var anyOpen = Array.prototype.some.call(sectionDetails, function (d) {{ return d.open; }});
          sectionDetails.forEach(function (d) {{ d.open = !anyOpen; }});
          syncToggleSectionsLabel();
        }});
      }}
      if (toggleAllBtn) {{
        toggleAllBtn.addEventListener('click', function () {{
          var anyClosed = Array.prototype.some.call(failCards, function (c) {{
            return c.style.display !== 'none' && !c.open;
          }});
          failCards.forEach(function (c) {{
            if (c.style.display !== 'none') {{
              c.open = anyClosed;
              syncPills(c.getAttribute('data-scenario'), anyClosed);
            }}
          }});
          syncToggleAllFailsLabel();
        }});
        syncToggleAllFailsLabel();
      }}
      var baseDocTitle = document.title;
      var reopenedForPrint = [];
      var printPrepared = false;
      function formatPrintTimestamp() {{
        var d = new Date();
        function pad(n) {{ return String(n).padStart(2, '0'); }}
        return (
          d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) +
          '_' + pad(d.getHours()) + '-' + pad(d.getMinutes()) + '-' + pad(d.getSeconds())
        );
      }}
      function prepareForPrint() {{
        if (printPrepared) return;
        printPrepared = true;
        reopenedForPrint = [];
        document.querySelectorAll('details.fail-details, details.p3-scenario-fail, details.section-details').forEach(function (d) {{
          if (!d.open) {{
            d.open = true;
            reopenedForPrint.push(d);
          }}
        }});
        document.title = 'Sharda_QA_Report_' + formatPrintTimestamp();
      }}
      function restoreAfterPrint() {{
        reopenedForPrint.forEach(function (d) {{ d.open = false; }});
        reopenedForPrint = [];
        document.title = baseDocTitle;
        setTimeout(function () {{ printPrepared = false; }}, 0);
      }}
      window.addEventListener('beforeprint', prepareForPrint);
      window.addEventListener('afterprint', restoreAfterPrint);
      var pdfBtn = document.getElementById('save-pdf-btn');
      if (pdfBtn) {{
        pdfBtn.addEventListener('click', function () {{
          prepareForPrint();
          window.print();
        }});
      }}
      function escHtml(s) {{
        return String(s == null ? '' : s)
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;')
          .replace(/'/g, '&#39;');
      }}
      function parseJsonResponse(r) {{
        return r.text().then(function (txt) {{
          var data = null;
          try {{ data = txt ? JSON.parse(txt) : null; }} catch (e) {{}}
          if (!r.ok) {{
            var msg = (data && data.error) ? data.error : ('HTTP ' + r.status + (txt ? ': ' + txt.slice(0, 200) : ''));
            throw new Error(msg);
          }}
          if (data === null) throw new Error('Invalid JSON response from server.');
          return data;
        }});
      }}
      var enqFilterButtons = document.querySelectorAll('.filter-btn[data-enq-filter]');
      var activeEnqFilter = 'all';
      function applyEnqFilter() {{
        document.querySelectorAll('#enquiry-csv-tbody tr[data-enq-status]').forEach(function (tr) {{
          var st = tr.getAttribute('data-enq-status');
          tr.style.display = (activeEnqFilter === 'all' || st === activeEnqFilter) ? '' : 'none';
        }});
      }}
      enqFilterButtons.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          enqFilterButtons.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          activeEnqFilter = btn.getAttribute('data-enq-filter');
          applyEnqFilter();
        }});
      }});
      function renderEnquiryResults(payload) {{
        if (!payload || !Array.isArray(payload.results)) return;
        var total = Number(payload.total || payload.results.length || 0);
        var passed = Number(payload.passed || 0);
        var failed = Number(payload.failed != null ? payload.failed : Math.max(0, total - passed));
        var tone = (total > 0 && failed === 0) ? 'ok' : (failed > 0 ? 'bad' : 'neutral');
        var badgeEl = document.getElementById('enq-summary-badge');
        if (badgeEl) {{
          badgeEl.innerHTML = '<span class="badge badge-' + tone + '">' + passed + '/' + total + ' passed</span>';
        }}
        var metaEl = document.getElementById('enq-meta');
        if (metaEl) {{
          metaEl.textContent =
            'Target: ' + (payload.target || 'n/a') +
            ' · Dataset: ' + (payload.dataset || 'n/a') +
            ' · Run: ' + (payload.generated_at || '') +
            ' · ' + (payload.duration_seconds || 0) + 's';
        }}
        var countEl = document.getElementById('enq-results-count');
        if (countEl) {{
          countEl.textContent = payload.results.length + ' rows';
        }}
        var enqResDetails = document.getElementById('enquiry-results-details');
        if (enqResDetails) enqResDetails.open = true;
        var resLink = document.getElementById('csv-results-link');
        if (resLink && payload.results.length) resLink.hidden = false;
        var tbody = document.getElementById('enquiry-csv-tbody');
        if (tbody) {{
          if (!payload.results.length) {{
            tbody.innerHTML = '<tr><td colspan="7" class="muted">No CSV enquiry dataset run recorded yet.</td></tr>';
          }} else {{
            tbody.innerHTML = payload.results.map(function (r) {{
              var ok = !!r.passed;
              var stBadge = '<span class="badge badge-' + (ok ? 'ok' : 'bad') + '">' + (ok ? 'PASS' : 'FAIL') + '</span>';
              var expHtml = r.expected_error ? escHtml(r.expected_error) : '<span class="muted">valid submit</span>';
              var actHtml = r.actual_error ? escHtml(r.actual_error) : '<span class="muted">—</span>';
              var detail = r.failure_reason || (ok ? (Number(r.wa_opened_count || 0) === 1 ? 'WhatsApp opened' : 'Validation matched') : '');
              return '<tr data-enq-status="' + (ok ? 'pass' : 'fail') + '">' +
                '<td><code>' + escHtml(r.case_id) + '</code></td>' +
                '<td>' + escHtml(r.name) + '</td>' +
                '<td><code>' + escHtml(r.phone) + '</code></td>' +
                '<td>' + expHtml + '</td>' +
                '<td>' + actHtml + '</td>' +
                '<td>' + stBadge + '</td>' +
                '<td class="small">' + escHtml(detail) + '</td>' +
                '</tr>';
            }}).join('');
            applyEnqFilter();
          }}
        }}
      }}
      var panel = document.getElementById('enquiry-interactive-panel');
      var currentDatasetName = 'dashboard_dataset.csv';
      if (panel && window.__DASHBOARD_INTERACTIVE__ === true) {{
          panel.hidden = false;
          var editor = document.getElementById('csv-editor');
          var fileInput = document.getElementById('csv-file-input');
          var runBtn = document.getElementById('csv-run-btn');
          var dlBtn = document.getElementById('csv-download-btn');
          var statusEl = document.getElementById('csv-status');
          var targetEl = document.getElementById('csv-target-select');

          if (fileInput) {{
            fileInput.addEventListener('change', function () {{
              var file = fileInput.files && fileInput.files[0];
              if (!file) return;
              if (file.size > 2000000) {{
                if (statusEl) statusEl.textContent = 'Error: CSV file exceeds 2 MB browser upload limit.';
                fileInput.value = '';
                return;
              }}
              currentDatasetName = file.name || 'uploaded.csv';
              var reader = new FileReader();
              reader.onerror = function () {{
                if (statusEl) statusEl.textContent = 'Error: Could not read file ' + currentDatasetName;
              }};
              reader.onload = function () {{
                if (editor) editor.value = String(reader.result || '');
                if (dlBtn) dlBtn.hidden = false;
                if (statusEl) statusEl.textContent = 'Loaded ' + currentDatasetName;
              }};
              reader.readAsText(file);
              fileInput.value = '';
            }});
          }}
          if (editor && dlBtn) {{
            editor.addEventListener('input', function () {{
              dlBtn.hidden = !(editor.value || '').trim();
            }});
          }}
          if (dlBtn && editor) {{
            dlBtn.addEventListener('click', function () {{
              var blob = new Blob([editor.value || ''], {{ type: 'text/csv;charset=utf-8' }});
              var url = URL.createObjectURL(blob);
              var a = document.createElement('a');
              a.href = url;
              a.download = currentDatasetName || 'enquiry_dataset.csv';
              document.body.appendChild(a);
              a.click();
              document.body.removeChild(a);
              URL.revokeObjectURL(url);
            }});
          }}
          if (runBtn) {{
            runBtn.addEventListener('click', function () {{
              var csvText = editor ? editor.value : '';
              var target = targetEl ? targetEl.value : 'fixtures';
              runBtn.disabled = true;
              if (statusEl) statusEl.textContent = 'Running CSV tests against ' + target + '...';
              fetch('/api/enquiry/run', {{
                method: 'POST',
                headers: {{ 'Content-Type': 'application/json' }},
                body: JSON.stringify({{ csv_text: csvText, dataset_name: currentDatasetName, target: target }})
              }}).then(parseJsonResponse).then(function (data) {{
                if (!data.ok) throw new Error(data.error || 'Run failed');
                renderEnquiryResults(data.payload);
                if (statusEl) statusEl.textContent = 'Done: ' + data.payload.passed + '/' + data.payload.total + ' passed.';
              }}).catch(function (err) {{
                if (statusEl) statusEl.textContent = 'Error: ' + err.message;
              }}).finally(function () {{
                runBtn.disabled = false;
              }});
            }});
          }}
      }}
    }})();
  </script>
</body>
</html>
"""


def default_pdf_filename(now: datetime | None = None) -> str:
    """Return a timestamped default PDF filename (IST) for versioned reports."""
    ts = (now or datetime.now(IST)).strftime("%Y%m%d_%H%M%S")
    return f"qa_report_{ts}.pdf"


def export_dashboard_pdf(html_path: Path, pdf_path: Path) -> Path:
    """Render *html_path* to a PDF file at *pdf_path* using headless Chromium."""
    from playwright.sync_api import sync_playwright

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            page.evaluate(
                "() => document.querySelectorAll('details.fail-details, details.p3-scenario-fail, details.section-details').forEach(d => { d.open = true; })"
            )
            page.emulate_media(media="print")
            page.pdf(
                path=str(pdf_path),
                format="A4",
                print_background=True,
                margin={"top": "10mm", "right": "10mm", "bottom": "10mm", "left": "10mm"},
            )
        finally:
            browser.close()
    return pdf_path


_DASHBOARD_THREAD_LOCK = threading.Lock()


@contextmanager
def _dashboard_data_lock(output_dir: Path) -> Iterator[None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".dashboard_data.lock"
    with _DASHBOARD_THREAD_LOCK:
        if fcntl is None:
            yield
            return
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def generate_dashboard(
    artifacts_dir: Path,
    output_dir: Path,
    phase1_junit: Path | None = None,
    pdf_path: Path | None = None,
    *,
    append_history: bool = True,
    enquiry_lab_href: str = "enquiry_lab.html",
) -> Path:
    """Build dashboard_data.json and index.html (and optional PDF) inside *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "dashboard_data.json"
    html_path = output_dir / "index.html"
    with _dashboard_data_lock(output_dir):
        data = build_dashboard_data(
            artifacts_dir=artifacts_dir,
            phase1_junit=phase1_junit,
            previous_data_path=data_path,
            append_history=append_history,
        )
        _atomic_write_text(data_path, json.dumps(data, indent=2, ensure_ascii=False))
        _atomic_write_text(html_path, render_dashboard_html(data, enquiry_lab_href=enquiry_lab_href))

    from agentic_qa.enquiry_dashboard import generate_enquiry_lab

    generate_enquiry_lab(
        artifacts_dir=artifacts_dir,
        output_path=output_dir / "enquiry_lab.html",
        main_dashboard_href="index.html",
    )
    if pdf_path is not None:
        export_dashboard_pdf(html_path, pdf_path)
    return html_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-dashboard",
        description="Phase 4A: Serve both interactive QA dashboards (or export static HTML/PDF).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Root directory containing phase1/, phase2a/, phase2b/, phase3/, and enquiry_tests/ artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/dashboard",
        help="Output directory for index.html and dashboard_data.json.",
    )
    parser.add_argument(
        "--lab-output-dir",
        default=None,
        help="Output directory for standalone Enquiry Lab HTML (default: <artifacts-dir>/enquiry_lab).",
    )
    parser.add_argument(
        "--phase1-junit",
        default=None,
        help="Optional JUnit XML path from a Phase 1 pytest run (auto-detects <artifacts-dir>/phase1/junit.xml).",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Export the generated dashboard report as a timestamped PDF and exit (unless --serve is also passed).",
    )
    parser.add_argument(
        "--pdf-path",
        default=None,
        help="Optional output path for the exported PDF report (implies --pdf).",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Generate static HTML/JSON artifacts and exit without starting the HTTP servers.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Explicitly start the interactive dashboard server(s) (default when neither --static-only nor --pdf is set).",
    )
    parser.add_argument(
        "--no-lab",
        action="store_true",
        help="Serve only the Main QA Dashboard on --port without starting the standalone Enquiry Lab port.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for Main QA Dashboard (default: 8000).",
    )
    parser.add_argument(
        "--lab-port",
        type=int,
        default=8010,
        help="Bind port for standalone Enquiry Lab dashboard (default: 8010).",
    )
    parser.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static mirror when running CSV tests against Local Fixtures.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.output_dir)
    lab_output_dir = Path(args.lab_output_dir) if args.lab_output_dir else (artifacts_dir / "enquiry_lab")

    phase1_junit: Path | None = Path(args.phase1_junit) if args.phase1_junit else None
    if phase1_junit is None:
        default_junit = artifacts_dir / "phase1" / "junit.xml"
        if default_junit.is_file():
            phase1_junit = default_junit

    pdf_path: Path | None = None
    if args.pdf_path:
        pdf_path = Path(args.pdf_path)
    elif args.pdf:
        pdf_path = output_dir / default_pdf_filename()

    should_serve = not args.static_only and (args.serve or pdf_path is None)

    if pdf_path is not None or not should_serve:
        html_path = generate_dashboard(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            phase1_junit=phase1_junit,
            pdf_path=pdf_path,
        )
        print(f"Dashboard generated: {html_path}")
        if pdf_path is not None:
            print(f"PDF report generated: {pdf_path}")
        if not should_serve:
            return 0

    from agentic_qa.dashboard_server import serve_dashboard, serve_dashboards

    if args.no_lab:
        return serve_dashboard(
            artifacts_dir=artifacts_dir,
            output_dir=output_dir,
            host=args.host,
            port=args.port,
            fixtures_dir=Path(args.fixtures),
            phase1_junit=phase1_junit,
            skip_initial_build=(pdf_path is not None),
        )

    return serve_dashboards(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        lab_output_dir=lab_output_dir,
        host=args.host,
        port=args.port,
        lab_port=args.lab_port,
        fixtures_dir=Path(args.fixtures),
        phase1_junit=phase1_junit,
    )


if __name__ == "__main__":
    raise SystemExit(main())
