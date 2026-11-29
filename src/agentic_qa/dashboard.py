from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

from agentic_qa.nodes.executor import _parse_junit_xml


MAX_HISTORY_ENTRIES = 30


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_phase1_junit(junit_path: Path | None) -> dict[str, Any] | None:
    if junit_path is None or not junit_path.is_file():
        return None
    total, passed, failed, errors, skipped, failures = _parse_junit_xml(junit_path)
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "status": "passed" if (total > 0 and failed == 0 and errors == 0) else "failed",
        "failures": [{"test_name": f.test_name, "message": f.message} for f in failures],
    }


def build_dashboard_data(
    artifacts_dir: Path,
    phase1_junit: Path | None = None,
    previous_data_path: Path | None = None,
) -> dict[str, Any]:
    """Collect Phase 1, 2A, 2B, and 3 JSON artifacts into a unified dashboard payload."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    phase1 = _read_phase1_junit(phase1_junit)

    p2a_dir = artifacts_dir / "phase2a"
    phase2a_summary = _read_json_if_exists(p2a_dir / "summary.json")
    phase2a_plan = _read_json_if_exists(p2a_dir / "test_plan.json")
    phase2a_triage = _read_json_if_exists(p2a_dir / "triage.json")

    p2b_dir = artifacts_dir / "phase2b"
    phase2b_summary = _read_json_if_exists(p2b_dir / "phase2b_summary.json")
    a11y_report = _read_json_if_exists(p2b_dir / "a11y_report.json")
    visual_review = _read_json_if_exists(p2b_dir / "visual_review.json")
    personas_report = _read_json_if_exists(p2b_dir / "personas_report.json")

    p3_dir = artifacts_dir / "phase3"
    benchmark = _read_json_if_exists(p3_dir / "benchmark_results.json")

    history: list[dict[str, Any]] = []
    if previous_data_path and previous_data_path.is_file():
        prev = _read_json_if_exists(previous_data_path) or {}
        if isinstance(prev.get("history"), list):
            history = list(prev["history"])

    bench_sum = (benchmark or {}).get("summary") or {}
    history_entry = {
        "timestamp": generated_at,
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
        "target_site": "https://sharda-engg.in",
        "phase1": phase1,
        "phase2a": {
            "summary": phase2a_summary,
            "plan": phase2a_plan,
            "triage": phase2a_triage,
        },
        "phase2b": {
            "summary": phase2b_summary,
            "a11y": a11y_report,
            "visual": visual_review,
            "personas": personas_report,
        },
        "phase3": benchmark,
        "history": history,
    }


def _pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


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


def render_dashboard_html(data: dict[str, Any]) -> str:
    """Render a self-contained static HTML dashboard from *data*."""
    p1 = data.get("phase1")
    p2a_sum = (data.get("phase2a") or {}).get("summary") or {}
    p2a_plan = (data.get("phase2a") or {}).get("plan") or {}
    p2a_triage = (data.get("phase2a") or {}).get("triage") or {}
    p2b_sum = (data.get("phase2b") or {}).get("summary") or {}
    a11y = (data.get("phase2b") or {}).get("a11y") or {}
    visual = (data.get("phase2b") or {}).get("visual") or {}
    personas = (data.get("phase2b") or {}).get("personas") or {}
    p3 = data.get("phase3") or {}
    p3_sum = p3.get("summary") or {}
    p3_scenarios = p3.get("scenarios") or []

    p1_val = f"{p1['passed']}/{p1['total']}" if p1 else "No JUnit input"
    p1_tone = _status_tone(p1["status"]) if p1 else "neutral"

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
    tokens = p3_sum.get("total_tokens", 0)
    est_usd = p3_sum.get("estimated_paid_equivalent_usd", 0.0)
    latency = p3_sum.get("total_latency_seconds", 0.0)

    # Benchmark scenario rows
    scenario_rows_html = ""
    for s in p3_scenarios:
        cat = s.get("category", "")
        p1_cell = f"{s.get('phase1_passed', 0)}/{s.get('phase1_total', 0)}"
        new_a11y = ", ".join(s.get("new_a11y_violations") or []) or "none"
        ag_cell = (
            f"{s.get('agentic_status')} ({s.get('agentic_passed', 0)}/{s.get('agentic_total', 0)})"
            if s.get("agentic_ran")
            else "skipped"
        )
        comb = "Yes" if s.get("combined_detected") else "No"
        if s.get("heal_attempted"):
            heal_cell = (
                f"{'Verified' if s.get('heal_verified_passing') else 'Failed'}: "
                f"<code>{html.escape(str(s.get('heal_old_selector') or ''))}</code> → "
                f"<code>{html.escape(str(s.get('heal_new_selector') or ''))}</code>"
            )
        else:
            heal_cell = "—"
        scenario_rows_html += (
            f'<tr data-category="{html.escape(cat)}">'
            f"<td><code>{html.escape(str(s.get('scenario_id', '')))}</code></td>"
            f"<td>{_badge(cat, 'neutral')}</td>"
            f"<td>{html.escape(p1_cell)}</td>"
            f"<td><code>{html.escape(new_a11y)}</code></td>"
            f"<td>{html.escape(ag_cell)}</td>"
            f"<td>{_badge(comb, 'ok' if (cat == 'baseline' and comb == 'No') or (cat != 'baseline' and comb == 'Yes') else 'bad')}</td>"
            f"<td>{heal_cell}</td>"
            f"<td>{s.get('total_tokens', 0):,}</td>"
            f"<td>{s.get('latency_seconds', 0)}s</td>"
            "</tr>\n"
        )
    if not scenario_rows_html:
        scenario_rows_html = '<tr><td colspan="9" class="muted">No Phase 3 benchmark results found.</td></tr>'

    # A11y violations list
    a11y_items_html = ""
    for v in a11y.get("violations") or []:
        targets = ", ".join(f"<code>{html.escape(t)}</code>" for t in (v.get("targets") or []))
        a11y_items_html += (
            "<li>"
            f"<strong><code>{html.escape(str(v.get('id', '')))}</code></strong> "
            f"{_badge(str(v.get('impact') or 'unknown'), 'warn')} — "
            f"{html.escape(str(v.get('help', '')))} "
            f"<div class='small muted'>Nodes ({v.get('nodes_count', 0)}): {targets}</div>"
            "</li>"
        )
    if not a11y_items_html:
        a11y_items_html = "<li class='muted'>No axe-core violations recorded.</li>"

    # Personas list
    persona_items_html = ""
    for r in personas.get("results") or []:
        persona_items_html += (
            "<li>"
            f"<strong>{html.escape(str(r.get('persona_name', '')))}</strong> "
            f"<code>{html.escape(str(r.get('viewport', '')))}</code> — "
            f"Goal completed: {_badge(str(r.get('goal_completed')), _status_tone(str(r.get('goal_completed'))))}, "
            f"Clarity: <strong>{r.get('clarity_score')}/5</strong>"
            "</li>"
        )
    if not persona_items_html:
        persona_items_html = "<li class='muted'>Persona agents not run.</li>"

    # Phase 2A planned cases
    plan_items_html = ""
    for c in p2a_plan.get("cases") or []:
        plan_items_html += (
            "<li>"
            f"<code>{html.escape(str(c.get('id', '')))}</code> "
            f"{_badge(str(c.get('priority', '')), 'neutral')} — "
            f"{html.escape(str(c.get('title', '')))}"
            "</li>"
        )
    if not plan_items_html:
        plan_items_html = "<li class='muted'>No Phase 2A plan loaded.</li>"

    # History rows
    history_rows_html = ""
    for h in reversed(data.get("history") or []):
        det_str = _pct(h.get("detection_rate"))
        heal_str = _pct(h.get("healing_accuracy"))
        history_rows_html += (
            "<tr>"
            f"<td>{html.escape(str(h.get('timestamp', '')))}</td>"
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
      --muted: #5c6b82;
      --line: #dde3ee;
      --accent: #e09f1f;
      --navy: #1b3154;
      --ok-bg: #e6f6ec;
      --ok-fg: #146c38;
      --warn-bg: #fff5db;
      --warn-fg: #8a5800;
      --bad-bg: #fde8e8;
      --bad-fg: #9b1c1c;
      --neu-bg: #eef2f7;
      --neu-fg: #334155;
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
      background: var(--navy);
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
    header p {{ margin: 4px 0 0; color: #cbd5e1; font-size: 0.9rem; }}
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
    .section h3 {{ margin: 0 0 12px; font-size: 1.05rem; color: var(--navy); }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    @media (max-width: 820px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ text-align: left; padding: 10px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; color: var(--navy); white-space: nowrap; }}
    code {{ background: #eef2f7; padding: 2px 5px; border-radius: 4px; font-size: 0.84em; overflow-wrap: anywhere; }}
    #benchmark-table td:first-child code {{ white-space: nowrap; overflow-wrap: normal; }}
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
      background: #fff;
      color: var(--navy);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.85rem;
    }}
    .filter-btn.active {{ background: var(--navy); color: #fff; border-color: var(--navy); }}
    ul.clean {{ margin: 0; padding-left: 18px; display: grid; gap: 8px; }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 0.84rem; margin-top: 3px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Sharda Engineering Works — Agentic QA Dashboard</h1>
        <p>Target: {html.escape(str(data.get('target_site', '')))} · Generated: {html.escape(str(data.get('generated_at', '')))}</p>
      </div>
      <div>{_badge('Phase 1–4A Static Report', 'neutral')}</div>
    </header>

    <section class="grid" aria-label="Pipeline Summary Metrics">
      <article class="card">
        <h2>Phase 1 CI Gate</h2>
        <div class="metric">{html.escape(p1_val)}</div>
        <div class="sub">{_badge(p1['status'] if p1 else 'offline', p1_tone)} Deterministic suite</div>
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
        <div class="metric">${p3_sum.get('actual_free_tier_usd', 0.0):.2f} <span class="sub">(est. ${est_usd:.4f})</span></div>
        <div class="sub">{tokens:,} tokens · {latency}s total</div>
      </article>
    </section>

    <section class="card section">
      <h3>Phase 3 Bug-Injection Benchmark</h3>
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
    </section>

    <div class="two-col section">
      <section class="card">
        <h3>Phase 2B Accessibility (<code>axe-core</code>, <code>iframes: false</code>)</h3>
        <ul class="clean">{a11y_items_html}</ul>
      </section>
      <section class="card">
        <h3>Phase 2B Personas &amp; Visual Summary</h3>
        <p class="small">{html.escape(str(visual.get('summary') or 'Visual review not run.'))}</p>
        <ul class="clean">{persona_items_html}</ul>
      </section>
    </div>

    <div class="two-col section">
      <section class="card">
        <h3>Phase 2A Advisory Plan &amp; Triage</h3>
        <p class="small">{html.escape(str(p2a_triage.get('summary') or 'No triage summary available.'))}</p>
        <ul class="clean">{plan_items_html}</ul>
      </section>
      <section class="card">
        <h3>Recent Run History</h3>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Time (UTC)</th>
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
      </section>
    </div>
  </div>
  <script>
    (function () {{
      var buttons = document.querySelectorAll('.filter-btn');
      var rows = document.querySelectorAll('#benchmark-table tbody tr[data-category]');
      buttons.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          buttons.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          var filter = btn.getAttribute('data-filter');
          rows.forEach(function (row) {{
            var cat = row.getAttribute('data-category');
            row.style.display = (filter === 'all' || cat === filter) ? '' : 'none';
          }});
        }});
      }});
    }})();
  </script>
</body>
</html>
"""


def generate_dashboard(
    artifacts_dir: Path,
    output_dir: Path,
    phase1_junit: Path | None = None,
) -> Path:
    """Build dashboard_data.json and index.html inside *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "dashboard_data.json"
    data = build_dashboard_data(
        artifacts_dir=artifacts_dir,
        phase1_junit=phase1_junit,
        previous_data_path=data_path,
    )
    data_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    html_path = output_dir / "index.html"
    html_path.write_text(render_dashboard_html(data), encoding="utf-8")
    return html_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-dashboard",
        description="Phase 4A: Generate static QA dashboard from Phase 1-3 artifacts.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Root directory containing phase2a/, phase2b/, and phase3/ artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/dashboard",
        help="Output directory for index.html and dashboard_data.json.",
    )
    parser.add_argument(
        "--phase1-junit",
        default=None,
        help="Optional JUnit XML path from a Phase 1 pytest run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    html_path = generate_dashboard(
        artifacts_dir=Path(args.artifacts_dir),
        output_dir=Path(args.output_dir),
        phase1_junit=Path(args.phase1_junit) if args.phase1_junit else None,
    )
    print(f"Dashboard generated: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
