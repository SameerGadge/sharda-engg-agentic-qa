from __future__ import annotations

import argparse
from datetime import datetime
import html
from pathlib import Path
from typing import Any

from agentic_qa.enquiry_synthetic import (
    DEFAULT_INDIC_LANGUAGES,
    DEFAULT_ROW_COUNT,
    DEFAULT_SYNTHETIC_MODEL,
    DEFAULT_TEMPERATURE,
    EDGE_CASE_SPECS,
    MAX_ROW_COUNT,
    SYNTHETIC_ROTATION_MODELS,
)
from agentic_qa.enquiry_tests import load_enquiry_history
from agentic_qa.utils import (
    IST,
    atomic_write_text,
    format_target_label,
    read_json_if_exists,
    to_ist_timestamp,
)


def _format_target_label(raw: Any) -> str:
    return format_target_label(raw)


def _atomic_write_text(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    return read_json_if_exists(path)


def build_enquiry_lab_data(artifacts_dir: Path) -> dict[str, Any]:
    """Collect latest CSV results and full generation/test history for the Enquiry Lab."""
    enquiry_dir = artifacts_dir / "enquiry_tests"
    results = _read_json_if_exists(enquiry_dir / "results.json")
    history = load_enquiry_history(enquiry_dir)
    return {
        "generated_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        "enquiry_tests": results,
        "history": history,
        "defaults": {
            "row_count": DEFAULT_ROW_COUNT,
            "max_row_count": MAX_ROW_COUNT,
            "model": DEFAULT_SYNTHETIC_MODEL,
            "temperature": DEFAULT_TEMPERATURE,
            "indic_languages": list(DEFAULT_INDIC_LANGUAGES),
            "edge_cases": [
                {"key": key, "label": label, "description": desc}
                for key, (label, desc) in EDGE_CASE_SPECS.items()
            ],
        },
    }


def _badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="badge badge-{html.escape(tone)}">{html.escape(text)}</span>'


def _as_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x is not None and str(x).strip()]
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    return [str(raw)]


def _format_params_html(kind: str, params: dict[str, Any]) -> str:
    if not isinstance(params, dict):
        params = {}
    parts: list[str] = []
    if kind == "generate":
        if params.get("row_count") is not None:
            parts.append(f"rows=<code>{html.escape(str(params['row_count']))}</code>")
        langs = _as_str_list(params.get("indic_languages"))
        if langs:
            lang_text = ", ".join(langs)
            parts.append(f"languages=<code>{html.escape(lang_text)}</code>")
        edges = _as_str_list(params.get("edge_cases"))
        if edges:
            parts.append(f"edge_cases=<code>{html.escape(', '.join(edges))}</code>")
        if params.get("model"):
            parts.append(f"model=<code>{html.escape(str(params['model']))}</code>")
        if params.get("extra_instructions"):
            parts.append(f"extra=<code>{html.escape(str(params['extra_instructions']))}</code>")
        if params.get("dataset"):
            parts.append(f"dataset=<code>{html.escape(str(params['dataset']))}</code>")
    else:
        target = params.get("target_mode") or params.get("target") or "n/a"
        parts.append(f"target=<code>{html.escape(str(target))}</code>")
        if params.get("dataset"):
            parts.append(f"dataset=<code>{html.escape(str(params['dataset']))}</code>")
        if params.get("row_count") is not None:
            parts.append(f"rows=<code>{html.escape(str(params['row_count']))}</code>")
        langs = _as_str_list(params.get("indic_languages"))
        if langs:
            parts.append(f"languages=<code>{html.escape(', '.join(langs))}</code>")
        if params.get("model"):
            parts.append(f"model=<code>{html.escape(str(params['model']))}</code>")
    return "<div class='param-chips'>" + " ".join(f"<span class='chip'>{p}</span>" for p in parts) + "</div>"


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_href(href: str | None) -> str | None:
    if not href:
        return None
    cleaned = href.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower.startswith(("http://", "https://")) or ("://" not in lower and not lower.startswith(("javascript:", "data:", "vbscript:"))):
        return cleaned
    return None


def _format_results_html(kind: str, status: str, res: dict[str, Any]) -> str:
    if not isinstance(res, dict):
        res = {}
    if kind == "generate":
        tone = "ok" if status == "generated" else "bad"
        badge = _badge("GENERATED" if status == "generated" else status.upper(), tone)
        rows = res.get("generated_rows", 0)
        tokens = _safe_int(res.get("total_tokens"), 0)
        dur = res.get("duration_seconds", 0)
        mismatches = _safe_int(res.get("label_mismatches_count"), 0)
        mismatch_badge = (
            " " + _badge(f"{mismatches} label mismatch{'es' if mismatches != 1 else ''}", "warn")
            if mismatches > 0
            else ""
        )
        return (
            f"{badge}{mismatch_badge} "
            f"<span class='small'><strong>{html.escape(str(rows))}</strong> rows · "
            f"{tokens:,} tokens · {html.escape(str(dur))}s</span>"
        )

    passed = _safe_int(res.get("passed"), 0)
    total = _safe_int(res.get("total"), 0)
    failed = _safe_int(res.get("failed"), max(0, total - passed))
    dur = res.get("duration_seconds", 0)
    rate_num = _safe_float(res.get("pass_rate"), None)
    rate_str = f"{rate_num * 100:.1f}%" if rate_num is not None else ("100.0%" if total and failed == 0 else "0.0%")
    tone = "ok" if total > 0 and failed == 0 else ("bad" if failed > 0 else "neutral")
    badge = _badge("PASS" if failed == 0 and total > 0 else "FAIL", tone)
    return (
        f"{badge} "
        f"<span class='small'><strong>{passed}/{total}</strong> ({rate_str}) · {html.escape(str(dur))}s</span>"
    )


def render_enquiry_lab_html(
    data: dict[str, Any],
    *,
    main_dashboard_href: str | None = "index.html",
) -> str:
    """Render the standalone Enquiry Lab HTML (Synthetic Generator + CSV Tester + History)."""
    defaults = data.get("defaults") or {}
    default_rows = int(defaults.get("row_count", DEFAULT_ROW_COUNT))
    max_rows = int(defaults.get("max_row_count", MAX_ROW_COUNT))
    default_model = str(defaults.get("model") or DEFAULT_SYNTHETIC_MODEL)
    default_temp = float(defaults.get("temperature", DEFAULT_TEMPERATURE))
    langs = list(defaults.get("indic_languages") or DEFAULT_INDIC_LANGUAGES)
    edge_items = list(defaults.get("edge_cases") or [])

    lang_checks_html = "\n".join(
        (
            f'<label class="check-pill">'
            f'<input type="checkbox" class="syn-lang-cb" value="{html.escape(lang)}" checked>'
            f"<span>{html.escape(lang)}</span>"
            f"</label>"
        )
        for lang in langs
    )

    edge_checks_html = "\n".join(
        (
            f'<label class="check-card" title="{html.escape(str(item.get("description", "")))}">'
            f'<input type="checkbox" class="syn-edge-cb" value="{html.escape(str(item.get("key", "")))}" checked>'
            f"<span><strong>{html.escape(str(item.get('label', '')))}</strong> "
            f"<code>{html.escape(str(item.get('key', '')))}</code></span>"
            f"</label>"
        )
        for item in edge_items
    )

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
            f"Run: {to_ist_timestamp(str(enq.get('generated_at', '')))} · "
            f"{enq.get('duration_seconds', 0)}s"
        )
    else:
        enq_badge = _badge("not run", "neutral")
        enq_meta = "Generate a synthetic dataset or load/upload a CSV to run #enquiry-form tests."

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
        enq_rows_html = '<tr><td colspan="7" class="muted">No CSV enquiry dataset run recorded yet.</td></tr>'

    raw_hist = data.get("history") or []
    history_entries = [e for e in reversed(raw_hist) if isinstance(e, dict)] if isinstance(raw_hist, list) else []
    history_count = len(history_entries)
    history_rows_html = ""
    for entry in history_entries:
        kind = str(entry.get("kind") or "test")
        kind_badge = _badge("Generate" if kind == "generate" else "CSV Test", "warn" if kind == "generate" else "neutral")
        params = entry.get("parameters") if isinstance(entry.get("parameters"), dict) else {}
        res = entry.get("results") if isinstance(entry.get("results"), dict) else {}
        ds_path = str(params.get("dataset") or res.get("dataset") or "")
        can_load = ds_path.startswith("generated/") or ds_path.startswith("uploads/")
        action_html = (
            f'<button type="button" class="filter-btn lab-load-history-btn" data-dataset="{html.escape(ds_path)}">Load CSV</button>'
            if can_load
            else '<span class="muted small">—</span>'
        )
        history_rows_html += (
            f'<tr data-hist-kind="{html.escape(kind)}">'
            f'<td class="nowrap-cell">{html.escape(str(entry.get("timestamp", "")))}</td>'
            f"<td>{kind_badge}</td>"
            f"<td>{_format_params_html(kind, params)}</td>"
            f"<td>{_format_results_html(kind, str(entry.get('status') or ''), res)}</td>"
            f'<td class="lab-interactive-only" hidden>{action_html}</td>'
            "</tr>\n"
        )
    if not history_rows_html:
        history_rows_html = (
            '<tr><td colspan="5" class="muted">No synthetic generation or CSV test runs recorded yet.</td></tr>'
        )

    safe_main_href = _safe_href(main_dashboard_href)
    back_link_html = (
        f'<a href="{html.escape(safe_main_href, quote=True)}" id="back-main-dashboard-link" class="theme-btn">← Main QA Dashboard</a>'
        if safe_main_href
        else ""
    )
    model_preset_options = "\n".join(
        f'              <option value="{html.escape(m, quote=True)}"></option>'
        for m in ("rotate", *SYNTHETIC_ROTATION_MODELS)
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sharda Engineering Works — Enquiry Lab (Synthetic + CSV)</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #14213d;
      --heading: #1b3154;
      --muted: #5c6b82;
      --line: #dde3ee;
      --accent: #e09f1f;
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
      --warn-bg: #fff5db;
      --warn-fg: #8a5800;
      --bad-bg: #fde8e8;
      --bad-fg: #9b1c1c;
      --neu-bg: #eef2f7;
      --neu-fg: #334155;
    }}
    @media screen {{
      :root[data-theme="dark"] {{
        --bg: #0b1220;
        --card: #111a2e;
        --text: #e6edf7;
        --heading: #e2e8f0;
        --muted: #94a3b8;
        --line: #23324d;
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
        --warn-bg: #3b2a0a;
        --warn-fg: #fcd34d;
        --bad-bg: #3b151a;
        --bad-fg: #fca5a5;
        --neu-bg: #1e293b;
        --neu-fg: #cbd5e1;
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
    .wrap {{ max-width: 1220px; margin: 0 auto; padding: 24px 16px 48px; }}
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
      text-decoration: none;
      display: inline-block;
    }}
    .theme-btn:hover {{ background: rgba(255, 255, 255, 0.2); }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
      min-width: 0;
    }}
    .section {{ margin-bottom: 20px; }}
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }}
    .section-head h2, .section-head h3 {{ margin: 0; color: var(--heading); font-size: 1.05rem; }}
    .lab-grid {{
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 16px;
      margin-bottom: 20px;
    }}
    @media (max-width: 920px) {{ .lab-grid {{ grid-template-columns: minmax(0, 1fr); }} }}
    .banner-note {{
      background: var(--warn-bg);
      color: var(--warn-fg);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 16px;
      font-size: 0.88rem;
    }}
    .field-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }}
    .field {{ display: grid; gap: 4px; min-width: 0; }}
    .field label {{ font-size: 0.82rem; font-weight: 600; color: var(--muted); }}
    .input, .select, .textarea {{
      border: 1px solid var(--line);
      background: var(--bg);
      color: var(--text);
      border-radius: 6px;
      padding: 7px 10px;
      font: inherit;
      font-size: 0.86rem;
      width: 100%;
    }}
    .textarea {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
      resize: vertical;
    }}
    .check-group-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin: 8px 0 6px;
    }}
    .check-group-head label {{ font-size: 0.82rem; font-weight: 600; color: var(--muted); }}
    .check-pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
    .check-pill {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px 9px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: var(--th-bg);
      font-size: 0.8rem;
      cursor: pointer;
    }}
    .check-cards {{ display: grid; gap: 6px; margin-bottom: 12px; }}
    .check-card {{
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 6px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--th-bg);
      font-size: 0.82rem;
      cursor: pointer;
      min-width: 0;
    }}
    .check-card span {{ min-width: 0; overflow-wrap: anywhere; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }}
    .filter-btn {{
      border: 1px solid var(--line);
      background: var(--btn-bg);
      color: var(--btn-fg);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.84rem;
      text-decoration: none;
      display: inline-block;
    }}
    .filter-btn.active {{
      background: var(--btn-active-bg);
      color: var(--btn-active-fg);
      border-color: var(--btn-active-bg);
    }}
    .primary-btn {{
      border: 1px solid rgba(0, 0, 0, 0.12);
      background: var(--accent);
      color: #14213d;
      padding: 7px 14px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 700;
      font-size: 0.85rem;
    }}
    .primary-btn:hover {{ filter: brightness(1.06); }}
    .primary-btn:disabled {{ opacity: 0.6; cursor: wait; }}
    .prompt-details {{
      margin-top: 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 8px 10px;
      background: var(--th-bg);
      min-width: 0;
      max-width: 100%;
    }}
    .prompt-details summary {{ cursor: pointer; font-weight: 600; font-size: 0.85rem; color: var(--heading); }}
    .prompt-pre {{
      margin: 8px 0 0;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.76rem;
      max-height: 280px;
      overflow-y: auto;
      color: var(--text);
    }}
    .history-details {{
      min-width: 0;
      max-width: 100%;
    }}
    .history-summary {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      cursor: pointer;
      list-style: none;
      user-select: none;
    }}
    .history-summary::-webkit-details-marker {{ display: none; }}
    .history-title {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      color: var(--heading);
      font-size: 1.05rem;
      font-weight: 700;
    }}
    .history-title::before {{
      content: "▸";
      color: var(--muted);
      font-size: 0.9rem;
      width: 12px;
      display: inline-block;
    }}
    .history-details[open] > .history-summary .history-title::before {{ content: "▾"; }}
    .history-toggle-hint::after {{ content: "Expand"; }}
    .history-details[open] > .history-summary .history-toggle-hint::after {{ content: "Collapse"; }}
    .history-body {{ margin-top: 12px; min-width: 0; max-width: 100%; }}
    .table-scroll {{ overflow-x: auto; max-width: 100%; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ background: var(--th-bg); font-weight: 600; color: var(--heading); white-space: nowrap; }}
    code {{ background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 0.83em; overflow-wrap: anywhere; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .badge-bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
    .badge-neutral {{ background: var(--neu-bg); color: var(--neu-fg); }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 0.82rem; overflow-wrap: break-word; }}
    #lab-meta {{ overflow-wrap: anywhere; }}
    .nowrap-cell {{ white-space: nowrap; }}
    .param-chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .chip {{
      background: var(--th-bg);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 2px 6px;
      font-size: 0.78rem;
    }}
    .mini-link {{
      background: none;
      border: none;
      color: var(--heading);
      text-decoration: underline;
      cursor: pointer;
      font-size: 0.78rem;
      padding: 0 4px;
    }}
    [hidden] {{ display: none !important; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Sharda Engineering Works — Enquiry Lab</h1>
        <p>Standalone Synthetic Indic/Edge-Case Generator · CSV Form Tester · Recent Runs History ({html.escape(str(data.get("generated_at", "")))})</p>
      </div>
      <div class="header-actions">
        {back_link_html}
        <button type="button" id="theme-toggle-btn" class="theme-btn" aria-pressed="false">Dark mode</button>
      </div>
    </header>

    <div id="lab-static-banner" class="banner-note">
      Static view: launch interactive mode via <code>agentic-dashboard</code> or <code>agentic-enquiry-lab</code> to preview prompts, generate synthetic CSVs, and execute Playwright checks.
    </div>

    <div class="lab-grid">
      <section class="card" id="synthetic-generator-card">
        <div class="section-head">
          <h2>1. Synthetic Data Generator</h2>
          <span class="badge badge-neutral">Standalone Module</span>
        </div>

        <div class="field-grid">
          <div class="field">
            <label for="syn-row-count">Row count</label>
            <input type="number" id="syn-row-count" class="input" min="1" max="{max_rows}" value="{default_rows}">
          </div>
          <div class="field">
            <label for="syn-model-input" title="Use 'rotate' to round-robin across {html.escape(', '.join(SYNTHETIC_ROTATION_MODELS))}">Model</label>
            <input type="text" id="syn-model-input" class="input" value="{html.escape(default_model)}" list="syn-model-presets" placeholder="rotate ({html.escape(', '.join(SYNTHETIC_ROTATION_MODELS))})">
            <datalist id="syn-model-presets">
{model_preset_options}
            </datalist>
          </div>
          <div class="field">
            <label for="syn-temperature">Temperature</label>
            <input type="number" id="syn-temperature" class="input" min="0" max="2.0" step="0.1" value="{default_temp}">
          </div>
        </div>

        <div class="check-group-head">
          <label>Indic languages / scripts</label>
          <span>
            <button type="button" id="syn-langs-all" class="mini-link">Select all</button>
            <button type="button" id="syn-langs-none" class="mini-link">Clear</button>
          </span>
        </div>
        <div class="check-pills" id="syn-lang-checkboxes">
          {lang_checks_html}
        </div>
        <div class="field" style="margin-bottom: 10px;">
          <label for="syn-custom-langs">Additional / custom languages (comma-separated)</label>
          <input type="text" id="syn-custom-langs" class="input" placeholder="e.g. Urdu, Assamese, Maithili, Kashmiri">
        </div>

        <div class="check-group-head">
          <label>Edge-case categories</label>
        </div>
        <div class="check-cards" id="syn-edge-checkboxes">
          {edge_checks_html}
        </div>

        <div class="field" style="margin-bottom: 12px;">
          <label for="syn-extra-instructions">Extra prompt instructions (optional)</label>
          <input type="text" id="syn-extra-instructions" class="input" placeholder="e.g. Focus on ZWNJ/ZWJ in Malayalam & 9-digit numbers">
        </div>

        <div class="controls lab-interactive-only" hidden>
          <button type="button" id="syn-preview-prompt-btn" class="filter-btn">Preview Prompt</button>
          <button type="button" id="syn-generate-btn" class="primary-btn">Generate Synthetic CSV</button>
          <span id="syn-status" class="small muted" role="status"></span>
        </div>

        <details id="syn-prompt-details" class="prompt-details">
          <summary>Prompt Preview (generated before calling model)</summary>
          <pre id="syn-prompt-preview" class="prompt-pre">Click "Preview Prompt" to inspect the exact prompt before calling the model.</pre>
        </details>
      </section>

      <section class="card" id="csv-tester-card">
        <div class="section-head">
          <h2>2. Enquiry Form CSV Tester</h2>
          <span id="lab-summary-badge">{enq_badge}</span>
        </div>
        <p class="small muted" id="lab-meta" style="margin: 0 0 10px;">{html.escape(enq_meta)}</p>

        <div id="lab-csv-controls" class="lab-interactive-only" hidden>
          <div class="controls">
            <input id="lab-csv-file-input" class="input" style="max-width: 240px;" type="file" accept=".csv,text/csv">
            <button type="button" id="lab-load-template-btn" class="filter-btn">Load Template</button>
            <button type="button" id="lab-csv-download-btn" class="filter-btn" hidden>Download Current CSV</button>
            <a href="/api/enquiry/results.csv" id="lab-csv-results-link" class="filter-btn" download="enquiry_results.csv"{"" if enq_results else " hidden"}>Download Results CSV</a>
          </div>
          <div class="controls">
            <label class="small" for="lab-csv-target-select">Target:</label>
            <select id="lab-csv-target-select" class="select" style="max-width: 200px;">
              <option value="fixtures">Local Fixtures</option>
              <option value="live">Live Site (read-only)</option>
            </select>
            <button type="button" id="lab-csv-run-btn" class="primary-btn">Run CSV Tests</button>
            <span id="lab-csv-status" class="small muted" role="status"></span>
          </div>
        </div>
        <textarea id="lab-csv-editor" class="textarea" rows="12" placeholder="case_id,name,phone,expected_error&#10;syn-01,रमेश पाटील,9876543210,"></textarea>
      </section>
    </div>

    <section class="card section" id="lab-results-section">
      <details id="lab-results-details" class="history-details" open>
        <summary class="history-summary" id="lab-results-toggle">
          <span class="history-title">Latest CSV Test Results <span id="lab-results-count" class="badge badge-neutral">{len(enq_results)} rows</span></span>
          <span class="small muted history-toggle-hint" aria-hidden="true"></span>
        </summary>
        <div class="history-body">
          <div class="controls" style="margin:0 0 10px;" role="group" aria-label="Filter CSV results">
            <button type="button" class="filter-btn active" data-lab-res-filter="all">All</button>
            <button type="button" class="filter-btn" data-lab-res-filter="pass">Passed</button>
            <button type="button" class="filter-btn" data-lab-res-filter="fail">Failed</button>
          </div>
          <div class="table-scroll">
            <table id="lab-results-table">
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
              <tbody id="lab-results-tbody">{enq_rows_html}</tbody>
            </table>
          </div>
        </div>
      </details>
    </section>

    <section class="card section" id="lab-history-section">
      <details id="lab-history-details" class="history-details" open>
        <summary class="history-summary" id="lab-history-toggle">
          <span class="history-title">Recent Runs History (Parameters &amp; Results) <span id="lab-history-count" class="badge badge-neutral">{history_count}</span></span>
          <span class="small muted history-toggle-hint" aria-hidden="true"></span>
        </summary>
        <div class="history-body">
          <div class="controls" style="margin:0 0 10px;" role="group" aria-label="Filter history runs">
            <button type="button" class="filter-btn active" data-hist-filter="all">All</button>
            <button type="button" class="filter-btn" data-hist-filter="generate">Synthetic Generate</button>
            <button type="button" class="filter-btn" data-hist-filter="test">CSV Test</button>
          </div>
          <div class="table-scroll">
            <table id="lab-history-table">
              <thead>
                <tr>
                  <th>Time (IST)</th>
                  <th>Type</th>
                  <th>Parameters</th>
                  <th>Results</th>
                  <th class="lab-interactive-only" hidden>Dataset</th>
                </tr>
              </thead>
              <tbody id="lab-history-tbody">{history_rows_html}</tbody>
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
        var saved = localStorage.getItem('sharda_qa_theme');
        if (saved === 'dark' || saved === 'light') {{
          initialTheme = saved;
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

      var activeResFilter = 'all';
      var resFilterBtns = document.querySelectorAll('.filter-btn[data-lab-res-filter]');
      function applyResFilter() {{
        document.querySelectorAll('#lab-results-tbody tr[data-enq-status]').forEach(function (tr) {{
          var st = tr.getAttribute('data-enq-status');
          tr.style.display = (activeResFilter === 'all' || st === activeResFilter) ? '' : 'none';
        }});
      }}
      resFilterBtns.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          resFilterBtns.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          activeResFilter = btn.getAttribute('data-lab-res-filter');
          applyResFilter();
        }});
      }});

      var activeHistFilter = 'all';
      var histFilterBtns = document.querySelectorAll('.filter-btn[data-hist-filter]');
      function applyHistFilter() {{
        document.querySelectorAll('#lab-history-tbody tr[data-hist-kind]').forEach(function (tr) {{
          var kind = tr.getAttribute('data-hist-kind');
          tr.style.display = (activeHistFilter === 'all' || kind === activeHistFilter) ? '' : 'none';
        }});
      }}
      histFilterBtns.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          histFilterBtns.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          activeHistFilter = btn.getAttribute('data-hist-filter');
          applyHistFilter();
        }});
      }});

      var resDetails = document.getElementById('lab-results-details');
      if (resDetails) {{
        try {{
          var savedResOpen = localStorage.getItem('sharda_lab_results_open');
          if (savedResOpen === 'closed') resDetails.open = false;
          else if (savedResOpen === 'open') resDetails.open = true;
        }} catch (e) {{}}
        resDetails.addEventListener('toggle', function () {{
          try {{ localStorage.setItem('sharda_lab_results_open', resDetails.open ? 'open' : 'closed'); }} catch (e) {{}}
        }});
      }}

      var histDetails = document.getElementById('lab-history-details');
      if (histDetails) {{
        try {{
          var savedHistOpen = localStorage.getItem('sharda_lab_history_open');
          if (savedHistOpen === 'closed') histDetails.open = false;
          else if (savedHistOpen === 'open') histDetails.open = true;
        }} catch (e) {{}}
        histDetails.addEventListener('toggle', function () {{
          try {{ localStorage.setItem('sharda_lab_history_open', histDetails.open ? 'open' : 'closed'); }} catch (e) {{}}
        }});
      }}

      var langsAllBtn = document.getElementById('syn-langs-all');
      var langsNoneBtn = document.getElementById('syn-langs-none');
      if (langsAllBtn) {{
        langsAllBtn.addEventListener('click', function () {{
          document.querySelectorAll('.syn-lang-cb').forEach(function (cb) {{ cb.checked = true; }});
        }});
      }}
      if (langsNoneBtn) {{
        langsNoneBtn.addEventListener('click', function () {{
          document.querySelectorAll('.syn-lang-cb').forEach(function (cb) {{ cb.checked = false; }});
        }});
      }}

      var isInteractive = window.__DASHBOARD_INTERACTIVE__ === true;
      if (isInteractive) {{
        var banner = document.getElementById('lab-static-banner');
        if (banner) banner.hidden = true;
        document.querySelectorAll('.lab-interactive-only').forEach(function (el) {{
          el.hidden = false;
        }});
      }}

      var editor = document.getElementById('lab-csv-editor');
      var dlBtn = document.getElementById('lab-csv-download-btn');
      var csvStatus = document.getElementById('lab-csv-status');
      var currentDatasetName = 'synthetic_enquiry.csv';
      var lastGenerationParams = null;

      function updateDownloadVisibility() {{
        if (dlBtn && editor) {{
          dlBtn.hidden = !(editor.value || '').trim();
        }}
      }}

      function renderResultsTable(payload) {{
        if (!payload || !Array.isArray(payload.results)) return;
        var total = Number(payload.total || payload.results.length || 0);
        var passed = Number(payload.passed || 0);
        var failed = Number(payload.failed != null ? payload.failed : Math.max(0, total - passed));
        var tone = (total > 0 && failed === 0) ? 'ok' : (failed > 0 ? 'bad' : 'neutral');
        var badgeEl = document.getElementById('lab-summary-badge');
        if (badgeEl) {{
          badgeEl.innerHTML = '<span class="badge badge-' + tone + '">' + passed + '/' + total + ' passed</span>';
        }}
        var metaEl = document.getElementById('lab-meta');
        if (metaEl) {{
          metaEl.textContent =
            'Target: ' + (payload.target || 'n/a') +
            ' · Dataset: ' + (payload.dataset || 'n/a') +
            ' · Run: ' + (payload.generated_at || '') +
            ' · ' + (payload.duration_seconds || 0) + 's';
        }}
        var resCountEl = document.getElementById('lab-results-count');
        if (resCountEl) {{
          resCountEl.textContent = payload.results.length + ' rows';
        }}
        var resLink = document.getElementById('lab-csv-results-link');
        if (resLink && payload.results.length) resLink.hidden = false;
        if (resDetails) resDetails.open = true;
        var tbody = document.getElementById('lab-results-tbody');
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
            applyResFilter();
          }}
        }}
      }}

      function formatParamsChips(kind, params) {{
        var p = params || {{}};
        var chips = [];
        if (kind === 'generate') {{
          if (p.row_count != null) chips.push('rows=<code>' + escHtml(p.row_count) + '</code>');
          if (Array.isArray(p.indic_languages) && p.indic_languages.length) {{
            chips.push('languages=<code>' + escHtml(p.indic_languages.join(', ')) + '</code>');
          }}
          if (Array.isArray(p.edge_cases) && p.edge_cases.length) {{
            chips.push('edge_cases=<code>' + escHtml(p.edge_cases.join(', ')) + '</code>');
          }}
          if (p.model) chips.push('model=<code>' + escHtml(p.model) + '</code>');
          if (p.extra_instructions) chips.push('extra=<code>' + escHtml(p.extra_instructions) + '</code>');
          if (p.dataset) chips.push('dataset=<code>' + escHtml(p.dataset) + '</code>');
        }} else {{
          chips.push('target=<code>' + escHtml(p.target_mode || p.target || 'n/a') + '</code>');
          if (p.dataset) chips.push('dataset=<code>' + escHtml(p.dataset) + '</code>');
          if (p.row_count != null) chips.push('rows=<code>' + escHtml(p.row_count) + '</code>');
          if (Array.isArray(p.indic_languages) && p.indic_languages.length) {{
            chips.push('languages=<code>' + escHtml(p.indic_languages.join(', ')) + '</code>');
          }}
          if (p.model) chips.push('model=<code>' + escHtml(p.model) + '</code>');
        }}
        return '<div class="param-chips">' + chips.map(function (c) {{ return '<span class="chip">' + c + '</span>'; }}).join('') + '</div>';
      }}

      function formatHistoryResults(kind, status, res) {{
        var r = res || {{}};
        if (kind === 'generate') {{
          var tone = status === 'generated' ? 'ok' : 'bad';
          var label = status === 'generated' ? 'GENERATED' : String(status || 'ERROR').toUpperCase();
          var mismatches = Number(r.label_mismatches_count || 0);
          var mismatchBadge = mismatches > 0
            ? ' <span class="badge badge-warn">' + mismatches + ' label mismatch' + (mismatches === 1 ? '' : 'es') + '</span>'
            : '';
          return '<span class="badge badge-' + tone + '">' + escHtml(label) + '</span>' + mismatchBadge + ' ' +
            '<span class="small"><strong>' + escHtml(r.generated_rows || 0) + '</strong> rows · ' +
            Number(r.total_tokens || 0).toLocaleString() + ' tokens · ' + escHtml(r.duration_seconds || 0) + 's</span>';
        }}
        var passed = Number(r.passed || 0);
        var total = Number(r.total || 0);
        var failed = Number(r.failed != null ? r.failed : Math.max(0, total - passed));
        var rate = r.pass_rate != null ? (Number(r.pass_rate) * 100).toFixed(1) + '%' : (total > 0 && failed === 0 ? '100.0%' : '0.0%');
        var toneTest = (total > 0 && failed === 0) ? 'ok' : (failed > 0 ? 'bad' : 'neutral');
        var labelTest = (failed === 0 && total > 0) ? 'PASS' : 'FAIL';
        return '<span class="badge badge-' + toneTest + '">' + labelTest + '</span> ' +
          '<span class="small"><strong>' + passed + '/' + total + '</strong> (' + rate + ') · ' + escHtml(r.duration_seconds || 0) + 's</span>';
      }}

      function renderHistoryTable(runs) {{
        var countEl = document.getElementById('lab-history-count');
        if (countEl && Array.isArray(runs)) countEl.textContent = String(runs.length);
        var tbody = document.getElementById('lab-history-tbody');
        if (!tbody || !Array.isArray(runs)) return;
        if (!runs.length) {{
          tbody.innerHTML = '<tr><td colspan="5" class="muted">No synthetic generation or CSV test runs recorded yet.</td></tr>';
          return;
        }}
        var newestFirst = runs.slice().reverse();
        tbody.innerHTML = newestFirst.map(function (entry) {{
          var kind = entry.kind || 'test';
          var kBadge = '<span class="badge badge-' + (kind === 'generate' ? 'warn' : 'neutral') + '">' +
            (kind === 'generate' ? 'Generate' : 'CSV Test') + '</span>';
          var params = entry.parameters || {{}};
          var res = entry.results || {{}};
          var ds = String(params.dataset || res.dataset || '');
          var canLoad = ds.indexOf('generated/') === 0 || ds.indexOf('uploads/') === 0;
          var btnHtml = canLoad
            ? '<button type="button" class="filter-btn lab-load-history-btn" data-dataset="' + escHtml(ds) + '">Load CSV</button>'
            : '<span class="muted small">—</span>';
          return '<tr data-hist-kind="' + escHtml(kind) + '">' +
            '<td class="nowrap-cell">' + escHtml(entry.timestamp || '') + '</td>' +
            '<td>' + kBadge + '</td>' +
            '<td>' + formatParamsChips(kind, params) + '</td>' +
            '<td>' + formatHistoryResults(kind, entry.status || '', res) + '</td>' +
            '<td class="lab-interactive-only"' + (isInteractive ? '' : ' hidden') + '>' + btnHtml + '</td>' +
            '</tr>';
        }}).join('');
        applyHistFilter();
      }}

      function collectGeneratorPayload() {{
        var rawRows = ((document.getElementById('syn-row-count') || {{}}).value || '').trim();
        var rowCount = rawRows !== '' ? Number(rawRows) : 20;
        var model = ((document.getElementById('syn-model-input') || {{}}).value || '').trim();
        var tempRaw = ((document.getElementById('syn-temperature') || {{}}).value || '').trim();
        var langs = [];
        document.querySelectorAll('.syn-lang-cb:checked').forEach(function (cb) {{
          langs.push(cb.value);
        }});
        var customRaw = ((document.getElementById('syn-custom-langs') || {{}}).value || '').trim();
        if (customRaw) {{
          customRaw.split(/[,;\\n]+/).forEach(function (part) {{
            var cleaned = part.trim();
            if (cleaned) langs.push(cleaned);
          }});
        }}
        var edges = [];
        document.querySelectorAll('.syn-edge-cb:checked').forEach(function (cb) {{
          edges.push(cb.value);
        }});
        var extra = ((document.getElementById('syn-extra-instructions') || {{}}).value || '').trim();
        var tempParsed = null;
        if (tempRaw !== '') {{
          var tempNum = Number(tempRaw);
          tempParsed = Number.isFinite(tempNum) ? tempNum : tempRaw;
        }}
        return {{
          row_count: rowCount,
          indic_languages: langs,
          edge_cases: edges,
          extra_instructions: extra,
          model: model || null,
          temperature: tempParsed
        }};
      }}

      if (!isInteractive) return;

      var fileInput = document.getElementById('lab-csv-file-input');
      var loadTemplateBtn = document.getElementById('lab-load-template-btn');
      var runBtn = document.getElementById('lab-csv-run-btn');
      var targetEl = document.getElementById('lab-csv-target-select');
      var previewBtn = document.getElementById('syn-preview-prompt-btn');
      var genBtn = document.getElementById('syn-generate-btn');
      var synStatus = document.getElementById('syn-status');
      var promptPre = document.getElementById('syn-prompt-preview');
      var promptDetails = document.getElementById('syn-prompt-details');

      if (editor) {{
        editor.addEventListener('input', function () {{
          lastGenerationParams = null;
          updateDownloadVisibility();
        }});
      }}
      if (fileInput) {{
        fileInput.addEventListener('change', function () {{
          var file = fileInput.files && fileInput.files[0];
          if (!file) return;
          if (file.size > 2000000) {{
            if (csvStatus) csvStatus.textContent = 'Error: CSV file exceeds 2 MB browser upload limit.';
            fileInput.value = '';
            return;
          }}
          currentDatasetName = file.name || 'uploaded.csv';
          lastGenerationParams = null;
          var reader = new FileReader();
          reader.onerror = function () {{
            if (csvStatus) csvStatus.textContent = 'Error: Could not read file ' + currentDatasetName;
          }};
          reader.onload = function () {{
            if (editor) editor.value = String(reader.result || '');
            updateDownloadVisibility();
            if (csvStatus) csvStatus.textContent = 'Loaded ' + currentDatasetName;
          }};
          reader.readAsText(file);
          fileInput.value = '';
        }});
      }}
      if (loadTemplateBtn) {{
        loadTemplateBtn.addEventListener('click', function () {{
          fetch('/api/enquiry/template').then(function (r) {{
            if (!r.ok) throw new Error('Failed to load template (HTTP ' + r.status + ')');
            return r.text();
          }}).then(function (txt) {{
            currentDatasetName = 'enquiry_template.csv';
            lastGenerationParams = null;
            if (editor) editor.value = txt;
            updateDownloadVisibility();
            if (csvStatus) csvStatus.textContent = 'Loaded starter template.';
          }}).catch(function (err) {{
            if (csvStatus) csvStatus.textContent = 'Error: ' + err.message;
          }});
        }});
      }}
      if (dlBtn && editor) {{
        dlBtn.addEventListener('click', function () {{
          var blob = new Blob([editor.value || ''], {{ type: 'text/csv;charset=utf-8' }});
          var url = URL.createObjectURL(blob);
          var a = document.createElement('a');
          a.href = url;
          a.download = currentDatasetName || 'synthetic_enquiry.csv';
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          URL.revokeObjectURL(url);
        }});
      }}

      if (previewBtn) {{
        previewBtn.addEventListener('click', function () {{
          var payload = collectGeneratorPayload();
          previewBtn.disabled = true;
          if (synStatus) synStatus.textContent = 'Building prompt...';
          fetch('/api/enquiry/prompt', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify(payload)
          }}).then(parseJsonResponse).then(function (data) {{
            if (!data.ok) throw new Error(data.error || 'Prompt generation failed');
            if (promptPre) promptPre.textContent = data.prompt || '';
            if (promptDetails) promptDetails.open = true;
            if (synStatus) synStatus.textContent = 'Prompt ready (' + (data.prompt || '').length + ' chars).';
          }}).catch(function (err) {{
            if (synStatus) synStatus.textContent = 'Error: ' + err.message;
          }}).finally(function () {{
            previewBtn.disabled = false;
          }});
        }});
      }}

      if (genBtn) {{
        genBtn.addEventListener('click', function () {{
          var payload = collectGeneratorPayload();
          genBtn.disabled = true;
          if (synStatus) synStatus.textContent = 'Generating ' + payload.row_count + ' synthetic rows...';
          fetch('/api/enquiry/generate', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify(payload)
          }}).then(parseJsonResponse).then(function (data) {{
            if (!data.ok) throw new Error(data.error || 'Generation failed');
            var res = data.payload || {{}};
            if (promptPre && res.prompt) promptPre.textContent = res.prompt;
            if (editor && res.csv_text) editor.value = res.csv_text;
            currentDatasetName = res.dataset_filename || 'synthetic_enquiry.csv';
            lastGenerationParams = {{
              indic_languages: res.indic_languages || payload.indic_languages,
              edge_cases: res.edge_cases || payload.edge_cases,
              model: res.model || payload.model
            }};
            updateDownloadVisibility();
            if (Array.isArray(data.history)) renderHistoryTable(data.history);
            if (synStatus) {{
              var mismatchCount = Number(res.label_mismatches_count || 0);
              var mismatchNote = mismatchCount > 0
                ? ' · ' + mismatchCount + ' label mismatch' + (mismatchCount === 1 ? '' : 'es') + ' corrected'
                : '';
              synStatus.textContent = 'Generated ' + res.row_count_generated + ' rows (' + (res.duration_seconds || 0) + 's' + mismatchNote + '). Ready to test.';
            }}
          }}).catch(function (err) {{
            if (synStatus) synStatus.textContent = 'Error: ' + err.message;
          }}).finally(function () {{
            genBtn.disabled = false;
          }});
        }});
      }}

      if (runBtn) {{
        runBtn.addEventListener('click', function () {{
          var csvText = editor ? editor.value : '';
          var target = targetEl ? targetEl.value : 'fixtures';
          runBtn.disabled = true;
          if (csvStatus) csvStatus.textContent = 'Running CSV tests against ' + target + '...';
          fetch('/api/enquiry/run', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{
              csv_text: csvText,
              dataset_name: currentDatasetName,
              target: target,
              generation_params: lastGenerationParams
            }})
          }}).then(parseJsonResponse).then(function (data) {{
            if (!data.ok) throw new Error(data.error || 'Run failed');
            renderResultsTable(data.payload);
            if (Array.isArray(data.history)) renderHistoryTable(data.history);
            if (csvStatus) csvStatus.textContent = 'Done: ' + data.payload.passed + '/' + data.payload.total + ' passed.';
          }}).catch(function (err) {{
            if (csvStatus) csvStatus.textContent = 'Error: ' + err.message;
          }}).finally(function () {{
            runBtn.disabled = false;
          }});
        }});
      }}

      var histTbody = document.getElementById('lab-history-tbody');
      if (histTbody) {{
        histTbody.addEventListener('click', function (ev) {{
          var btn = ev.target && ev.target.closest ? ev.target.closest('.lab-load-history-btn') : null;
          if (!btn) return;
          var ds = btn.getAttribute('data-dataset') || '';
          if (!ds) return;
          fetch('/api/enquiry/dataset?name=' + encodeURIComponent(ds))
            .then(parseJsonResponse)
            .then(function (data) {{
              if (!data.ok) throw new Error(data.error || 'Could not load dataset');
              if (editor) editor.value = data.csv_text || '';
              currentDatasetName = ds.split('/').pop() || 'loaded.csv';
              lastGenerationParams = null;
              updateDownloadVisibility();
              if (csvStatus) csvStatus.textContent = 'Loaded ' + ds + ' from history.';
            }})
            .catch(function (err) {{
              if (csvStatus) csvStatus.textContent = 'Error: ' + err.message;
            }});
        }});
      }}
    }})();
  </script>
</body>
</html>
"""


def generate_enquiry_lab(
    *,
    artifacts_dir: Path,
    output_path: Path,
    main_dashboard_href: str | None = "index.html",
) -> Path:
    """Write the standalone Enquiry Lab HTML page to *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_enquiry_lab_data(artifacts_dir)
    _atomic_write_text(
        output_path,
        render_enquiry_lab_html(data, main_dashboard_href=main_dashboard_href),
    )
    return output_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-enquiry-lab",
        description="Serve the standalone Enquiry Lab dashboard (Synthetic Generator + CSV Tester + History).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Root artifacts directory containing enquiry_tests/ (default: artifacts).",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/enquiry_lab",
        help="Output directory for enquiry_lab.html (default: artifacts/enquiry_lab).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8010,
        help="Bind port (default: 8010).",
    )
    parser.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static mirror for Local Fixtures runs (default: fixtures).",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Write enquiry_lab.html and exit without starting the HTTP server.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.output_dir)
    if args.static_only:
        out_file = generate_enquiry_lab(
            artifacts_dir=artifacts_dir,
            output_path=output_dir / "enquiry_lab.html",
            main_dashboard_href=None,
        )
        print(f"Enquiry Lab HTML generated: {out_file}")
        return 0

    from agentic_qa.dashboard_server import serve_enquiry_lab

    return serve_enquiry_lab(
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        host=args.host,
        port=args.port,
        fixtures_dir=Path(args.fixtures),
    )


if __name__ == "__main__":
    raise SystemExit(main())
