from __future__ import annotations

import json
from pathlib import Path

from axe_playwright_python.sync_playwright import Axe
from playwright.sync_api import sync_playwright

from agentic_qa.models import A11yReport, A11yViolation, QAState


def run_axe_scan(
    base_url: str,
    headed: bool = False,
    slow_mo: int = 0,
) -> A11yReport:
    """Run axe-core accessibility scan on *base_url* excluding third-party iframes."""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed, slow_mo=slow_mo)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(base_url, wait_until="load")
            results = Axe().run(page, options={"iframes": False})
        finally:
            browser.close()

    raw = results.response
    violations: list[A11yViolation] = []
    for item in raw.get("violations", []):
        nodes = item.get("nodes", [])
        targets = [
            " > ".join(str(part) for part in node.get("target", []))
            for node in nodes[:5]
        ]
        violations.append(
            A11yViolation(
                id=item.get("id", "unknown"),
                impact=item.get("impact"),
                description=item.get("description", ""),
                help=item.get("help", ""),
                help_url=item.get("helpUrl", ""),
                nodes_count=len(nodes),
                targets=targets,
            )
        )

    return A11yReport(
        url=base_url,
        violations_count=results.violations_count,
        passes_count=len(raw.get("passes", [])),
        violations=violations,
    )


def _render_a11y_markdown(report: A11yReport) -> str:
    lines = [
        "# Accessibility Scan (axe-core, `iframes: false`)",
        "",
        f"- **Target:** `{report.url}`",
        f"- **Violations:** {report.violations_count}",
        f"- **Passes recorded:** {report.passes_count}",
        "",
    ]
    if not report.violations:
        lines.append("No axe-core accessibility violations detected.")
    else:
        for v in report.violations:
            lines.extend(
                [
                    f"## `{v.id}` (impact: `{v.impact}`, nodes: {v.nodes_count})",
                    f"- **Help:** {v.help} ([docs]({v.help_url}))",
                    f"- **Description:** {v.description}",
                    f"- **Sample targets:** {', '.join(f'`{t}`' for t in v.targets) or 'none'}",
                    "",
                ]
            )
    return "\n".join(lines)


def a11y_node(state: QAState) -> QAState:
    """LangGraph A11y node: runs axe-core with iframes=False and writes a11y_report.{json,md}."""
    report = run_axe_scan(
        state["base_url"],
        headed=bool(state.get("headed", False)),
        slow_mo=int(state.get("slow_mo") or 0),
    )
    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dict = report.model_dump()
    (out_dir / "a11y_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )
    (out_dir / "a11y_report.md").write_text(
        _render_a11y_markdown(report), encoding="utf-8"
    )
    return {"a11y_report": report_dict}
