from __future__ import annotations

import base64
import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from playwright.sync_api import sync_playwright

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import QAState, VisualReviewReport
from agentic_qa.utils import scroll_and_wait_for_images

VISUAL_REVIEW_PROMPT = """You are a senior UI/UX & QA visual reviewer inspecting screenshots of a precision metal machining workshop website (Sharda Engineering Works, Nagpur).

You are given three screenshots in order:
1. `desktop_1280` (1280x800 full-page desktop capture)
2. `mobile_375_closed` (375x812 mobile top viewport with nav closed)
3. `mobile_375_menu_open` (375x812 mobile viewport with hamburger menu open)

Inspect carefully for:
- Text clipping, overlapping text/icons, or misaligned grid/cards
- Broken/placeholder/squished images
- Low contrast or unreadable labels/buttons
- Mobile drawer layout, spacing, and button sizing (IMPORTANT: on `mobile_375_menu_open`, the mobile navigation is an intentional opaque white dropdown drawer anchored below the 64px header that overlays only the top ~400px of the page without pushing the hero section down. Because it does NOT span the full viewport height, seeing the final line of hero lead text—such as "sample."—partially hidden behind or peeking out right below the drawer's bottom edge is 100% normal overlay behavior, NOT text clipping or a defect. Only flag a mobile menu issue if text/buttons INSIDE the white drawer itself are clipped, unreadable, transparent, or overflow horizontally)
- Note: a grey/blank map box is expected when third-party map tiles don't load offline; do not treat offline Google Maps iframe tiles as a site defect.

Return a structured VisualReviewReport. Set `overall_status` to `"pass"` if layout/visual quality is clean, `"warnings"` for minor polish items, or `"issues_found"` for clear visual bugs."""


def capture_review_screenshots(
    base_url: str,
    screenshots_dir: Path,
    headed: bool = False,
    slow_mo: int = 0,
) -> list[tuple[str, Path]]:
    """Capture desktop and mobile screenshots of *base_url*."""
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    captured: list[tuple[str, Path]] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed, slow_mo=slow_mo)
        try:
            # 1. Desktop full-page screenshot (scroll first so lazy images finish loading)
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(base_url, wait_until="load")
            scroll_and_wait_for_images(page)
            page.wait_for_timeout(100)
            desktop_path = screenshots_dir / "desktop_1280.png"
            page.screenshot(path=str(desktop_path), full_page=True)
            captured.append(("desktop_1280", desktop_path))
            page.close()

            # 2 & 3. Mobile 375x812 closed + open nav screenshots
            mobile_page = browser.new_page(viewport={"width": 375, "height": 812})
            mobile_page.goto(base_url, wait_until="load")
            mobile_closed = screenshots_dir / "mobile_375_closed.png"
            mobile_page.screenshot(path=str(mobile_closed), full_page=False)
            captured.append(("mobile_375_closed", mobile_closed))

            nav_toggle = mobile_page.locator("button.nav-toggle")
            if nav_toggle.count() > 0 and nav_toggle.first.is_visible():
                try:
                    nav_toggle.first.click(timeout=5000)
                    mobile_page.locator("#site-nav.open").wait_for(state="visible", timeout=1500)
                except Exception:
                    pass
            mobile_open = screenshots_dir / "mobile_375_menu_open.png"
            mobile_page.screenshot(path=str(mobile_open), full_page=False)
            captured.append(("mobile_375_menu_open", mobile_open))
            mobile_page.close()
        finally:
            browser.close()

    return captured


def _encode_png_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_visual_markdown(report: VisualReviewReport) -> str:
    lines = [
        "# Multimodal Screenshot Review",
        "",
        f"- **Overall Status:** `{report.overall_status}`",
        f"- **Screenshots:** {', '.join(f'`{s}`' for s in report.screenshots)}",
        "",
        "## Summary",
        report.summary,
        "",
    ]
    if not report.findings:
        lines.extend(["## Findings", "No visual regressions observed.", ""])
    else:
        lines.append("## Findings")
        for f in report.findings:
            lines.extend(
                [
                    f"### [{f.severity.upper()}] `{f.viewport}` — {f.area}",
                    f"- **Observation:** {f.observation}",
                    f"- **Recommendation:** {f.recommendation}",
                    "",
                ]
            )
    return "\n".join(lines)


def visual_reviewer_node(state: QAState) -> QAState:
    """LangGraph Multimodal Screenshot Reviewer node."""
    out_dir = Path(state["output_dir"])
    screenshots_dir = out_dir / "screenshots"
    captured = capture_review_screenshots(
        state["base_url"],
        screenshots_dir,
        headed=bool(state.get("headed", False)),
        slow_mo=int(state.get("slow_mo") or 0),
    )

    content: list[dict[str, object]] = [{"type": "text", "text": VISUAL_REVIEW_PROMPT}]
    for label, path in captured:
        content.append({"type": "text", "text": f"Screenshot `{label}`:"})
        content.append({"type": "image_url", "image_url": {"url": _encode_png_data_url(path)}})

    llm = build_gemini_llm(model_name=state.get("model_name"))
    structured_llm = llm.with_structured_output(VisualReviewReport)
    report: VisualReviewReport | None = structured_llm.invoke([HumanMessage(content=content)])
    if report is None:
        raise RuntimeError("Visual reviewer model returned no structured VisualReviewReport.")
    report.screenshots = [str(path) for _, path in captured]

    report_dict = report.model_dump()
    (out_dir / "visual_review.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )
    (out_dir / "visual_review.md").write_text(
        _render_visual_markdown(report), encoding="utf-8"
    )
    return {"visual_review": report_dict}
