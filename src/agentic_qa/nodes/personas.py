from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import PersonaResult, PersonasReport, QAState
from agentic_qa.utils import record_first_party_console_error


PERSONA_CONFIGS = [
    {
        "persona_id": "walkin_customer",
        "persona_name": "Walk-in Two-Wheeler / Cash-and-Carry Customer",
        "viewport": {"width": 375, "height": 812},
        "nav_target": "#auto",
        "work_type": "Cash and carry job",
        "service": "Lathe work",
        "details": "Single Hero Splendor crank pin truing / bush job",
    },
    {
        "persona_id": "project_buyer",
        "persona_name": "Industrial OEM / Batch Project Buyer",
        "viewport": {"width": 1280, "height": 800},
        "nav_target": "#work-types",
        "work_type": "Project work",
        "service": "Surface grinding",
        "details": "Batch of 50 EN24 die plates, +-0.02mm flatness",
    },
]


def _simulate_persona_journey(
    base_url: str,
    cfg: dict,
    headed: bool = False,
    slow_mo: int = 0,
) -> dict:
    """Execute a read-only browser journey for a persona (window.open stubbed)."""
    console_errors: list[str] = []
    vp = cfg["viewport"]

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed, slow_mo=slow_mo)
        try:
            page = browser.new_page(viewport=vp)
            page.add_init_script(
                """
                window.__openedWindows = [];
                window.open = function(url, target, features) {
                    window.__openedWindows.push({ url, target, features });
                    return null;
                };
                """
            )
            page.on(
                "console",
                lambda msg: record_first_party_console_error(msg, base_url, console_errors),
            )
            page.on(
                "pageerror",
                lambda err: console_errors.append(f"Uncaught pageerror: {err}"),
            )

            page.goto(base_url, wait_until="load")

            # On mobile, verify hamburger menu opens to reach section
            if vp["width"] <= 820:
                page.locator("button.nav-toggle").click()
                page.locator(f'#site-nav a[href="{cfg["nav_target"]}"]').click()
            else:
                page.locator(f'#site-nav a[href="{cfg["nav_target"]}"]').click()

            section_visible = page.locator(cfg["nav_target"]).is_visible()
            section_text = page.locator(cfg["nav_target"]).inner_text()[:800]

            # Jump to #contact and test enquiry form with window.open stubbed
            form = page.locator("#enquiry-form")
            form.scroll_into_view_if_needed()
            form.locator('input[name="name"]').fill("Persona Check")
            form.locator('input[name="phone"]').fill("9876543210")
            form.locator('select[name="type"]').select_option(label=cfg["work_type"])
            form.locator('select[name="service"]').select_option(label=cfg["service"])
            form.locator('textarea[name="details"]').fill(cfg["details"])
            form.locator('button[type="submit"]').click()

            opened = page.evaluate("() => window.__openedWindows || []")
            contact_text = page.locator("#contact").inner_text()[:700]
            footer_text = page.locator("footer.site-footer").inner_text()[:300]
        finally:
            browser.close()

    return {
        "persona_id": cfg["persona_id"],
        "persona_name": cfg["persona_name"],
        "viewport": f"{vp['width']}x{vp['height']}",
        "section_visible": section_visible,
        "section_excerpt": section_text,
        "contact_excerpt": contact_text,
        "footer_excerpt": footer_text,
        "whatsapp_stub_captured": len(opened) == 1,
        "console_errors": console_errors,
    }


def _render_personas_markdown(report: PersonasReport) -> str:
    lines = [
        "# Persona Simulation Report",
        "",
        "## Summary",
        report.summary,
        "",
    ]
    for r in report.results:
        lines.extend(
            [
                f"## {r.persona_name} (`{r.persona_id}`, `{r.viewport}`)",
                f"- **Goal completed:** `{r.goal_completed}`",
                f"- **Clarity score:** `{r.clarity_score}/5`",
                f"- **Friction points:** {', '.join(r.friction_points) or 'None'}",
                f"- **Positives:** {', '.join(r.positive_observations) or 'None'}",
                f"- **Suggestions:** {', '.join(r.suggestions) or 'None'}",
                "",
            ]
        )
    return "\n".join(lines)


def personas_node(state: QAState) -> QAState:
    """LangGraph optional Personas node: runs simulated customer journeys and scores UX."""
    headed = bool(state.get("headed", False))
    slow_mo = int(state.get("slow_mo") or 0)
    results: list[PersonaResult] = []
    for cfg in PERSONA_CONFIGS:
        obs = _simulate_persona_journey(
            state["base_url"],
            cfg,
            headed=headed,
            slow_mo=slow_mo,
        )
        llm = build_gemini_llm(model_name=state.get("model_name"))
        structured_llm = llm.with_structured_output(PersonaResult)
        prompt = (
            "Evaluate this simulated customer journey on Sharda Engineering Works' website.\n"
            "Return a structured PersonaResult grounded strictly in the observed data.\n\n"
            f"Observation JSON:\n```json\n{json.dumps(obs, indent=2)}\n```"
        )
        res: PersonaResult | None = structured_llm.invoke(prompt)
        if res is None:
            raise RuntimeError(f"Personas model returned no structured PersonaResult for {cfg['persona_id']}.")
        res.persona_id = obs["persona_id"]
        res.persona_name = obs["persona_name"]
        res.viewport = obs["viewport"]
        res.console_errors = obs["console_errors"]
        if not obs["whatsapp_stub_captured"]:
            res.goal_completed = False
        results.append(res)

    summary = (
        f"Evaluated {len(results)} personas; "
        f"{sum(1 for r in results if r.goal_completed)}/{len(results)} completed core enquiry goal."
    )
    report = PersonasReport(summary=summary, results=results)
    report_dict = report.model_dump()

    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "personas_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )
    (out_dir / "personas_report.md").write_text(
        _render_personas_markdown(report), encoding="utf-8"
    )
    return {"personas_report": report_dict}
