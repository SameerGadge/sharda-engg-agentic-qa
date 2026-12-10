from __future__ import annotations

import json
from pathlib import Path

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import QAState, TestPlan
from agentic_qa.utils import atomic_write_text

PHASE1_COVERAGE_SUMMARY = """
Phase 1 deterministic suite already covers:
1. Title, meta description, canonical URL.
2. Header nav anchor names/hrefs and existence of all #anchor targets.
3. Mobile menu toggle (aria-expanded, .open) and no horizontal overflow at 375px.
4. Enquiry form empty/whitespace/invalid name & phone rejection (#form-error), aria-invalid/aria-describedby attributes, and +91 XXXXX XXXXX WhatsApp URL/message normalization.
5. tel: and wa.me link href/target/rel attributes.
6. First-party image/video/poster loading and zero first-party console/HTTP errors.
"""

PLANNER_SYSTEM_PROMPT = """You are a senior QA Architect designing advisory Playwright test cases for a static business website.

Rules:
- Focus on complementary, high-value checks NOT already duplicated verbatim by Phase 1 (e.g., accessibility semantics/landmarks/alt text/form labels, keyboard navigation & focus visibility, Open Graph metadata, footer dynamic year, all select dropdown options, special-character encoding in WhatsApp form details, tablet viewport 768px overflow, SVG/icon decorative aria-hidden checks, iframe loading/title attributes).
- EXCEPTION FOR OBSERVED DEFECTS: If the provided PageInventory already exposes a concrete anomaly (non-empty `unresolved_hash_anchors`, non-empty `first_party_http_errors` or `first_party_console_errors`, any `img` with `loaded: false`, or any non-brand `img` with `alt: null`), ALWAYS include a targeted test case asserting the healthy expectation so triage surfaces the real bug.
- NEVER generate tests that write to external sites or click external links (tel:, wa.me, Google Maps) without stubbing or inspecting attributes only.
- Keep the plan focused: 4 to 6 concrete, deterministic, high-signal test cases.
- Only reference selectors and IDs actually observed in the provided PageInventory JSON."""


def _render_plan_markdown(plan: TestPlan) -> str:
    lines = [
        "# Phase 2A Advisory Test Plan",
        "",
        f"**Target:** `{plan.target_url}`",
        "",
        "## Summary",
        f"{plan.summary}",
        "",
        f"## Planned Test Cases ({len(plan.cases)})",
        "",
    ]
    for case in plan.cases:
        lines.extend(
            [
                f"### [{case.priority.upper()}] `{case.id}` — {case.title}",
                f"- **Category:** `{case.category}`",
                f"- **Selectors:** {', '.join(f'`{s}`' for s in case.selectors) or 'none'}",
                "- **Steps:**",
                *[f"  1. {step}" for step in case.steps],
                f"- **Expected:** {case.expected_outcome}",
                "",
            ]
        )
    return "\n".join(lines)


def planner_node(state: QAState) -> QAState:
    """LangGraph Planner node: asks Gemini for a structured complementary TestPlan."""
    llm = build_gemini_llm(model_name=state.get("model_name"))
    structured_llm = llm.with_structured_output(TestPlan)

    inventory_json = json.dumps(state["inventory"], indent=2)
    prompt = (
        f"{PLANNER_SYSTEM_PROMPT}\n\n"
        f"{PHASE1_COVERAGE_SUMMARY}\n\n"
        f"PageInventory:\n```json\n{inventory_json}\n```"
    )
    plan: TestPlan | None = structured_llm.invoke(prompt)
    if plan is None:
        raise RuntimeError("Planner model returned no structured TestPlan.")
    plan_dict = plan.model_dump()

    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "test_plan.json", json.dumps(plan_dict, indent=2))
    atomic_write_text(out_dir / "test_plan.md", _render_plan_markdown(plan))
    return {"plan": plan_dict}
