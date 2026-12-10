from __future__ import annotations

import json
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from agentic_qa.models import QAState
from agentic_qa.nodes import (
    a11y_node,
    healer_node,
    personas_node,
    visual_reviewer_node,
)
from agentic_qa.utils import atomic_write_text


def _route_after_visual(state: QAState) -> str:
    if state.get("run_personas"):
        return "personas"
    return "healer"


def phase2b_reporter_node(state: QAState) -> QAState:
    """Compile Phase 2B outputs into phase2b_report.md and phase2b_summary.json."""
    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    a11y = state.get("a11y_report") or {}
    visual = state.get("visual_review") or {}
    personas = state.get("personas_report") or {}
    heal = state.get("heal_result") or {}

    lines = [
        "# Phase 2B Advisory Extensions Report",
        "",
        f"- **Target:** `{state['base_url']}`",
        f"- **axe-core Violations (`iframes: false`):** `{a11y.get('violations_count', 'n/a')}`",
        f"- **Multimodal Visual Review:** `{visual.get('overall_status', 'n/a')}`",
    ]
    if personas:
        lines.append(f"- **Personas:** {personas.get('summary', 'completed')}")
    if heal.get("attempted"):
        lines.append(
            f"- **Healer:** `healed={heal.get('healed')}`, "
            f"`verified_passing={heal.get('verified_passing')}`, "
            f"`{heal.get('old_selector')}` -> `{heal.get('new_selector')}`"
        )
    else:
        lines.append(f"- **Healer:** skipped ({heal.get('rationale', 'not requested')})")

    lines.extend(
        [
            "",
            "## Artifacts",
            "- `a11y_report.md` / `a11y_report.json`",
            "- `visual_review.md` / `visual_review.json` + `screenshots/`",
        ]
    )
    if personas:
        lines.append("- `personas_report.md` / `personas_report.json`")
    if heal.get("patch_path"):
        lines.append(f"- `{heal['patch_path']}` / `{heal['pr_body_path']}`")

    report_path = out_dir / "phase2b_report.md"
    atomic_write_text(report_path, "\n".join(lines) + "\n")

    summary = {
        "base_url": state["base_url"],
        "a11y_violations_count": a11y.get("violations_count"),
        "visual_status": visual.get("overall_status"),
        "personas_ran": bool(personas),
        "heal_attempted": bool(heal.get("attempted")),
        "heal_verified_passing": bool(heal.get("verified_passing")),
        "heal_patch_path": heal.get("patch_path"),
    }
    atomic_write_text(out_dir / "phase2b_summary.json", json.dumps(summary, indent=2))
    return {"phase2b_report_path": str(report_path)}


def build_phase2b_graph():
    """Compile Phase 2B extensions graph:
    a11y -> visual_reviewer -> (optional personas) -> healer -> phase2b_reporter.
    """
    graph = StateGraph(QAState)
    graph.add_node("a11y", a11y_node)
    graph.add_node("visual_reviewer", visual_reviewer_node)
    graph.add_node("personas", personas_node)
    graph.add_node("healer", healer_node)
    graph.add_node("phase2b_reporter", phase2b_reporter_node)

    graph.add_edge(START, "a11y")
    graph.add_edge("a11y", "visual_reviewer")
    graph.add_conditional_edges(
        "visual_reviewer",
        _route_after_visual,
        {"personas": "personas", "healer": "healer"},
    )
    graph.add_edge("personas", "healer")
    graph.add_edge("healer", "phase2b_reporter")
    graph.add_edge("phase2b_reporter", END)

    return graph.compile()
