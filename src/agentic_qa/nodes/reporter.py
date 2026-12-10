from __future__ import annotations

import json
from pathlib import Path
import subprocess

from agentic_qa.models import ExecutionResult, QAState, TestPlan, TriageReport
from agentic_qa.utils import atomic_write_text


def render_report_markdown(
    base_url: str,
    plan: TestPlan,
    execution: ExecutionResult,
    triage: TriageReport,
) -> str:
    lines = [
        "# Phase 2A Advisory QA Report",
        "",
        f"- **Target:** `{base_url}`",
        f"- **Overall Status:** `{triage.overall_status}`",
        f"- **Execution:** {execution.passed}/{execution.total} passed "
        f"(failed={execution.failed}, errors={execution.errors}, skipped={execution.skipped}, "
        f"duration={execution.duration_seconds}s)",
        f"- **Generated Test File:** `{execution.test_file_path}`",
        "",
        "## Triage Summary",
        triage.summary,
        "",
        "## Planned Cases",
        *[f"- `{c.id}` ({c.priority}, `{c.category}`): {c.title}" for c in plan.cases],
        "",
    ]

    if triage.findings:
        lines.append("## Findings")
        for finding in triage.findings:
            lines.extend(
                [
                    f"### `{finding.test_name}` — `{finding.classification}` ({finding.severity})",
                    f"- **Root cause:** {finding.root_cause}",
                    f"- **Suggested fix:** {finding.suggested_fix}",
                    "",
                ]
            )
    else:
        lines.extend(["## Findings", "No defects or failures reported.", ""])

    return "\n".join(lines)


def render_issue_draft(
    base_url: str,
    execution: ExecutionResult,
    triage: TriageReport,
) -> tuple[str, str]:
    raw_title = (
        triage.recommended_issue_title.strip()
        or f"[Advisory QA] {triage.overall_status}: {execution.passed}/{execution.total} passed"
    )
    title = " ".join(raw_title.splitlines()).strip()
    body = triage.recommended_issue_body.strip()
    if not body:
        body = (
            f"### Phase 2A Advisory QA Summary\n"
            f"- **Target:** `{base_url}`\n"
            f"- **Status:** `{triage.overall_status}`\n"
            f"- **Results:** {execution.passed}/{execution.total} passed "
            f"(failed={execution.failed}, errors={execution.errors})\n\n"
            f"{triage.summary}\n"
        )
    return title, body


def _publish_github_issue(title: str, body_path: Path) -> str:
    proc = subprocess.run(
        [
            "gh",
            "issue",
            "create",
            "--title",
            title,
            "--body-file",
            str(body_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return proc.stdout.strip()


def reporter_node(state: QAState) -> QAState:
    """LangGraph Reporter node: writes markdown/JSON reports and optional GitHub issue."""
    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = TestPlan(**state["plan"])
    execution = ExecutionResult(**state["execution"])
    triage = TriageReport(**state["triage"])

    report_md = render_report_markdown(state["base_url"], plan, execution, triage)
    report_path = out_dir / "report.md"
    atomic_write_text(report_path, report_md)

    issue_title, issue_body = render_issue_draft(state["base_url"], execution, triage)
    issue_draft_path = out_dir / "issue_draft.md"
    atomic_write_text(issue_draft_path, f"{issue_body.rstrip()}\n")

    summary = {
        "base_url": state["base_url"],
        "overall_status": triage.overall_status,
        "should_open_issue": triage.should_open_issue,
        "issue_title": issue_title,
        "issue_url": None,
        "total": execution.total,
        "passed": execution.passed,
        "failed": execution.failed,
        "errors": execution.errors,
        "duration_seconds": execution.duration_seconds,
    }
    # Persist summary.json before external `gh` publication so dashboard artifacts exist even if `gh` fails.
    atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2))

    issue_url: str | None = None
    if state.get("publish_issue") and triage.should_open_issue:
        issue_url = _publish_github_issue(issue_title, issue_draft_path)
        summary["issue_url"] = issue_url
        atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2))

    return {
        "report_path": str(report_path),
        "issue_draft_path": str(issue_draft_path),
        "issue_url": issue_url,
    }
