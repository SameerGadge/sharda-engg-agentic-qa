from __future__ import annotations

import json
from pathlib import Path

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import QAState, TriageReport
from agentic_qa.utils import atomic_write_text

TRIAGER_SYSTEM_PROMPT = """You are a senior QA Triage Engineer analyzing advisory Playwright test execution results.

Rules:
- Classify each failure accurately into one of:
  - `real_bug`: verified defect in the target site's HTML/CSS/JS/assets.
  - `test_flaky_or_broken_script`: mistake in the LLM-generated test code (wrong assertion, missing wait, wrong selector assumption, calling DOM `form.submit()` which bypasses JS listeners, expecting JS `encodeURIComponent()` to percent-encode unreserved `-_.!~*'()` characters such as `!`, `(`, `)`, requiring `label[for=...]`/`aria-label` while ignoring valid HTML5 wrapping `<label><input></label>` elements, requiring `aria-hidden` directly on `<svg>` when its parent `.card-icon` has `aria-hidden="true"` or on decorative `<img alt="">` like `favicon.svg`, or calling `.all_inner_texts()` directly on `<select>` instead of `<select> option`).
  - `selector_drift`: selector no longer matches an existing site element.
  - `environment_or_third_party`: transient network/browser/third-party noise.
- If all tests passed (failed == 0 and errors == 0 and exit_code == 0), set `overall_status = "healthy"`, `findings = []`, `should_open_issue = False`, and provide a concise summary.
- Only set `should_open_issue = True` when there is at least one `real_bug` or `selector_drift` finding. Never open an issue solely for `test_flaky_or_broken_script` or `test_generation_error`.
- Do NOT fabricate failures or unverified file paths."""


def triager_node(state: QAState) -> QAState:
    """LangGraph Triager node: analyzes ExecutionResult and produces TriageReport."""
    llm = build_gemini_llm(model_name=state.get("model_name"))
    structured_llm = llm.with_structured_output(TriageReport)

    prompt = (
        f"{TRIAGER_SYSTEM_PROMPT}\n\n"
        f"TestPlan:\n```json\n{json.dumps(state['plan'], indent=2)}\n```\n\n"
        f"ExecutionResult:\n```json\n{json.dumps(state['execution'], indent=2)}\n```\n\n"
        f"Generated Test Code:\n```python\n{state['generated_test_code']}\n```"
    )
    report: TriageReport | None = structured_llm.invoke(prompt)
    if report is None:
        raise RuntimeError("Triager model returned no structured TriageReport.")
    exec_state = state["execution"]
    failure_names = {
        str(f.get("test_name") or "")
        for f in (exec_state.get("failures") or [])
        if isinstance(f, dict)
    }
    if (
        exec_state.get("exit_code") == 0
        and exec_state.get("failed", 0) == 0
        and exec_state.get("errors", 0) == 0
        and exec_state.get("passed", 0) > 0
    ):
        report.overall_status = "healthy"
        report.findings = []
        report.should_open_issue = False
    elif failure_names and failure_names.issubset(
        {"security_policy", "execution_timeout", "pytest_crash", "junit_parse_error"}
    ):
        report.overall_status = "test_generation_error"
        report.should_open_issue = False
        for finding in report.findings:
            if finding.classification in {"real_bug", "selector_drift"}:
                finding.classification = "test_flaky_or_broken_script"
    else:
        has_actionable = any(
            f.classification in {"real_bug", "selector_drift"} for f in report.findings
        )
        if not has_actionable:
            report.should_open_issue = False
            report.overall_status = "test_generation_error"
        elif report.overall_status != "issues_found":
            report.overall_status = "issues_found"

    report_dict = report.model_dump()

    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_dir / "triage.json", json.dumps(report_dict, indent=2))
    return {"triage": report_dict}
