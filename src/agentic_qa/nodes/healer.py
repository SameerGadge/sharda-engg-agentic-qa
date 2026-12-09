from __future__ import annotations

import ast
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from playwright.sync_api import sync_playwright

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import HealProposal, HealResult, QAState
from agentic_qa.nodes.executor import run_sandboxed_pytest


HEALER_SYSTEM_PROMPT = """You are a senior QA Healer fixing selector drift in a failing pytest-playwright test file.

Rules:
1. Inspect the failing test code, pytest failure output, and current live HTML DOM.
2. Identify the exact drifted/broken selector literal (`old_selector`) as written in the failing test file, and the matching live selector (`new_selector`).
3. Preserve the original test's intent and assertions—ONLY fix the drifted selector(s) (never weaken or delete assertions).
4. Leave `updated_code` empty if replacing `old_selector` with `new_selector` fixes the file cleanly; otherwise provide valid Python Playwright code using snake_case `expect(...)` methods."""


def _fetch_live_html_snapshot(
    base_url: str,
    headed: bool = False,
    slow_mo: int = 0,
) -> str:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed, slow_mo=slow_mo)
        try:
            page = browser.new_page()
            page.goto(base_url, wait_until="load")
            html = page.content()
        finally:
            browser.close()
    return html[:32000]


def _repo_relative_path(target_file: Path) -> Path:
    resolved = target_file.resolve()
    cwd = Path.cwd().resolve()
    try:
        return resolved.relative_to(cwd)
    except ValueError:
        return target_file


def _create_draft_pr(rel_target: Path, patch_text: str, pr_body_path: Path, title: str) -> str:
    status_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    if status_proc.stdout.strip():
        raise RuntimeError(
            "Refusing to create Draft PR with uncommitted changes in the working tree."
        )

    orig_branch_proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    orig_ref = orig_branch_proc.stdout.strip()
    if orig_ref == "HEAD":
        orig_ref = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    branch = f"heal/selector-drift-{int(time.time())}"
    subprocess.run(["git", "checkout", "-b", branch], check=True, capture_output=True, text=True)
    try:
        subprocess.run(
            ["git", "apply", "-"],
            input=patch_text,
            text=True,
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "add", rel_target.as_posix()], check=True, capture_output=True, text=True)
        subprocess.run(
            ["git", "commit", "-m", title],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(["git", "push", "-u", "origin", branch], check=True, capture_output=True, text=True)
        proc = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--draft",
                "--title",
                title,
                "--body-file",
                str(pr_body_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()
    finally:
        subprocess.run(["git", "checkout", orig_ref], check=False, capture_output=True, text=True)


def heal_test_file(
    target_file: Path,
    base_url: str,
    output_dir: Path,
    model_name: str | None = None,
    create_draft_pr: bool = False,
    callbacks: list[Any] | None = None,
    stream_output: bool = False,
    headed: bool = False,
    slow_mo: int = 0,
) -> HealResult:
    """Attempt to heal selector drift in *target_file*, verify via sandboxed pytest, and emit patch."""
    healer_dir = output_dir / "healer"
    healer_dir.mkdir(parents=True, exist_ok=True)

    if not target_file.is_file():
        return HealResult(
            attempted=False,
            healed=False,
            verified_passing=False,
            target_file=str(target_file),
            rationale=f"Target test file not found: {target_file}",
        )

    has_sibling_conftest = (target_file.parent / "conftest.py").is_file()
    initial_exec = run_sandboxed_pytest(
        test_file=target_file,
        base_url=base_url,
        output_dir=healer_dir / "before",
        stop_on_first_failure=True,
        use_conftest=has_sibling_conftest,
        stream_output=stream_output,
        headed=headed,
        slow_mo=slow_mo,
    )
    if (
        initial_exec.total > 0
        and initial_exec.exit_code == 0
        and initial_exec.failed == 0
        and initial_exec.errors == 0
    ):
        return HealResult(
            attempted=False,
            healed=False,
            verified_passing=True,
            target_file=str(target_file),
            rationale="Target test file already passes; no healing needed.",
        )

    original_code = target_file.read_text(encoding="utf-8")
    live_html = _fetch_live_html_snapshot(base_url, headed=headed, slow_mo=slow_mo)

    llm = build_gemini_llm(model_name=model_name)
    structured_llm = llm.with_structured_output(HealProposal)
    prompt = (
        f"{HEALER_SYSTEM_PROMPT}\n\n"
        f"Target file: `{target_file}`\n\n"
        f"Failing test code:\n```python\n{original_code}\n```\n\n"
        f"Pytest failures:\n```json\n{json.dumps([f.model_dump() for f in initial_exec.failures], indent=2)}\n```\n\n"
        f"Stdout tail:\n```\n{initial_exec.stdout[-3000:]}\n```\n\n"
        f"Current HTML snapshot:\n```html\n{live_html}\n```"
    )
    invoke_cfg: RunnableConfig | None = {"callbacks": callbacks} if callbacks else None
    proposal: HealProposal = structured_llm.invoke(prompt, config=invoke_cfg)

    if (
        proposal.old_selector
        and proposal.old_selector in original_code
        and proposal.new_selector.strip()
    ):
        candidate_code = original_code.replace(
            proposal.old_selector, proposal.new_selector
        ).rstrip() + "\n"
    elif proposal.updated_code.strip():
        candidate_code = proposal.updated_code.rstrip() + "\n"
    else:
        result = HealResult(
            attempted=True,
            healed=False,
            verified_passing=False,
            target_file=str(target_file),
            old_selector=proposal.old_selector,
            new_selector=proposal.new_selector,
            rationale=(
                "Healer could not locate `old_selector` in target file and returned no `updated_code`."
            ),
        )
        (healer_dir / "heal_summary.json").write_text(
            json.dumps(result.model_dump(), indent=2), encoding="utf-8"
        )
        return result

    try:
        ast.parse(candidate_code)
    except SyntaxError as exc:
        result = HealResult(
            attempted=True,
            healed=False,
            verified_passing=False,
            target_file=str(target_file),
            old_selector=proposal.old_selector,
            new_selector=proposal.new_selector,
            rationale=f"Healer produced invalid Python syntax: {exc}",
        )
        (healer_dir / "heal_summary.json").write_text(
            json.dumps(result.model_dump(), indent=2), encoding="utf-8"
        )
        return result

    with tempfile.TemporaryDirectory(prefix="sharda_heal_") as tmp_heal_dir:
        tmp_heal_path = Path(tmp_heal_dir)
        candidate_path = tmp_heal_path / target_file.name
        candidate_path.write_text(candidate_code, encoding="utf-8")
        if has_sibling_conftest:
            shutil.copy2(target_file.parent / "conftest.py", tmp_heal_path / "conftest.py")

        after_exec = run_sandboxed_pytest(
            test_file=candidate_path,
            base_url=base_url,
            output_dir=healer_dir / "after",
            use_conftest=has_sibling_conftest,
            stream_output=stream_output,
            headed=headed,
            slow_mo=slow_mo,
        )
    verified_passing = (
        after_exec.exit_code == 0
        and after_exec.passed > 0
        and after_exec.failed == 0
        and after_exec.errors == 0
    )

    rel_target = _repo_relative_path(target_file)
    patch_lines = list(
        difflib.unified_diff(
            original_code.splitlines(keepends=True),
            candidate_code.splitlines(keepends=True),
            fromfile=f"a/{rel_target.as_posix()}",
            tofile=f"b/{rel_target.as_posix()}",
        )
    )
    patch_text = "".join(patch_lines)
    patch_path = healer_dir / "heal.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    pr_title = f"fix(qa): heal drifted selector `{proposal.old_selector}` -> `{proposal.new_selector}`"
    pr_body = (
        "### Automated Selector-Drift Heal Proposal (Advisory)\n\n"
        f"- **Target file:** `{rel_target.as_posix()}`\n"
        f"- **Old selector:** `{proposal.old_selector}`\n"
        f"- **New selector:** `{proposal.new_selector}`\n"
        f"- **Verified passing after heal:** `{verified_passing}` "
        f"({after_exec.passed}/{after_exec.total} passed)\n\n"
        f"#### Rationale\n{proposal.rationale}\n\n"
        f"#### Patch\n```diff\n{patch_text}\n```\n"
    )
    pr_body_path = healer_dir / "heal_pr_body.md"
    pr_body_path.write_text(pr_body, encoding="utf-8")

    draft_pr_url: str | None = None
    if create_draft_pr and verified_passing and patch_text.strip():
        draft_pr_url = _create_draft_pr(rel_target, patch_text, pr_body_path, pr_title)

    result = HealResult(
        attempted=True,
        healed=bool(patch_text.strip()),
        verified_passing=verified_passing,
        target_file=str(target_file),
        old_selector=proposal.old_selector,
        new_selector=proposal.new_selector,
        rationale=proposal.rationale,
        patch_path=str(patch_path),
        pr_body_path=str(pr_body_path),
        draft_pr_url=draft_pr_url,
    )
    (healer_dir / "heal_summary.json").write_text(
        json.dumps(result.model_dump(), indent=2), encoding="utf-8"
    )
    return result


def healer_node(state: QAState) -> QAState:
    """LangGraph Healer node: repairs selector drift when requested or detected."""
    heal_file = state.get("heal_file")
    out_dir = Path(state["output_dir"])

    if not heal_file:
        triage = state.get("triage") or {}
        has_drift = any(
            f.get("classification") == "selector_drift"
            for f in triage.get("findings", [])
        )
        if has_drift and state.get("generated_test_path"):
            heal_file = state["generated_test_path"]

    if not heal_file:
        result = HealResult(
            attempted=False,
            healed=False,
            verified_passing=False,
            target_file="",
            rationale="No selector_drift detected and no --heal-file provided.",
        )
        healer_dir = out_dir / "healer"
        healer_dir.mkdir(parents=True, exist_ok=True)
        result_dict = result.model_dump()
        (healer_dir / "heal_summary.json").write_text(
            json.dumps(result_dict, indent=2), encoding="utf-8"
        )
        return {"heal_result": result_dict}

    result = heal_test_file(
        target_file=Path(heal_file),
        base_url=state["base_url"],
        output_dir=out_dir,
        model_name=state.get("model_name"),
        create_draft_pr=bool(state.get("create_draft_pr", False)),
        stream_output=bool(state.get("stream_output", False)),
        headed=bool(state.get("headed", False)),
        slow_mo=int(state.get("slow_mo") or 0),
    )
    return {"heal_result": result.model_dump()}
