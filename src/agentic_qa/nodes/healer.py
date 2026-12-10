from __future__ import annotations

import ast
from collections import Counter
import difflib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import tokenize
from typing import Any

from langchain_core.runnables import RunnableConfig
from playwright.sync_api import sync_playwright

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import HealProposal, HealResult, QAState
from agentic_qa.nodes.executor import run_sandboxed_pytest
from agentic_qa.nodes.writer import _strip_code_fences
from agentic_qa.utils import (
    ALLOWED_GENERATED_IMPORTS,
    atomic_write_text,
    find_unsafe_python_issues,
)


HEALER_SYSTEM_PROMPT = """You are a senior QA Healer fixing selector drift in a failing pytest-playwright test file.

Rules:
1. Inspect the failing test code, pytest failure output, and current live HTML DOM.
2. Identify the exact drifted/broken selector literal (`old_selector`) as written in the failing test file, and the matching live selector (`new_selector`).
3. Preserve the original test's intent and assertions—ONLY fix the drifted selector(s) (never weaken or delete assertions).
4. Leave `updated_code` empty if replacing `old_selector` with `new_selector` fixes the file cleanly; otherwise provide valid Python Playwright code using snake_case `expect(...)` methods."""


_SKIP_DECORATOR_NAMES = frozenset({"skip", "skipif", "xfail"})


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


def _git_repo_root(start_dir: Path | None = None) -> Path | None:
    """Return the resolved git repository root, or None if not inside a git repo."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(start_dir) if start_dir is not None else None,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    root = proc.stdout.strip()
    return Path(root).resolve() if root else None


def _repo_relative_path(target_file: Path, repo_root: Path | None = None) -> Path:
    """Return *target_file* relative to the git repo root, or its resolved absolute path if outside."""
    resolved = target_file.resolve()
    root = repo_root.resolve() if repo_root is not None else (_git_repo_root() or Path.cwd().resolve())
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return resolved
    if ".." in rel.parts:
        return resolved
    return rel


def _build_git_unified_diff(
    original_code: str,
    candidate_code: str,
    *,
    rel_target: Path,
) -> str:
    """Build a unified diff valid for `git apply`, including EOF no-newline markers when needed."""
    from_lines = original_code.splitlines(keepends=True)
    to_lines = candidate_code.splitlines(keepends=True)
    raw_diff = list(
        difflib.unified_diff(
            from_lines,
            to_lines,
            fromfile=f"a/{rel_target.as_posix()}",
            tofile=f"b/{rel_target.as_posix()}",
        )
    )
    fixed: list[str] = []
    for line in raw_diff:
        if line.endswith("\n"):
            fixed.append(line)
        else:
            fixed.append(line + "\n\\ No newline at end of file\n")
    return "".join(fixed)


def _write_heal_summary(healer_dir: Path, result: HealResult) -> HealResult:
    atomic_write_text(
        healer_dir / "heal_summary.json",
        json.dumps(result.model_dump(), indent=2),
    )
    return result


def _replace_selector_in_strings(code: str, old_selector: str, new_selector: str) -> tuple[str, int]:
    """Replace *old_selector* with *new_selector* strictly inside Python string tokens."""
    if not old_selector or not new_selector:
        return code, 0
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError:
        return code, 0

    fstring_middle_type = getattr(tokenize, "FSTRING_MIDDLE", None)
    fstring_start_type = getattr(tokenize, "FSTRING_START", None)
    fstring_end_type = getattr(tokenize, "FSTRING_END", None)

    edits: list[tuple[tokenize.TokenInfo, str]] = []
    fstring_quote_stack: list[tuple[str, bool]] = []

    for tok in tokens:
        if fstring_start_type is not None and tok.type == fstring_start_type:
            prefix = tok.string[: len(tok.string) - len(tok.string.lstrip("fFrRbBuU"))]
            quote = tok.string[len(prefix) :]
            fstring_quote_stack.append((quote, "r" in prefix.lower()))
            continue
        if fstring_end_type is not None and tok.type == fstring_end_type:
            if fstring_quote_stack:
                fstring_quote_stack.pop()
            continue

        if tok.type == tokenize.STRING:
            try:
                lit_val = ast.literal_eval(tok.string)
            except Exception:
                continue
            if not isinstance(lit_val, str) or old_selector not in lit_val:
                continue
            updated_val = lit_val.replace(old_selector, new_selector)
            # Preserve original quote style when direct text replacement round-trips cleanly.
            direct = tok.string.replace(old_selector, new_selector)
            try:
                if ast.literal_eval(direct) == updated_val:
                    edits.append((tok, direct))
                    continue
            except Exception:
                pass
            edits.append((tok, repr(updated_val)))
        elif (
            fstring_middle_type is not None
            and tok.type == fstring_middle_type
            and old_selector in tok.string
        ):
            safe_new = new_selector.replace("{", "{{").replace("}", "}}")
            quote, is_raw = fstring_quote_stack[-1] if fstring_quote_stack else ("", False)
            if is_raw:
                if (quote and quote in safe_new) or (
                    len(quote) == 3 and safe_new.endswith(quote[0])
                ):
                    continue
            else:
                safe_new = (
                    safe_new.replace("\\", "\\\\")
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                )
                if quote:
                    if len(quote) == 1:
                        safe_new = safe_new.replace(quote, f"\\{quote}")
                    else:
                        safe_new = safe_new.replace(quote, f"\\{quote[0]}" + quote[1:])
                        if safe_new.endswith(quote[0]):
                            safe_new = safe_new[:-1] + f"\\{quote[0]}"
            edits.append((tok, tok.string.replace(old_selector, safe_new)))

    if not edits:
        return code, 0

    line_offsets: list[int] = [0]
    for line in code.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line))

    replacements = [
        (
            line_offsets[tok.start[0] - 1] + tok.start[1],
            line_offsets[tok.end[0] - 1] + tok.end[1],
            repl,
        )
        for tok, repl in sorted(edits, key=lambda item: item[0].start)
    ]
    parts: list[str] = []
    cursor = 0
    for start, end, repl in replacements:
        parts.append(code[cursor:start])
        parts.append(repl)
        cursor = end
    parts.append(code[cursor:])
    candidate = "".join(parts)
    try:
        ast.parse(candidate)
    except SyntaxError:
        return code, 0
    return candidate, len(edits)


def _collect_imported_modules(tree: ast.AST) -> frozenset[str]:
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module)
    return frozenset(mods)


def _count_meaningful_assertions(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    count = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            # Ignore trivial tautological `assert True` / `assert 1`
            if isinstance(node.test, ast.Constant) and bool(node.test.value):
                continue
            count += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id == "expect" or node.func.id.startswith(("_assert", "assert_")):
                    count += 1
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in {"raises", "assert_clean"} or node.func.attr.startswith(
                    ("assert_", "assert")
                ):
                    count += 1
    return count


def _count_skip_markers(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    count = 0
    for dec in fn.decorator_list:
        for sub in ast.walk(dec):
            if isinstance(sub, ast.Attribute) and sub.attr in _SKIP_DECORATOR_NAMES:
                count += 1
            elif isinstance(sub, ast.Name) and sub.id in _SKIP_DECORATOR_NAMES:
                count += 1
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in {"skip", "xfail"}:
                count += 1
            elif isinstance(sub.func, ast.Name) and sub.func.id in {"skip", "xfail"}:
                count += 1
    return count


def _count_module_pytestmark_skips(tree: ast.Module) -> int:
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Attribute) and sub.attr in _SKIP_DECORATOR_NAMES:
                    count += 1
                elif isinstance(sub, ast.Name) and sub.id in _SKIP_DECORATOR_NAMES:
                    count += 1
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "pytestmark"
            and node.value is not None
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Attribute) and sub.attr in _SKIP_DECORATOR_NAMES:
                    count += 1
                elif isinstance(sub, ast.Name) and sub.id in _SKIP_DECORATOR_NAMES:
                    count += 1
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for dec in node.decorator_list:
                for sub in ast.walk(dec):
                    if isinstance(sub, ast.Attribute) and sub.attr in _SKIP_DECORATOR_NAMES:
                        count += 1
                    elif isinstance(sub, ast.Name) and sub.id in _SKIP_DECORATOR_NAMES:
                        count += 1
    return count


def _collect_test_functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            found[node.name] = node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test_"):
                    found[f"{node.name}.{member.name}"] = member
    return found


def _validate_healed_code_integrity(original_code: str, candidate_code: str) -> list[str]:
    """Ensure healed code preserves all original tests/assertions and adds no unsafe primitives."""
    try:
        cand_tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return [f"Healer produced invalid Python syntax: {exc}"]

    orig_tree: ast.Module | None
    try:
        orig_tree = ast.parse(original_code)
    except SyntaxError:
        orig_tree = None

    issues: list[str] = []

    orig_imports = _collect_imported_modules(orig_tree) if orig_tree is not None else frozenset()
    # Only pass non-generated/project modules as extra_allowed_imports so ALLOWED_STDLIB_IMPORT_SYMBOLS
    # remains strictly enforced for stdlib/pytest/playwright modules.
    extra_allowed = orig_imports - ALLOWED_GENERATED_IMPORTS

    def _strip_lineno(msg: str) -> str:
        return re.sub(r"^Line \d+: ", "", msg)

    orig_unsafe = (
        Counter(
            _strip_lineno(msg)
            for msg in find_unsafe_python_issues(original_code, extra_allowed_imports=extra_allowed)
        )
        if orig_tree is not None
        else Counter()
    )
    cand_unsafe_counts: Counter[str] = Counter()
    for item in find_unsafe_python_issues(candidate_code, extra_allowed_imports=extra_allowed):
        key = _strip_lineno(item)
        cand_unsafe_counts[key] += 1
        if cand_unsafe_counts[key] > orig_unsafe[key]:
            issues.append(f"Unsafe change rejected: {item}")

    if orig_tree is None:
        return issues

    if _count_module_pytestmark_skips(cand_tree) > _count_module_pytestmark_skips(orig_tree):
        issues.append("Healer added module-level pytestmark skip/xfail marker.")

    orig_tests = _collect_test_functions(orig_tree)
    cand_tests = _collect_test_functions(cand_tree)

    for test_name, orig_fn in orig_tests.items():
        if test_name not in cand_tests:
            issues.append(f"Healer removed original test function `{test_name}`.")
            continue
        cand_fn = cand_tests[test_name]
        orig_asserts = _count_meaningful_assertions(orig_fn)
        cand_asserts = _count_meaningful_assertions(cand_fn)
        if cand_asserts < orig_asserts:
            issues.append(
                f"Healer weakened assertions in `{test_name}` ({cand_asserts} < {orig_asserts})."
            )
        if _count_skip_markers(cand_fn) > _count_skip_markers(orig_fn):
            issues.append(f"Healer added skip/xfail marker to `{test_name}`.")

    return issues


def _create_draft_pr(
    rel_target: Path,
    patch_text: str,
    pr_body_path: Path,
    title: str,
    *,
    repo_root: Path | None = None,
) -> str:
    if rel_target.is_absolute() or ".." in rel_target.parts:
        raise RuntimeError(
            f"Refusing to create Draft PR for file outside repository root: {rel_target}"
        )

    git_root = repo_root.resolve() if repo_root is not None else _git_repo_root()
    git_cwd = str(git_root) if git_root is not None else None

    clean_title = " ".join(str(title).splitlines()).strip()
    if not clean_title:
        clean_title = "fix(qa): heal drifted selector"

    status_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=git_cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if status_proc.stdout.strip():
        raise RuntimeError(
            "Refusing to create Draft PR with uncommitted changes in the working tree."
        )

    orig_branch_proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=git_cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    orig_ref = orig_branch_proc.stdout.strip()
    if orig_ref == "HEAD":
        orig_ref = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=git_cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()

    branch = f"heal/selector-drift-{int(time.time())}-{os.getpid()}"
    subprocess.run(
        ["git", "checkout", "-b", branch],
        cwd=git_cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    committed = False
    pushed = False
    try:
        subprocess.run(
            ["git", "apply", "-"],
            cwd=git_cwd,
            input=patch_text,
            text=True,
            check=True,
            capture_output=True,
            timeout=30,
        )
        subprocess.run(
            ["git", "add", "--", rel_target.as_posix()],
            cwd=git_cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        subprocess.run(
            ["git", "commit", "-m", clean_title],
            cwd=git_cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        committed = True
        subprocess.run(
            ["git", "push", "-u", "origin", branch],
            cwd=git_cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        pushed = True
        proc = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--draft",
                "--title",
                clean_title,
                "--body-file",
                str(pr_body_path.resolve()),
            ],
            cwd=git_cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.stdout.strip()
    except Exception:
        if not committed:
            subprocess.run(
                ["git", "reset", "--hard", "HEAD"],
                cwd=git_cwd,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        raise
    finally:
        subprocess.run(
            ["git", "checkout", orig_ref],
            cwd=git_cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if not pushed:
            subprocess.run(
                ["git", "branch", "-D", branch],
                cwd=git_cwd,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )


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
    pytest_cwd: Path | None = None,
    fast_timeout_ms: int | None = None,
) -> HealResult:
    """Attempt to heal selector drift in *target_file*, verify via sandboxed pytest, and emit patch."""
    healer_dir = output_dir / "healer"
    healer_dir.mkdir(parents=True, exist_ok=True)

    if not target_file.is_file():
        return _write_heal_summary(
            healer_dir,
            HealResult(
                attempted=False,
                healed=False,
                verified_passing=False,
                target_file=str(target_file),
                rationale=f"Target test file not found: {target_file}",
            ),
        )

    has_sibling_conftest = (target_file.parent / "conftest.py").is_file()
    heal_env = {"QA_FAST_TIMEOUT_MS": str(fast_timeout_ms)} if fast_timeout_ms else None
    initial_exec = run_sandboxed_pytest(
        test_file=target_file,
        base_url=base_url,
        output_dir=healer_dir / "before",
        stop_on_first_failure=True,
        use_conftest=has_sibling_conftest,
        stream_output=stream_output,
        headed=headed,
        slow_mo=slow_mo,
        enforce_ast_safety=False,
        cwd=pytest_cwd,
        extra_env=heal_env,
    )
    if (
        initial_exec.total > 0
        and initial_exec.exit_code == 0
        and initial_exec.failed == 0
        and initial_exec.errors == 0
    ):
        return _write_heal_summary(
            healer_dir,
            HealResult(
                attempted=False,
                healed=False,
                verified_passing=True,
                target_file=str(target_file),
                rationale="Target test file already passes; no healing needed.",
            ),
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
    proposal: HealProposal | None = structured_llm.invoke(prompt, config=invoke_cfg)
    if proposal is None:
        return _write_heal_summary(
            healer_dir,
            HealResult(
                attempted=True,
                healed=False,
                verified_passing=False,
                target_file=str(target_file),
                rationale="Healer model returned no structured HealProposal.",
            ),
        )

    candidate_code = ""
    if proposal.old_selector and proposal.new_selector.strip():
        replaced, rep_count = _replace_selector_in_strings(
            original_code, proposal.old_selector, proposal.new_selector
        )
        if rep_count > 0:
            candidate_code = replaced.rstrip() + "\n"

    if not candidate_code and proposal.updated_code.strip():
        candidate_code = _strip_code_fences(proposal.updated_code).rstrip() + "\n"

    if not candidate_code:
        return _write_heal_summary(
            healer_dir,
            HealResult(
                attempted=True,
                healed=False,
                verified_passing=False,
                target_file=str(target_file),
                old_selector=proposal.old_selector,
                new_selector=proposal.new_selector,
                rationale=(
                    "Healer could not locate `old_selector` in string literals of target file "
                    "and returned no `updated_code`."
                ),
            ),
        )

    integrity_issues = _validate_healed_code_integrity(original_code, candidate_code)
    if integrity_issues:
        return _write_heal_summary(
            healer_dir,
            HealResult(
                attempted=True,
                healed=False,
                verified_passing=False,
                target_file=str(target_file),
                old_selector=proposal.old_selector,
                new_selector=proposal.new_selector,
                rationale="Healer rejected candidate patch: " + "; ".join(integrity_issues),
            ),
        )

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
            enforce_ast_safety=False,
            cwd=pytest_cwd,
            extra_env=heal_env,
        )
    verified_passing = (
        after_exec.exit_code == 0
        and after_exec.passed > 0
        and after_exec.failed == 0
        and after_exec.errors == 0
        and after_exec.skipped == 0
    )

    git_root = _git_repo_root(start_dir=target_file.resolve().parent)
    rel_target = _repo_relative_path(target_file, repo_root=git_root)
    patch_text = _build_git_unified_diff(original_code, candidate_code, rel_target=rel_target)
    patch_path = healer_dir / "heal.patch"
    atomic_write_text(patch_path, patch_text)

    clean_old = " ".join(proposal.old_selector.splitlines()).strip()
    clean_new = " ".join(proposal.new_selector.splitlines()).strip()
    pr_title = f"fix(qa): heal drifted selector `{clean_old}` -> `{clean_new}`"
    pr_body = (
        "### Automated Selector-Drift Heal Proposal (Advisory)\n\n"
        f"- **Target file:** `{rel_target.as_posix()}`\n"
        f"- **Old selector:** `{clean_old}`\n"
        f"- **New selector:** `{clean_new}`\n"
        f"- **Verified passing after heal:** `{verified_passing}` "
        f"({after_exec.passed}/{after_exec.total} passed)\n\n"
        f"#### Rationale\n{proposal.rationale}\n\n"
        f"#### Patch\n```diff\n{patch_text}\n```\n"
    )
    pr_body_path = healer_dir / "heal_pr_body.md"
    atomic_write_text(pr_body_path, pr_body)

    result = _write_heal_summary(
        healer_dir,
        HealResult(
            attempted=True,
            healed=bool(patch_text.strip()),
            verified_passing=verified_passing,
            target_file=str(target_file),
            old_selector=proposal.old_selector,
            new_selector=proposal.new_selector,
            rationale=proposal.rationale,
            patch_path=str(patch_path),
            pr_body_path=str(pr_body_path),
            draft_pr_url=None,
        ),
    )

    if create_draft_pr and verified_passing and patch_text.strip():
        draft_pr_url = _create_draft_pr(rel_target, patch_text, pr_body_path, pr_title, repo_root=git_root)
        result = _write_heal_summary(
            healer_dir,
            result.model_copy(update={"draft_pr_url": draft_pr_url}),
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
        healer_dir = out_dir / "healer"
        healer_dir.mkdir(parents=True, exist_ok=True)
        result = _write_heal_summary(
            healer_dir,
            HealResult(
                attempted=False,
                healed=False,
                verified_passing=False,
                target_file="",
                rationale="No selector_drift detected and no --heal-file provided.",
            ),
        )
        return {"heal_result": result.model_dump()}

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
