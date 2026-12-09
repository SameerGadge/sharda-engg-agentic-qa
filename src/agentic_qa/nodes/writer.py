from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import tokenize

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import QAState

WRITER_SYSTEM_PROMPT = """You are a senior Python SDET writing a standalone pytest-playwright test file.

Strict Requirements:
1. Output ONLY valid Python code (no markdown prose). You may wrap in ```python ... ``` or output raw Python.
2. Use `from playwright.sync_api import Page, expect` and pytest fixtures `page: Page, base_url: str`.
3. Navigate using `page.goto(base_url, wait_until="load")`. NEVER use `wait_until="networkidle"`.
4. Whenever testing `#enquiry-form` submission, ALWAYS stub `window.open` BEFORE `page.goto` using top-level JS statements in `page.add_init_script`:
   ```python
   page.add_init_script(\"\"\"
   window.__openedWindows = [];
   window.open = function(url, target, features) {
       window.__openedWindows.push({ url, target, features });
       return null;
   };
   \"\"\")
   ```
   NEVER pass an arrow function `() => { ... }` to `add_init_script` (it will not execute), and ALWAYS read and assert `window.__openedWindows` in the same test.
5. Never click external `tel:`, `wa.me`, or Google Maps links, and never send live requests to external services.
6. Use deterministic Playwright Python snake_case assertions ONLY (`expect(loc).to_be_visible()`, `to_be_hidden()`, `to_have_attribute()`, `to_have_text()`, `to_contain_text()`, `to_have_count()`, `to_be_enabled()`). NEVER use JS camelCase like `toBeVisible` or `toHaveAttribute` or mixed `toHave_count`.
7. NEVER pass a `lambda` or callable to `expect(...).to_have_attribute(...)` — Playwright expects a `str` or compiled regex. To inspect arbitrary attribute values, call `loc.get_attribute("...")` and use a Python `assert`.
8. Every `test_advisory_*` function MUST contain at least one `assert` or `expect(...)` check.
9. For keyboard focus checks in `<header>`, remember `<a class="brand">` precedes `<nav>` links in tab order—focus the target element directly (`loc.focus(); expect(loc).to_be_focused()`) or press `Tab` in a bounded loop rather than assuming a single `Tab` from `body` hits `header nav a`.
10. Use no `time.sleep`, and keep test names prefixed with `test_advisory_`.
11. Only use selectors grounded in the provided PageInventory and TestPlan.
12. When filling `#enquiry-form` for happy-path or URL-encoding tests, ALWAYS submit by clicking `#enquiry-form button[type="submit"]` (NEVER call DOM `form.submit()`, which bypasses the JS `submit` event listener and reloads the page). Enter a valid letters-only `name` (e.g., `"Ramesh Patil"`, no digits or symbols like `&`, `#`, `@`) and a valid 10-digit Indian mobile starting with 6–9 (e.g., `"9876543210"`), putting special characters only inside `textarea[name="details"]`.
13. JavaScript `encodeURIComponent()` intentionally keeps `-_.!~*'()` unencoded (`"(Urgent!)"` stays unencoded). When testing WhatsApp URL encoding, put `&`, `#`, `?`, `=` in `textarea[name="details"]` and assert `%26`, `%23`, `%3F`, `%3D` (or verify decoded text via `urllib.parse.parse_qs`); NEVER assert `%21`, `%28`, `%29`, `%27`, `%2A`, or `'!' not in url`."""

_PW_CAMEL_METHOD_RE = re.compile(r"\.(not_)?to([A-Z][A-Za-z0-9_]*)\(")
_PW_TOKEN_METHOD_RE = re.compile(r"^(not_)?to([A-Z][A-Za-z0-9_]*)$")


def _to_snake_method(neg: str, suffix: str) -> str:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", suffix)
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", snake).lower()
    snake = re.sub(r"_+", "_", snake).strip("_")
    return f"{neg}to_{snake}"


def _normalize_playwright_assertions(code: str) -> str:
    """Rewrite camelCase or mixed-case Playwright expect() methods to snake_case without mutating strings."""
    try:
        raw_tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError:
        lines = []
        for line in code.splitlines(keepends=True):
            if "expect(" in line:
                line = _PW_CAMEL_METHOD_RE.sub(
                    lambda m: f".{_to_snake_method(m.group(1) or '', m.group(2))}(",
                    line,
                )
            lines.append(line)
        return "".join(lines)

    ignored = {
        tokenize.ENCODING,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.COMMENT,
        tokenize.INDENT,
        tokenize.DEDENT,
    }
    tokens = [tok for tok in raw_tokens if tok.type not in ignored]
    if not tokens:
        return code

    line_offsets: list[int] = [0]
    for line in code.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line))

    replacements: list[tuple[int, int, str]] = []
    for idx in range(1, len(tokens) - 1):
        prev_tok, tok, next_tok = tokens[idx - 1], tokens[idx], tokens[idx + 1]
        if (
            tok.type == tokenize.NAME
            and prev_tok.type == tokenize.OP
            and prev_tok.string == "."
            and next_tok.type == tokenize.OP
            and next_tok.string == "("
        ):
            match = _PW_TOKEN_METHOD_RE.match(tok.string)
            if match:
                start = line_offsets[tok.start[0] - 1] + tok.start[1]
                end = line_offsets[tok.end[0] - 1] + tok.end[1]
                replacements.append((start, end, _to_snake_method(match.group(1) or "", match.group(2))))

    if not replacements:
        return code

    parts: list[str] = []
    cursor = 0
    for start, end, repl in replacements:
        parts.append(code[cursor:start])
        parts.append(repl)
        cursor = end
    parts.append(code[cursor:])
    return "".join(parts)


def _find_script_issues(code: str) -> list[str]:
    """Return a list of syntax or static Playwright API issues in *code*."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method.startswith(("to_", "not_to_")) and any(
                isinstance(arg, ast.Lambda) for arg in node.args
            ):
                issues.append(
                    f"Line {node.lineno}: Do not pass a lambda to `{method}()`; "
                    "fetch the value via `.get_attribute(...)` / `.inner_text()` and assert in Python."
                )

        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_advisory_"):
            has_assertion = False
            stubs_window_open = False
            reads_opened_windows = False
            uses_dom_form_submit = False
            checks_unreserved_pct = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assert):
                    has_assertion = True
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "expect"
                ):
                    has_assertion = True
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    if "__openedWindows" in sub.value:
                        if "window.__openedWindows = []" in sub.value:
                            stubs_window_open = True
                        else:
                            reads_opened_windows = True
                    if ".submit()" in sub.value:
                        uses_dom_form_submit = True
                    if any(tok in sub.value for tok in ("%21", "%28", "%29", "%27", "%2A")):
                        checks_unreserved_pct = True
            if not has_assertion:
                issues.append(
                    f"`{node.name}` has no `assert` or `expect(...)` check."
                )
            if stubs_window_open and not reads_opened_windows:
                issues.append(
                    f"`{node.name}` stubs `window.open` (`window.__openedWindows`) "
                    "without asserting the captured `window.__openedWindows` entries."
                )
            if uses_dom_form_submit:
                issues.append(
                    f"`{node.name}` calls DOM `form.submit()`, which bypasses JS submit listeners; "
                    "click `#enquiry-form button[type='submit']` instead."
                )
            if checks_unreserved_pct:
                issues.append(
                    f"`{node.name}` expects percent-encoding for RFC/JS unreserved characters `-_.!~*'()`; "
                    "JS `encodeURIComponent()` leaves them unencoded—assert `%26`, `%23`, `%3F`, `%3D` or use `parse_qs`."
                )

    return issues


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip() + "\n"
    return text + "\n"


def _extract_message_text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "\n".join(parts)
    return str(content)


def writer_node(state: QAState) -> QAState:
    """LangGraph Writer node: generates, normalizes, and validates pytest-playwright code."""
    llm = build_gemini_llm(model_name=state.get("model_name"))

    prompt = (
        f"{WRITER_SYSTEM_PROMPT}\n\n"
        f"TestPlan:\n```json\n{json.dumps(state['plan'], indent=2)}\n```\n\n"
        f"PageInventory:\n```json\n{json.dumps(state['inventory'], indent=2)}\n```"
    )

    code = _normalize_playwright_assertions(
        _strip_code_fences(_extract_message_text(llm.invoke(prompt)))
    )

    issues = _find_script_issues(code)
    if issues:
        issue_bullets = "\n".join(f"- {issue}" for issue in issues)
        repair_prompt = (
            f"The generated pytest-playwright file has the following issue(s):\n"
            f"{issue_bullets}\n\n"
            f"Fix all listed issues, obey all Playwright Python snake_case rules, "
            f"and return ONLY valid Python code.\n\n"
            f"```python\n{code}\n```"
        )
        code = _normalize_playwright_assertions(
            _strip_code_fences(_extract_message_text(llm.invoke(repair_prompt)))
        )
        try:
            ast.parse(code)
        except SyntaxError:
            # Keep the repaired output so executor + triager can record test_generation_error cleanly.
            pass

    out_dir = Path(state["output_dir"])
    gen_dir = out_dir / "generated_tests"
    gen_dir.mkdir(parents=True, exist_ok=True)
    test_file = gen_dir / "test_agentic_generated.py"
    test_file.write_text(code, encoding="utf-8")

    return {
        "generated_test_code": code,
        "generated_test_path": str(test_file),
    }
