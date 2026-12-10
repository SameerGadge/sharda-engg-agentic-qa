from __future__ import annotations

import ast
import difflib
import io
import json
from pathlib import Path
import re
import tokenize

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import QAState
from agentic_qa.utils import atomic_write_text, find_unsafe_python_issues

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
9. For keyboard focus checks in `<header>`, remember `<a class="brand">` precedes `<nav>` links in tab order—focus the target element directly (`loc.focus(); expect(loc).to_be_focused()`) or press `Tab` in a bounded loop rather than assuming a single `Tab` from `body` hits `header nav a`. Also NEVER call `.focus()` on generic `page.locator("button").first` at desktop width (the mobile menu toggle in `<header>` is `display: none` above `820px` and cannot receive focus)—target a visible button like `#enquiry-form button[type="submit"]` or `button:visible` instead.
10. Use no `time.sleep`, and keep test names prefixed with `test_advisory_`.
11. Only use selectors grounded in the provided PageInventory and TestPlan.
12. When filling `#enquiry-form` for happy-path or URL-encoding tests, ALWAYS submit by clicking `#enquiry-form button[type="submit"]` (NEVER call DOM `form.submit()`, which bypasses the JS `submit` event listener and reloads the page). Enter a valid letters-only `name` (e.g., `"Ramesh Patil"`, no digits or symbols like `&`, `#`, `@`) and a valid 10-digit Indian mobile starting with 6–9 (e.g., `"9876543210"`), putting special characters only inside `textarea[name="details"]`.
13. JavaScript `encodeURIComponent()` intentionally keeps `-_.!~*'()` unencoded (`"(Urgent!)"` stays unencoded). When testing WhatsApp URL encoding, put `&`, `#`, `?`, `=` in `textarea[name="details"]` and ONLY assert percent-encoded tokens (`%26`, `%23`, `%3F`, `%3D`) for characters actually present in your `details` input—strictly on the raw URL string (NEVER write a tautological fallback like `or "&" in url`), and remember `urllib.parse.parse_qs(...)` returns ALREADY URL-decoded strings—assert raw literals ARE present (`in decoded_text`, NEVER `not in decoded_text`) on `parse_qs(...)` output; NEVER assert `%21`, `%28`, `%29`, `%27`, `%2A`, or `'!' not in url`.
14. `<select>` `<option>` tags omit explicit `value="..."` HTML attributes—verify dropdown options via `select_loc.locator("option").all_inner_texts()` (ALWAYS scope to `option`, NEVER call `.all_inner_texts()` directly on `<select>`, which returns one joined string), `.inner_text()`, or `.evaluate("el => el.value")`, NEVER `.get_attribute("value")` (which returns `None`).
15. Form inputs (`input`, `select`, `textarea`) in `#enquiry-form` use valid HTML5 wrapping `<label>Text<input ...></label>` elements rather than `id` + `label[for=...]` or `aria-label`. When checking form label accessibility, assert `field.evaluate("el => (el.labels && el.labels.length > 0) || Boolean(el.closest('label')) || Boolean(el.getAttribute('aria-label'))")`—NEVER require `id`/`label[for]`/`aria-label` alone.
16. Decorative icons in `.card-icon` inherit `aria-hidden="true"` from their parent `<div class="card-icon" aria-hidden="true">` (check `el.evaluate("el => Boolean(el.closest('[aria-hidden=\"true\"]'))")`, NEVER require `aria-hidden` directly on every `<svg>`), and decorative `<img>` elements (such as `images/favicon.svg`) use `alt=""` per WCAG—NEVER require `aria-hidden` or `role` on `<img>`.
17. When verifying image loading (including lazy gallery images), scroll the image into view (`img.scroll_into_view_if_needed()`), wait for `expect(img).to_have_js_property("complete", True)`, and assert `img.evaluate("el => el.naturalWidth") > 0`.
18. ONLY import `playwright.sync_api`, `pytest`, and safe pure stdlib parsing modules (`re`, `json`, `urllib.parse`, `datetime`). NEVER import `os`, `sys`, `subprocess`, `pathlib`, `socket`, `urllib.request`, `dotenv`, or call `open()`, `eval()`, `exec()`, or `__import__()`."""

_PW_CAMEL_METHOD_RE = re.compile(r"\.(not_)?to([A-Z][A-Za-z0-9_]*)\(")
_PW_TOKEN_METHOD_RE = re.compile(r"^(not_)?to([A-Z][A-Za-z0-9_]*)$")


_VALID_PW_MODULES = frozenset({"playwright.sync_api", "playwright.async_api"})
_VALID_PW_SUBMODULES = ("sync_api", "async_api")
_SPECIAL_PCT_CHARS: tuple[tuple[str, str], ...] = (
    ("%26", "&"),
    ("%23", "#"),
    ("%3F", "?"),
    ("%3D", "="),
)


def _to_snake_method(neg: str, suffix: str) -> str:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", suffix)
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", snake).lower()
    snake = re.sub(r"_+", "_", snake).strip("_")
    return f"{neg}to_{snake}"


def _apply_token_edits(
    code: str, edits: list[tuple[tokenize.TokenInfo, str]]
) -> str:
    if not edits:
        return code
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
    return "".join(parts)


def _normalize_playwright_imports(code: str) -> str:
    """Fix common LLM typos in `playwright.sync_api` / `playwright.async_api` imports without mutating strings."""
    try:
        raw_tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError:
        return code

    ignored = {
        tokenize.ENCODING,
        tokenize.NL,
        tokenize.COMMENT,
        tokenize.INDENT,
        tokenize.DEDENT,
    }
    tokens = [tok for tok in raw_tokens if tok.type not in ignored]
    if not tokens:
        return code

    edits: list[tuple[tokenize.TokenInfo, str]] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        stmt_start = (
            idx == 0
            or tokens[idx - 1].type == tokenize.NEWLINE
            or (tokens[idx - 1].type == tokenize.OP and tokens[idx - 1].string == ";")
        )
        if not (stmt_start and tok.type == tokenize.NAME and tok.string in {"from", "import"}):
            idx += 1
            continue

        is_from = tok.string == "from"
        idx += 1
        expect_mod = True
        while idx < len(tokens):
            cur = tokens[idx]
            if cur.type in {tokenize.NEWLINE, tokenize.ENDMARKER} or (
                cur.type == tokenize.OP and cur.string == ";"
            ):
                break
            if is_from and cur.type == tokenize.NAME and cur.string == "import":
                break
            if expect_mod and cur.type == tokenize.NAME:
                pkg_tok = cur
                is_pw = pkg_tok.string == "playwright"
                if not is_pw and difflib.get_close_matches(
                    pkg_tok.string, ["playwright"], n=1, cutoff=0.75
                ):
                    edits.append((pkg_tok, "playwright"))
                    is_pw = True
                if (
                    is_pw
                    and idx + 2 < len(tokens)
                    and tokens[idx + 1].type == tokenize.OP
                    and tokens[idx + 1].string == "."
                    and tokens[idx + 2].type == tokenize.NAME
                ):
                    sub_tok = tokens[idx + 2]
                    if sub_tok.string not in _VALID_PW_SUBMODULES and not sub_tok.string.startswith("_"):
                        match = difflib.get_close_matches(
                            sub_tok.string, _VALID_PW_SUBMODULES, n=1, cutoff=0.68
                        )
                        if match:
                            edits.append((sub_tok, match[0]))
                    idx += 3
                    expect_mod = False
                    continue
                expect_mod = False
            elif cur.type == tokenize.OP and cur.string == "," and not is_from:
                expect_mod = True
            idx += 1
        idx += 1

    return _apply_token_edits(code, edits)


def _expect_receiver_not_span(tokens: list[tokenize.TokenInfo], dot_idx: int) -> tuple[bool, int | None]:
    """Check if the `.` at *dot_idx* chains off `expect(...)` or `expect(...).not_`.

    Returns ``(is_expect, not_dot_idx)`` where *not_dot_idx* is the index of the `.`
    preceding ``not_`` when the receiver is ``expect(...).not_``.
    """
    pos = dot_idx - 1
    not_dot_idx: int | None = None
    if (
        pos >= 2
        and tokens[pos].type == tokenize.NAME
        and tokens[pos].string == "not_"
        and tokens[pos - 1].type == tokenize.OP
        and tokens[pos - 1].string == "."
    ):
        not_dot_idx = pos - 1
        pos -= 2
    if pos < 1 or not (tokens[pos].type == tokenize.OP and tokens[pos].string == ")"):
        return False, None
    depth = 0
    while pos >= 0:
        tok = tokens[pos]
        if tok.type == tokenize.OP:
            if tok.string == ")":
                depth += 1
            elif tok.string == "(":
                depth -= 1
                if depth == 0:
                    is_expect = (
                        pos > 0
                        and tokens[pos - 1].type == tokenize.NAME
                        and tokens[pos - 1].string == "expect"
                    )
                    return is_expect, (not_dot_idx if is_expect else None)
        pos -= 1
    return False, None


def _is_expect_receiver(tokens: list[tokenize.TokenInfo], dot_idx: int) -> bool:
    """Return True if the `.` at *dot_idx* directly chains off `expect(...)` or `expect(...).not_`."""
    return _expect_receiver_not_span(tokens, dot_idx)[0]


def _normalize_playwright_assertions(code: str) -> str:
    """Rewrite camelCase or `.not_.to*` Playwright expect() methods to valid Python snake_case."""
    try:
        raw_tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError:
        lines = []
        for line in code.splitlines(keepends=True):
            if "expect(" in line:
                line = re.sub(
                    r"\.not_\.(to_?[A-Za-z0-9_]+)\(",
                    lambda m: (
                        f".not_{m.group(1)}("
                        if m.group(1).startswith("to_")
                        else f".not_{_to_snake_method('', m.group(1)[2:])}("
                    ),
                    line,
                )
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

    edits: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    for idx in range(1, len(tokens) - 1):
        prev_tok, tok, next_tok = tokens[idx - 1], tokens[idx], tokens[idx + 1]
        if (
            tok.type == tokenize.NAME
            and prev_tok.type == tokenize.OP
            and prev_tok.string == "."
            and next_tok.type == tokenize.OP
            and next_tok.string == "("
        ):
            is_expect, not_dot_idx = _expect_receiver_not_span(tokens, idx - 1)
            if not is_expect:
                continue
            match = _PW_TOKEN_METHOD_RE.match(tok.string)
            if not_dot_idx is not None:
                # Playwright Python has no `.not_` attribute: rewrite `.not_.toBeVisible` / `.not_.to_be_visible`
                # into `.not_to_be_visible`.
                if match:
                    snake = _to_snake_method(match.group(1) or "", match.group(2))
                    if not snake.startswith("not_"):
                        snake = f"not_{snake}"
                    edits.append((tokens[not_dot_idx].start, tok.end, f".{snake}"))
                elif tok.string.startswith("to_"):
                    edits.append((tokens[not_dot_idx].start, tok.end, f".not_{tok.string}"))
            elif match:
                edits.append((tok.start, tok.end, _to_snake_method(match.group(1) or "", match.group(2))))

    if not edits:
        return code
    line_offsets: list[int] = [0]
    for line in code.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line))
    replacements = [
        (
            line_offsets[start[0] - 1] + start[1],
            line_offsets[end[0] - 1] + end[1],
            repl,
        )
        for start, end, repl in sorted(edits, key=lambda item: item[0])
    ]
    parts: list[str] = []
    cursor = 0
    for start_off, end_off, repl in replacements:
        parts.append(code[cursor:start_off])
        parts.append(repl)
        cursor = end_off
    parts.append(code[cursor:])
    return "".join(parts)


def _find_script_issues(code: str) -> list[str]:
    """Return a list of syntax or static Playwright API issues in *code*."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    issues: list[str] = list(find_unsafe_python_issues(code))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("playwright.") and node.module not in _VALID_PW_MODULES:
                issues.append(
                    f"Line {node.lineno}: Invalid Playwright module import `{node.module}`; "
                    "use `from playwright.sync_api import Page, expect`."
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("playwright.") and alias.name not in _VALID_PW_MODULES:
                    issues.append(
                        f"Line {node.lineno}: Invalid Playwright module import `{alias.name}`; "
                        "use `playwright.sync_api`."
                    )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method.startswith(("to_", "not_to_")) and any(
                isinstance(arg, ast.Lambda) for arg in node.args
            ):
                issues.append(
                    f"Line {node.lineno}: Do not pass a lambda to `{method}()`; "
                    "fetch the value via `.get_attribute(...)` / `.inner_text()` and assert in Python."
                )

        if (
            isinstance(node, ast.Attribute)
            and node.attr == "not_"
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "expect"
        ):
            issues.append(
                f"Line {node.lineno}: Playwright Python has no `.not_` attribute on `expect()`; use `.not_to_*()`."
            )

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            has_assertion = False
            stubs_window_open = False
            reads_opened_windows = False
            uses_dom_form_submit = False
            checks_unreserved_pct = False
            uses_option_locator = False
            calls_get_attr_value = False
            uses_networkidle = False
            uses_time_sleep = False
            uses_arrow_init_script = False
            checks_label_for_without_wrapping = False
            checks_svg_aria_without_closest = False
            calls_all_inner_texts_on_select = False
            string_vars: dict[str, str] = {}
            filled_texts: list[str] = []
            has_dynamic_fill = False
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Name)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)
                ):
                    string_vars[sub.targets[0].id] = sub.value.value
                elif (
                    isinstance(sub, ast.AnnAssign)
                    and isinstance(sub.target, ast.Name)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)
                ):
                    string_vars[sub.target.id] = sub.value.value

            for sub in ast.walk(node):
                if isinstance(sub, ast.Assert):
                    has_assertion = True
                elif isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id == "expect":
                        has_assertion = True
                    elif isinstance(sub.func, ast.Attribute):
                        if (
                            sub.func.attr == "get_attribute"
                            and sub.args
                            and isinstance(sub.args[0], ast.Constant)
                            and sub.args[0].value == "value"
                        ):
                            calls_get_attr_value = True
                        elif (
                            sub.func.attr == "sleep"
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id == "time"
                        ):
                            uses_time_sleep = True
                        elif sub.func.attr == "add_init_script" and sub.args:
                            first_arg = sub.args[0]
                            if (
                                isinstance(first_arg, ast.Constant)
                                and isinstance(first_arg.value, str)
                                and re.match(r"^\s*\([^)]*\)\s*=>", first_arg.value)
                            ):
                                uses_arrow_init_script = True
                        elif sub.func.attr == "goto":
                            for kw in sub.keywords:
                                if (
                                    kw.arg == "wait_until"
                                    and isinstance(kw.value, ast.Constant)
                                    and kw.value.value == "networkidle"
                                ):
                                    uses_networkidle = True
                        elif sub.func.attr == "all_inner_texts":
                            # Catch select_loc.all_inner_texts() where locator targets <select> without option
                            recv = sub.func.value
                            if isinstance(recv, ast.Name) and "select" in recv.id.lower() and "option" not in recv.id.lower():
                                calls_all_inner_texts_on_select = True
                            elif (
                                isinstance(recv, ast.Call)
                                and isinstance(recv.func, ast.Attribute)
                                and recv.func.attr == "locator"
                                and recv.args
                                and isinstance(recv.args[0], ast.Constant)
                                and isinstance(recv.args[0].value, str)
                                and "select" in recv.args[0].value.lower()
                                and "option" not in recv.args[0].value.lower()
                            ):
                                calls_all_inner_texts_on_select = True
                        elif sub.func.attr == "fill":
                            val_node: ast.expr | None = None
                            for kw in sub.keywords:
                                if kw.arg == "value":
                                    val_node = kw.value
                                    break
                            if val_node is None:
                                if len(sub.args) == 1:
                                    val_node = sub.args[0]
                                elif len(sub.args) >= 2:
                                    val_node = sub.args[1]
                            if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                                filled_texts.append(val_node.value)
                            elif isinstance(val_node, ast.Name) and val_node.id in string_vars:
                                filled_texts.append(string_vars[val_node.id])
                            elif val_node is not None:
                                has_dynamic_fill = True
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    if "__openedWindows" in sub.value:
                        if "window.__openedWindows = []" in sub.value:
                            stubs_window_open = True
                        else:
                            reads_opened_windows = True
                    if ".submit()" in sub.value:
                        uses_dom_form_submit = True
                    if any(tok in sub.value.upper() for tok in ("%21", "%28", "%29", "%27", "%2A")):
                        checks_unreserved_pct = True
                    if re.search(r"\boption\b", sub.value.lower()):
                        uses_option_locator = True
            if not has_assertion:
                issues.append(
                    f"`{node.name}` has no `assert` or `expect(...)` check."
                )
            if stubs_window_open and not reads_opened_windows:
                issues.append(
                    f"`{node.name}` stubs `window.open` (`window.__openedWindows`) "
                    "without asserting the captured `window.__openedWindows` entries."
                )
            fn_source = ast.get_source_segment(code, node) or ""
            if (
                "#enquiry-form" in fn_source
                and (
                    "button[type='submit']" in fn_source
                    or 'button[type="submit"]' in fn_source
                    or "type='submit'" in fn_source
                    or 'type="submit"' in fn_source
                )
                and ".click(" in fn_source
                and "window.open" not in fn_source
                and "__openedWindows" not in fn_source
            ):
                issues.append(
                    f"`{node.name}` submits `#enquiry-form` without stubbing `window.open` via `page.add_init_script(...)`; "
                    "stub `window.open` before navigation so runs remain strictly read-only."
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
            if uses_option_locator and calls_get_attr_value:
                issues.append(
                    f"`{node.name}` calls `.get_attribute('value')` on `<option>` elements, which omit explicit `value` "
                    "HTML attributes and return `None`; check `.all_inner_texts()`, `.inner_text()`, or `.evaluate('el => el.value')` instead."
                )
            if uses_networkidle:
                issues.append(
                    f"`{node.name}` uses `wait_until='networkidle'`, which stalls on third-party iframes/beacons; "
                    "use `wait_until='load'` instead."
                )
            if uses_time_sleep:
                issues.append(
                    f"`{node.name}` calls `time.sleep(...)`; use deterministic Playwright `expect(...)` waits instead."
                )
            if "label[for=" in fn_source and ".labels" not in fn_source and "closest(" not in fn_source:
                checks_label_for_without_wrapping = True
            if (
                "aria-hidden" in fn_source
                and ("svg" in fn_source.lower() or "favicon" in fn_source.lower())
                and "closest(" not in fn_source
                and ".card-icon" not in fn_source
            ):
                checks_svg_aria_without_closest = True
            if uses_arrow_init_script:
                issues.append(
                    f"`{node.name}` passes an arrow function to `add_init_script(...)` which never executes; "
                    "use top-level JS statements instead."
                )
            if checks_label_for_without_wrapping:
                issues.append(
                    f"`{node.name}` checks `label[for=...]` without accounting for HTML5 wrapping `<label><input></label>` "
                    "controls; use `field.evaluate(\"el => (el.labels && el.labels.length > 0) || Boolean(el.closest('label'))\")`."
                )
            if checks_svg_aria_without_closest:
                issues.append(
                    f"`{node.name}` checks `aria-hidden` directly on `<svg>`/`favicon` without checking ancestor "
                    "`el.closest('[aria-hidden=\"true\"]')` (and decorative `<img>` uses `alt=\"\"`, not `aria-hidden`)."
                )
            if calls_all_inner_texts_on_select:
                issues.append(
                    f"`{node.name}` calls `.all_inner_texts()` directly on a `<select>` locator (which returns a single "
                    "joined string); call `.locator('option').all_inner_texts()` instead."
                )
            if filled_texts and not has_dynamic_fill:
                all_filled = "\n".join(filled_texts)
                missing_pct: list[tuple[str, str]] = []
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.Assert):
                        continue
                    for cmp_node in ast.walk(sub.test):
                        if (
                            isinstance(cmp_node, ast.Compare)
                            and len(cmp_node.ops) == 1
                            and isinstance(cmp_node.ops[0], ast.In)
                            and isinstance(cmp_node.left, ast.Constant)
                            and isinstance(cmp_node.left.value, str)
                        ):
                            needle = cmp_node.left.value
                            upper_needle = needle.upper()
                            for enc, raw_ch in _SPECIAL_PCT_CHARS:
                                if enc in upper_needle and raw_ch not in all_filled:
                                    if (enc, raw_ch) not in missing_pct:
                                        missing_pct.append((enc, raw_ch))
                            if needle in {"&", "#"} and needle not in all_filled:
                                pair = (needle, needle)
                                if pair not in missing_pct:
                                    missing_pct.append(pair)
                for tok, raw_ch in missing_pct:
                    issues.append(
                        f"`{node.name}` asserts `{tok}` in the output, but none of its `.fill(...)` "
                        f"inputs contain `{raw_ch}`; include `{raw_ch}` in `textarea[name='details']` "
                        f"or remove the `{tok}` assertion."
                    )

    if not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in ast.walk(tree)
    ):
        issues.append("Generated test file contains no `test_*` functions.")

    return issues


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    outer = re.match(
        r"^```(?:python3?|py)?[ \t]*\r?\n(.*)\r?\n```[ \t]*$",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if outer:
        # Check if there is an earlier line-anchored closing fence (multiple code blocks in response).
        inner = outer.group(1)
        if not re.search(r"^```[ \t]*$", inner, flags=re.MULTILINE):
            return inner.strip() + "\n"
    first_block = re.search(
        r"^```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*$",
        text,
        flags=re.DOTALL | re.MULTILINE | re.IGNORECASE,
    )
    if first_block:
        return first_block.group(1).strip() + "\n"
    open_match = re.search(r"```(?:python3?|py)?[ \t]*\r?\n", text, flags=re.IGNORECASE)
    if open_match:
        close_idx = text.rfind("```")
        if close_idx > open_match.end():
            return text[open_match.end() : close_idx].strip() + "\n"
    return text + "\n"


def _extract_message_text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _sanitize_generated_code(raw: str) -> str:
    return _normalize_playwright_assertions(
        _normalize_playwright_imports(_strip_code_fences(raw))
    )


def writer_node(state: QAState) -> QAState:
    """LangGraph Writer node: generates, normalizes, and validates pytest-playwright code."""
    llm = build_gemini_llm(model_name=state.get("model_name"))

    prompt = (
        f"{WRITER_SYSTEM_PROMPT}\n\n"
        f"TestPlan:\n```json\n{json.dumps(state['plan'], indent=2)}\n```\n\n"
        f"PageInventory:\n```json\n{json.dumps(state['inventory'], indent=2)}\n```"
    )

    code = _sanitize_generated_code(_extract_message_text(llm.invoke(prompt)))

    issues = _find_script_issues(code)
    if issues:
        orig_parses = True
        try:
            ast.parse(code)
        except SyntaxError:
            orig_parses = False
        issue_bullets = "\n".join(f"- {issue}" for issue in issues)
        repair_prompt = (
            f"The generated pytest-playwright file has the following issue(s):\n"
            f"{issue_bullets}\n\n"
            f"Fix all listed issues, obey all Playwright Python snake_case rules, "
            f"and return ONLY valid Python code.\n\n"
            f"```python\n{code}\n```"
        )
        repaired = _sanitize_generated_code(_extract_message_text(llm.invoke(repair_prompt)))
        repaired_parses = True
        try:
            ast.parse(repaired)
        except SyntaxError:
            repaired_parses = False
        if repaired_parses:
            orig_unsafe = find_unsafe_python_issues(code) if orig_parses else []
            repaired_unsafe = find_unsafe_python_issues(repaired)
            repaired_issues = _find_script_issues(repaired)
            # Accept repair if original didn't parse, OR if repair adds no new security issues
            # and does not worsen the total static issue count.
            if not orig_parses or (
                (not repaired_unsafe or len(repaired_unsafe) <= len(orig_unsafe))
                and len(repaired_issues) <= len(issues)
            ):
                code = repaired
        elif not orig_parses:
            code = repaired

    out_dir = Path(state["output_dir"])
    gen_dir = out_dir / "generated_tests"
    gen_dir.mkdir(parents=True, exist_ok=True)
    test_file = gen_dir / "test_agentic_generated.py"
    atomic_write_text(test_file, code)

    return {
        "generated_test_code": code,
        "generated_test_path": str(test_file),
    }
