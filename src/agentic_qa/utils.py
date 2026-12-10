from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
import tokenize
from typing import Any
from urllib.parse import urlparse
import xml.etree.ElementTree as ET


LIVE_SITE_URL = "https://sharda-engg.in"
IST = timezone(timedelta(hours=5, minutes=30))


def to_ist_timestamp(raw: str) -> str:
    """Convert a stored 'YYYY-MM-DD HH:MM UTC' timestamp to IST; pass others through."""
    text = str(raw or "").strip()
    if text.endswith(" UTC"):
        try:
            dt = datetime.strptime(text, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
            return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")
        except ValueError:
            pass
    return text


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace *path* so concurrent readers never observe partial writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from *path*, returning None if missing, unreadable, or non-dict."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def safe_href(href: str | None) -> str | None:
    """Return *href* if it is a safe relative path or http(s) URL; otherwise None."""
    if not href:
        return None
    cleaned = str(href).strip()
    if not cleaned:
        return None
    # Reject ASCII control characters (browsers strip tabs/newlines before scheme parsing).
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return None
    # Reject protocol-relative URLs (`//host/...`) and backslashes.
    if cleaned.startswith("//") or "\\" in cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme and scheme not in {"http", "https"}:
        return None
    if scheme in {"http", "https"} and not parsed.hostname:
        return None
    return cleaned


def format_target_label(raw: Any, fallback: str = "n/a") -> str:
    """Format a URL target cleanly for dashboard display."""
    text = str(raw or "").strip()
    if not text:
        return fallback
    if text.startswith("http://127.0.0.1") or text.startswith("http://localhost"):
        return f"local fixtures ({text})"
    return text


ALLOWED_GENERATED_IMPORTS = frozenset(
    {
        "__future__",
        "collections",
        "datetime",
        "itertools",
        "json",
        "math",
        "playwright.sync_api",
        "pytest",
        "re",
        "string",
        "typing",
        "unicodedata",
        "urllib.parse",
    }
)

# Restrict `from <mod> import <sym>` on stdlib/test modules that re-export dangerous internals
# (e.g., `typing.sys`, `pytest.importorskip`, `string.Formatter`, `playwright.sync_api.sync_playwright`).
ALLOWED_STDLIB_IMPORT_SYMBOLS: dict[str, frozenset[str]] = {
    "__future__": frozenset({"annotations"}),
    "collections": frozenset({"Counter", "OrderedDict", "defaultdict", "deque", "namedtuple"}),
    "datetime": frozenset({"date", "datetime", "time", "timedelta", "timezone"}),
    "json": frozenset({"JSONDecodeError", "dumps", "loads"}),
    "playwright.sync_api": frozenset(
        {
            "ConsoleMessage",
            "Error",
            "Locator",
            "Page",
            "Request",
            "Response",
            "TimeoutError",
            "expect",
        }
    ),
    "pytest": frozenset({"approx", "fail", "mark", "param", "raises"}),
    "re": frozenset(
        {
            "ASCII",
            "DOTALL",
            "I",
            "IGNORECASE",
            "M",
            "MULTILINE",
            "Match",
            "Pattern",
            "S",
            "U",
            "UNICODE",
            "VERBOSE",
            "X",
            "compile",
            "escape",
            "findall",
            "finditer",
            "fullmatch",
            "match",
            "search",
            "split",
            "sub",
            "subn",
        }
    ),
    "string": frozenset(
        {
            "ascii_letters",
            "ascii_lowercase",
            "ascii_uppercase",
            "digits",
            "hexdigits",
            "octdigits",
            "printable",
            "punctuation",
            "whitespace",
        }
    ),
    "typing": frozenset(
        {
            "Any",
            "Callable",
            "Dict",
            "Final",
            "Iterable",
            "Iterator",
            "List",
            "Literal",
            "Mapping",
            "Optional",
            "Sequence",
            "Set",
            "TYPE_CHECKING",
            "Tuple",
            "TypedDict",
            "Union",
        }
    ),
    "urllib.parse": frozenset(
        {
            "parse_qs",
            "parse_qsl",
            "quote",
            "quote_plus",
            "unquote",
            "unquote_plus",
            "urlencode",
            "urljoin",
            "urlparse",
            "urlsplit",
        }
    ),
}

BLOCKED_MODULE_ATTRS = frozenset(
    {
        "Formatter",
        "MonkeyPatch",
        "PytestPluginManager",
        "Pytester",
        "async_playwright",
        "asyncio",
        "builtins",
        "cmdline",
        "codecs",
        "connect",
        "connect_over_cdp",
        "console_main",
        "ctypes",
        "enum",
        "functools",
        "gc",
        "get_field",
        "hookimpl",
        "hookspec",
        "http",
        "importlib",
        "importorskip",
        "inspect",
        "io",
        "launch",
        "launch_persistent_context",
        "main",
        "marshal",
        "nt",
        "operator",
        "os",
        "pathlib",
        "pdf",
        "pickle",
        "posix",
        "pty",
        "register_assert_rewrite",
        "set_input_files",
        "shutil",
        "signal",
        "socket",
        "storage_state",
        "subprocess",
        "sync_playwright",
        "sys",
        "_sys",
        "tempfile",
        "threading",
        "traceback",
        "tracing",
        "types",
        "urllib",
        "urlopen",
        "vformat",
        "warnings",
        "weakref",
        "webbrowser",
        "zipimport",
    }
)

BLOCKED_PLAYWRIGHT_PATH_METHODS = frozenset(
    {
        "add_init_script",
        "add_script_tag",
        "add_style_tag",
        "fulfill",
        "pdf",
        "screenshot",
        "stop",
        "storage_state",
    }
)

BLOCKED_REQUEST_METHODS = frozenset({"delete", "fetch", "get", "head", "patch", "post", "put"})

_PEP263_CODING_RE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)", re.ASCII)
_DISALLOWED_GOTO_SCHEMES = ("file:", "ftp:", "javascript:", "chrome:", "chrome-extension:", "data:")

BLOCKED_CALL_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

ALLOWED_DUNDER_ATTRS = frozenset({"__name__"})

BLOCKED_FRAME_ATTRS = frozenset(
    {
        "ag_code",
        "ag_frame",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "gi_code",
        "gi_frame",
        "tb_frame",
        "tb_next",
    }
)

BLOCKED_PYTEST_FIXTURES = frozenset(
    {
        "browser",
        "browser_context_args",
        "browser_type",
        "cache",
        "capfd",
        "caplog",
        "capsys",
        "launch_browser",
        "monkeypatch",
        "new_context",
        "playwright",
        "pytestconfig",
        "pytester",
        "recwarn",
        "request",
        "testdir",
        "tmp_path",
        "tmp_path_factory",
        "tmpdir",
        "tmpdir_factory",
    }
)


def _is_blocked_attr_name(attr: str) -> bool:
    if attr in ALLOWED_DUNDER_ATTRS:
        return False
    if attr.startswith("_"):
        return True
    return attr in BLOCKED_FRAME_ATTRS or attr in BLOCKED_MODULE_ATTRS


def _extract_string_fragments(expr: ast.expr) -> str:
    """Flatten literal/concatenated/f-string expressions into a single lowercased string for scheme checks."""
    parts: list[str] = []

    def _walk(node: ast.expr) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts.append(node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, ast.JoinedStr):
            for val in node.values:
                _walk(val)

    _walk(expr)
    return "".join(parts).strip().lower()


def _assigned_target_names(target: ast.expr) -> list[str]:
    names: list[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_assigned_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.extend(_assigned_target_names(target.value))
    return names


def find_unsafe_python_issues(
    code: str | bytes,
    *,
    extra_allowed_imports: frozenset[str] = frozenset(),
) -> list[str]:
    """Return security issues for disallowed imports, builtins, or sandbox escapes in Python *code*.

    Fails closed on non-UTF-8 bytes, PEP 263 coding cookies, NUL bytes, or SyntaxError so
    import-time smuggling cannot bypass AST inspection.
    """
    if isinstance(code, bytes):
        try:
            detected_enc, _ = tokenize.detect_encoding(io.BytesIO(code).readline)
        except (SyntaxError, LookupError) as exc:
            return [f"Line 1: Disallowed or invalid source encoding in generated test code: {exc}."]
        if detected_enc.lower() not in {"utf-8", "utf-8-sig"}:
            return [
                f"Line 1: Disallowed PEP 263 source encoding `{detected_enc}` in generated test code (UTF-8 only)."
            ]
        try:
            text = code.decode("utf-8")
        except UnicodeDecodeError as exc:
            return [f"Line 1: Non-UTF-8 bytes in generated test code: {exc}."]
    else:
        text = code

    if "\x00" in text:
        return ["Line 1: Disallowed NUL byte in generated test code."]

    for line_no, raw_line in enumerate(text.splitlines()[:2], start=1):
        if _PEP263_CODING_RE.match(raw_line):
            return [
                f"Line {line_no}: Disallowed PEP 263 coding cookie in generated test code."
            ]

    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"Line {exc.lineno or 1}: SyntaxError in generated test code: {exc.msg}."]

    allowed_imports = ALLOWED_GENERATED_IMPORTS | extra_allowed_imports
    issues: list[str] = []

    # Allow only literal non-starred 2- or 3-arg `getattr(obj, "safe_attr"[, default])` calls.
    safe_getattr_func_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if (
                not node.keywords
                and len(node.args) in {2, 3}
                and not any(isinstance(arg, ast.Starred) for arg in node.args)
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and not _is_blocked_attr_name(node.args[1].value)
            ):
                safe_getattr_func_ids.add(id(node.func))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports:
                    issues.append(
                        f"Line {node.lineno}: Disallowed import `{alias.name}` in generated test code."
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod not in allowed_imports:
                issues.append(
                    f"Line {node.lineno}: Disallowed import from `{'.' * node.level}{mod}` in generated test code."
                )
            elif mod in ALLOWED_STDLIB_IMPORT_SYMBOLS:
                allowed_syms = ALLOWED_STDLIB_IMPORT_SYMBOLS[mod]
                for alias in node.names:
                    if alias.name == "*" or alias.name not in allowed_syms:
                        issues.append(
                            f"Line {node.lineno}: Disallowed import `from {mod} import {alias.name}` in generated test code."
                        )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if "pytest_plugins" in _assigned_target_names(target):
                    issues.append(
                        f"Line {node.lineno}: Disallowed `pytest_plugins` declaration in generated test code."
                    )
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if "pytest_plugins" in _assigned_target_names(node.target):
                issues.append(
                    f"Line {node.lineno}: Disallowed `pytest_plugins` declaration in generated test code."
                )
        elif isinstance(node, ast.NamedExpr):
            if node.target.id == "pytest_plugins":
                issues.append(
                    f"Line {node.lineno}: Disallowed `pytest_plugins` declaration in generated test code."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALL_NAMES:
                    issues.append(
                        f"Line {node.lineno}: Disallowed builtin call `{node.func.id}()` in generated test code."
                    )
                elif node.func.id == "getattr" and id(node.func) not in safe_getattr_func_ids:
                    issues.append(
                        f"Line {node.lineno}: Disallowed dynamic/dunder `getattr()` call in generated test code."
                    )
            elif isinstance(node.func, ast.Attribute):
                method_name = node.func.attr
                if method_name == "goto":
                    url_exprs: list[ast.expr] = []
                    if node.args:
                        url_exprs.append(node.args[0])
                    for kw in node.keywords:
                        if kw.arg == "url":
                            url_exprs.append(kw.value)
                    for expr in url_exprs:
                        flattened = _extract_string_fragments(expr)
                        if any(
                            flattened.startswith(scheme) or scheme in flattened
                            for scheme in _DISALLOWED_GOTO_SCHEMES
                        ):
                            issues.append(
                                f"Line {node.lineno}: Disallowed non-http navigation scheme in `.goto()` in generated test code."
                            )
                if method_name in BLOCKED_PLAYWRIGHT_PATH_METHODS:
                    if any(kw.arg == "path" for kw in node.keywords):
                        issues.append(
                            f"Line {node.lineno}: Disallowed filesystem `path=` argument in `.{method_name}()` in generated test code."
                        )
                if (
                    method_name in BLOCKED_REQUEST_METHODS
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "request"
                ):
                    issues.append(
                        f"Line {node.lineno}: Disallowed direct HTTP client call `.request.{method_name}()` in generated test code."
                    )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in BLOCKED_CALL_NAMES:
                issues.append(
                    f"Line {node.lineno}: Disallowed builtin reference `{node.id}` in generated test code."
                )
            elif node.id == "getattr" and id(node) not in safe_getattr_func_ids:
                issues.append(
                    f"Line {node.lineno}: Disallowed dynamic/aliased `getattr` reference in generated test code."
                )
        elif isinstance(node, ast.Attribute):
            if _is_blocked_attr_name(node.attr):
                issues.append(
                    f"Line {node.lineno}: Disallowed attribute access `.{node.attr}` in generated test code."
                )
            elif (
                node.attr in {"request", "urlopen"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "urllib"
            ):
                issues.append(
                    f"Line {node.lineno}: Disallowed network access via `urllib.{node.attr}` in generated test code."
                )
        elif isinstance(node, ast.MatchClass):
            for attr_name in node.kwd_attrs:
                if _is_blocked_attr_name(attr_name):
                    issues.append(
                        f"Line {node.lineno}: Disallowed attribute pattern `{attr_name}` in `match` statement."
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = [
                *(arg.arg for arg in node.args.posonlyargs),
                *(arg.arg for arg in node.args.args),
                *(arg.arg for arg in node.args.kwonlyargs),
            ]
            for arg_name in all_args:
                if arg_name in BLOCKED_PYTEST_FIXTURES:
                    issues.append(
                        f"Line {node.lineno}: Disallowed pytest fixture `{arg_name}` in `{node.name}`."
                    )
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "usefixtures"
                ):
                    for arg in dec.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value in BLOCKED_PYTEST_FIXTURES:
                                issues.append(
                                    f"Line {node.lineno}: Disallowed pytest fixture `{arg.value}` in `usefixtures` on `{node.name}`."
                                )

    # Deduplicate identical messages while preserving order (e.g., `open()` reported by Call and Name).
    return list(dict.fromkeys(issues))


def is_local_http_url(url: str) -> bool:
    """Return True if *url* is an http(s) URL pointing to loopback/localhost."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def is_first_party_url(url: str, base_url: str) -> bool:
    """Return True if *url* belongs to the same hostname as *base_url*."""
    if not url:
        return False
    parsed = urlparse(url)
    base_parsed = urlparse(base_url)
    if parsed.scheme in {"data", "blob", "about"}:
        return False
    if not parsed.hostname or not base_parsed.hostname:
        return False
    return parsed.hostname.lower() == base_parsed.hostname.lower()


_URL_IN_STACK_RE = re.compile(r"https?://[^\s)\"'<>]+")
THIRD_PARTY_NOISE_HOSTS = ("google.com", "gstatic.com", "googleapis.com", "cloudflare")


def is_first_party_page_error(error: BaseException | object, base_url: str) -> bool:
    """Return False if *error*'s stack trace points exclusively to third-party origins (e.g. iframes)."""
    stack = str(getattr(error, "stack", "") or "")
    text = f"{error}\n{stack}"
    urls = _URL_IN_STACK_RE.findall(text)
    if urls:
        return any(is_first_party_url(u, base_url) for u in urls)
    lower = text.lower()
    if any(host in lower for host in THIRD_PARTY_NOISE_HOSTS):
        return False
    return True


def record_first_party_page_error(error: BaseException | object, base_url: str, sink: list[str]) -> None:
    """Append an uncaught pageerror to *sink* if it is not strictly from a third-party iframe/origin."""
    if is_first_party_page_error(error, base_url):
        sink.append(f"Uncaught pageerror: {error}")


def record_first_party_console_error(msg: Any, base_url: str, sink: list[str]) -> None:
    """Append Playwright console errors that originate from the first-party site."""
    if msg.type != "error":
        return
    loc_url = (msg.location or {}).get("url", "")
    if loc_url and not is_first_party_url(loc_url, base_url):
        return
    text_lower = str(msg.text or "").lower()
    if not loc_url and any(host in text_lower for host in THIRD_PARTY_NOISE_HOSTS):
        return
    sink.append(msg.text)


def scroll_and_wait_for_images(page: Any, timeout_ms: int = 5000) -> None:
    """Scroll visible <img> elements into view so lazy images load, wait briefly, and reset scroll."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    count = int(page.evaluate("() => document.querySelectorAll('img').length"))
    for idx in range(count):
        page.evaluate(
            "idx => { const el = document.querySelectorAll('img')[idx]; if (el) el.scrollIntoView({ behavior: 'instant', block: 'center' }); }",
            idx,
        )
        rem_sec = deadline - time.monotonic()
        if rem_sec <= 0:
            break
        remaining_ms = max(250, int(rem_sec * 1000))
        try:
            page.wait_for_function(
                """idx => {
                    const el = document.querySelectorAll('img')[idx];
                    if (!el) return true;
                    const style = window.getComputedStyle(el);
                    if (style.display === 'none' || style.visibility === 'hidden') return true;
                    if (typeof el.checkVisibility === 'function' && !el.checkVisibility()) return true;
                    return el.complete;
                }""",
                arg=idx,
                timeout=remaining_ms,
            )
        except Exception:
            pass
    page.evaluate("() => window.scrollTo({ top: 0, left: 0, behavior: 'instant' })")


def parse_junit_xml_records(
    junit_path: Path,
) -> tuple[int, int, int, int, int, list[dict[str, str]]]:
    """Parse a JUnit XML file without pulling in Pydantic or LangGraph dependencies."""
    if not junit_path.is_file():
        return 0, 0, 0, 0, 0, []

    try:
        tree = ET.parse(junit_path)
    except (ET.ParseError, OSError) as exc:
        return (
            0,
            0,
            0,
            1,
            0,
            [
                {
                    "test_name": "junit_parse_error",
                    "message": f"Malformed or unreadable JUnit XML ({junit_path.name}): {exc}",
                }
            ],
        )
    root = tree.getroot()
    suites = root.findall(".//testsuite") if root.tag != "testsuite" else [root]

    def _safe_attrib_int(attrib: dict[str, str], key: str) -> int:
        try:
            return int(attrib.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0

    total = failed = errors = skipped = 0
    failures: list[dict[str, str]] = []

    for suite in suites:
        total += _safe_attrib_int(suite.attrib, "tests")
        failed += _safe_attrib_int(suite.attrib, "failures")
        errors += _safe_attrib_int(suite.attrib, "errors")
        skipped += _safe_attrib_int(suite.attrib, "skipped")

        for testcase in suite.findall("testcase"):
            name = testcase.attrib.get("name", "unknown")
            for tag in ("failure", "error"):
                elem = testcase.find(tag)
                if elem is not None:
                    head_msg = (elem.attrib.get("message") or "").strip()
                    body_txt = (elem.text or "").strip()
                    if head_msg and body_txt:
                        msg = body_txt if head_msg in body_txt else f"{head_msg}\n{body_txt}"
                    else:
                        msg = body_txt or head_msg
                    failures.append({"test_name": name, "message": msg[:2000]})

    passed = max(0, total - failed - errors - skipped)
    return total, passed, failed, errors, skipped, failures


def collect_agentic_failures(
    execution: dict[str, Any] | None,
    triage: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Merge Phase 2A execution failures with triage findings by test name."""
    triage_dict = triage if isinstance(triage, dict) else {}
    exec_dict = execution if isinstance(execution, dict) else {}

    findings_by_name: dict[str, dict[str, Any]] = {}
    raw_findings = triage_dict.get("findings")
    if isinstance(raw_findings, list):
        for finding in raw_findings:
            if not isinstance(finding, dict):
                continue
            name = str(finding.get("test_name") or "").strip()
            if name:
                findings_by_name[name] = finding

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_failures = exec_dict.get("failures")
    if isinstance(raw_failures, list):
        for failure in raw_failures:
            if not isinstance(failure, dict):
                continue
            name = str(failure.get("test_name") or "unknown").strip()
            seen.add(name)
            finding = findings_by_name.get(name) or findings_by_name.get(name.split("[", 1)[0]) or {}
            if finding.get("test_name"):
                seen.add(str(finding["test_name"]).strip())
            merged.append(
                {
                    "test_name": name,
                    "message": str(failure.get("message") or ""),
                    "classification": finding.get("classification"),
                    "severity": finding.get("severity"),
                    "root_cause": finding.get("root_cause"),
                }
            )

    seen_bases = {s.split("[", 1)[0] for s in seen}
    for name, finding in findings_by_name.items():
        if name in seen:
            continue
        # Only fall back to base-name dedup when the triage finding omitted the [...] suffix;
        # distinct parametrized findings like test_foo[b] must not be dropped when test_foo[a] failed.
        if "[" not in name and name in seen_bases:
            continue
        merged.append(
            {
                "test_name": name,
                "message": "",
                "classification": finding.get("classification"),
                "severity": finding.get("severity"),
                "root_cause": finding.get("root_cause"),
            }
        )
    return merged
