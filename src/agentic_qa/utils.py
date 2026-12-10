from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import time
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
        "playwright",
        "playwright.async_api",
        "playwright.sync_api",
        "pytest",
        "re",
        "string",
        "typing",
        "unicodedata",
        "urllib.parse",
    }
)

# Restrict `from <mod> import <sym>` on stdlib modules that re-export dangerous internals
# (e.g., `typing.sys`, `typing.io`, `collections._sys`, `json.codecs`).
ALLOWED_STDLIB_IMPORT_SYMBOLS: dict[str, frozenset[str]] = {
    "__future__": frozenset({"annotations"}),
    "collections": frozenset({"Counter", "OrderedDict", "defaultdict", "deque", "namedtuple"}),
    "datetime": frozenset({"date", "datetime", "time", "timedelta", "timezone"}),
    "json": frozenset({"JSONDecodeError", "dumps", "loads"}),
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
        "builtins",
        "codecs",
        "http",
        "importlib",
        "inspect",
        "io",
        "operator",
        "os",
        "pathlib",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "_sys",
        "types",
        "urllib",
    }
)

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
        "cache",
        "capfd",
        "caplog",
        "capsys",
        "monkeypatch",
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


def find_unsafe_python_issues(
    code: str,
    *,
    extra_allowed_imports: frozenset[str] = frozenset(),
) -> list[str]:
    """Return security issues for disallowed imports, builtins, or sandbox escapes in Python *code*."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    allowed_imports = ALLOWED_GENERATED_IMPORTS | extra_allowed_imports
    issues: list[str] = []

    # Track aliases of imported stdlib modules so `import typing as t; t.sys` is caught.
    stdlib_aliases: dict[str, str] = {}
    # Allow only literal 2- or 3-arg `getattr(obj, "safe_attr"[, default])` calls.
    safe_getattr_func_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ALLOWED_STDLIB_IMPORT_SYMBOLS:
                    bound = (alias.asname or alias.name).split(".", 1)[0]
                    stdlib_aliases[bound] = alias.name
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if (
                len(node.args) in {2, 3}
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and not node.args[1].value.startswith("__")
                and node.args[1].value not in BLOCKED_FRAME_ATTRS
                and node.args[1].value not in BLOCKED_MODULE_ATTRS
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
            elif mod in ALLOWED_STDLIB_IMPORT_SYMBOLS and mod not in extra_allowed_imports:
                allowed_syms = ALLOWED_STDLIB_IMPORT_SYMBOLS[mod]
                for alias in node.names:
                    if alias.name == "*" or alias.name not in allowed_syms:
                        issues.append(
                            f"Line {node.lineno}: Disallowed import `from {mod} import {alias.name}` in generated test code."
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
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "goto":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.strip().lower().startswith("file:")
                ):
                    issues.append(
                        f"Line {node.lineno}: Disallowed `file:` navigation in `.goto()` in generated test code."
                    )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in BLOCKED_CALL_NAMES:
                # Avoid duplicating if already reported directly via ast.Call above? Check parentless:
                # Reporting via Name when aliased (e.g. `f = open`) ensures bypasses cannot slip through.
                issues.append(
                    f"Line {node.lineno}: Disallowed builtin reference `{node.id}` in generated test code."
                )
            elif node.id == "getattr" and id(node) not in safe_getattr_func_ids:
                issues.append(
                    f"Line {node.lineno}: Disallowed dynamic/aliased `getattr` reference in generated test code."
                )
        elif isinstance(node, ast.Attribute):
            if (
                node.attr.startswith("__")
                and node.attr.endswith("__")
                and node.attr not in ALLOWED_DUNDER_ATTRS
            ) or node.attr in BLOCKED_FRAME_ATTRS:
                issues.append(
                    f"Line {node.lineno}: Disallowed attribute access `.{node.attr}` in generated test code."
                )
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id in stdlib_aliases
                and node.attr in BLOCKED_MODULE_ATTRS
            ):
                issues.append(
                    f"Line {node.lineno}: Disallowed stdlib internal access `{node.value.id}.{node.attr}` in generated test code."
                )
            elif (
                node.attr in {"request", "urlopen"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "urllib"
            ):
                issues.append(
                    f"Line {node.lineno}: Disallowed network access via `urllib.{node.attr}` in generated test code."
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            all_args = [
                *(arg.arg for arg in node.args.posonlyargs),
                *(arg.arg for arg in node.args.args),
                *(arg.arg for arg in node.args.kwonlyargs),
            ]
            for arg_name in all_args:
                if arg_name in BLOCKED_PYTEST_FIXTURES:
                    issues.append(
                        f"Line {node.lineno}: Disallowed pytest fixture `{arg_name}` in generated test `{node.name}`."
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
                    if head_msg and body_txt and body_txt != head_msg and head_msg not in body_txt:
                        msg = f"{head_msg}\n{body_txt}"
                    else:
                        msg = head_msg or body_txt
                    failures.append({"test_name": name, "message": msg[:2000]})

    passed = max(0, total - failed - errors - skipped)
    return total, passed, failed, errors, skipped, failures


def collect_agentic_failures(
    execution: dict[str, Any] | None,
    triage: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Merge Phase 2A execution failures with triage findings by test name."""
    findings_by_name: dict[str, dict[str, Any]] = {}
    for finding in (triage or {}).get("findings") or []:
        name = str(finding.get("test_name") or "").strip()
        if name:
            findings_by_name[name] = finding

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for failure in (execution or {}).get("failures") or []:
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
