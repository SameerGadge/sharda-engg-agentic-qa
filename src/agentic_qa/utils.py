from __future__ import annotations

import ast
from datetime import timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
from urllib.parse import urlparse
import xml.etree.ElementTree as ET


LIVE_SITE_URL = "https://sharda-engg.in"
IST = timezone(timedelta(hours=5, minutes=30))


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
        "dataclasses",
        "datetime",
        "functools",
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
        "urllib",
        "urllib.parse",
    }
)

BLOCKED_CALL_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "open",
        "vars",
    }
)

BLOCKED_DUNDER_ATTRS = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__code__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__subclasses__",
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
            elif mod == "urllib":
                for alias in node.names:
                    if alias.name != "parse":
                        issues.append(
                            f"Line {node.lineno}: Disallowed import `from urllib import {alias.name}`; only `urllib.parse` is allowed."
                        )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALL_NAMES:
                    issues.append(
                        f"Line {node.lineno}: Disallowed builtin call `{node.func.id}()` in generated test code."
                    )
                elif node.func.id in {"getattr", "setattr", "delattr"}:
                    is_safe_attr = (
                        len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                        and not node.args[1].value.startswith("__")
                    )
                    if not is_safe_attr:
                        issues.append(
                            f"Line {node.lineno}: Disallowed dynamic/dunder `{node.func.id}()` call in generated test code."
                        )
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_DUNDER_ATTRS:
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

    return issues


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


def record_first_party_console_error(msg: Any, base_url: str, sink: list[str]) -> None:
    """Append Playwright console errors that originate from the first-party site."""
    if msg.type != "error":
        return
    loc_url = (msg.location or {}).get("url", "")
    if loc_url and not is_first_party_url(loc_url, base_url):
        return
    text_lower = str(msg.text or "").lower()
    if not loc_url and any(
        host in text_lower for host in ("google.com", "gstatic.com", "googleapis.com", "cloudflare")
    ):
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
        remaining_ms = max(250, int((deadline - time.monotonic()) * 1000))
        try:
            page.wait_for_function(
                """idx => {
                    const el = document.querySelectorAll('img')[idx];
                    if (!el) return true;
                    const style = window.getComputedStyle(el);
                    if (style.display === 'none' || style.visibility === 'hidden') return true;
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

    total = failed = errors = skipped = 0
    failures: list[dict[str, str]] = []

    for suite in suites:
        total += int(suite.attrib.get("tests", 0))
        failed += int(suite.attrib.get("failures", 0))
        errors += int(suite.attrib.get("errors", 0))
        skipped += int(suite.attrib.get("skipped", 0))

        for testcase in suite.findall("testcase"):
            name = testcase.attrib.get("name", "unknown")
            for tag in ("failure", "error"):
                elem = testcase.find(tag)
                if elem is not None:
                    msg = elem.attrib.get("message") or (elem.text or "").strip()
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
