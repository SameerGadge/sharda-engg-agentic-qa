from __future__ import annotations

from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse
import xml.etree.ElementTree as ET


def is_first_party_url(url: str, base_url: str) -> bool:
    """Return True if *url* belongs to the same hostname as *base_url*."""
    if not url:
        return False
    parsed = urlparse(url)
    base_parsed = urlparse(base_url)
    if parsed.scheme in {"data", "blob", "about"}:
        return False
    return parsed.hostname == base_parsed.hostname


def record_first_party_console_error(msg: Any, base_url: str, sink: list[str]) -> None:
    """Append Playwright console errors that originate from the first-party site."""
    if msg.type != "error":
        return
    loc_url = (msg.location or {}).get("url", "")
    if loc_url and not is_first_party_url(loc_url, base_url):
        return
    if not loc_url and any(
        host in msg.text for host in ("google.com", "gstatic.com", "googleapis.com", "cloudflare")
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

    tree = ET.parse(junit_path)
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

    for name, finding in findings_by_name.items():
        if name in seen or name.split("[", 1)[0] in {s.split("[", 1)[0] for s in seen}:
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
