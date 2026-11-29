from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from agentic_qa.models import ExecutionResult, FailureDetail, QAState


SENSITIVE_ENV_KEYS = frozenset(
    {
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
    }
)


def build_sandboxed_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of *base_env* stripped of API keys and GitHub tokens."""
    source = os.environ if base_env is None else base_env
    return {
        k: v
        for k, v in source.items()
        if k not in SENSITIVE_ENV_KEYS and not k.endswith("_TOKEN")
    }


def _parse_junit_xml(junit_path: Path) -> tuple[int, int, int, int, int, list[FailureDetail]]:
    if not junit_path.is_file():
        return 0, 0, 0, 0, 0, []

    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites = root.findall(".//testsuite") if root.tag != "testsuite" else [root]

    total = passed = failed = errors = skipped = 0
    failures: list[FailureDetail] = []

    for suite in suites:
        suite_tests = int(suite.attrib.get("tests", 0))
        suite_failures = int(suite.attrib.get("failures", 0))
        suite_errors = int(suite.attrib.get("errors", 0))
        suite_skipped = int(suite.attrib.get("skipped", 0))
        total += suite_tests
        failed += suite_failures
        errors += suite_errors
        skipped += suite_skipped

        for testcase in suite.findall("testcase"):
            name = testcase.attrib.get("name", "unknown")
            for tag in ("failure", "error"):
                elem = testcase.find(tag)
                if elem is not None:
                    msg = elem.attrib.get("message") or (elem.text or "").strip()
                    failures.append(FailureDetail(test_name=name, message=msg[:2000]))

    passed = max(0, total - failed - errors - skipped)
    return total, passed, failed, errors, skipped, failures


def run_sandboxed_pytest(
    test_file: Path,
    base_url: str,
    output_dir: Path,
    stop_on_first_failure: bool = False,
    use_conftest: bool = False,
) -> ExecutionResult:
    """Execute *test_file* via pytest in a credential-scrubbed subprocess."""
    output_dir.mkdir(parents=True, exist_ok=True)
    junit_path = output_dir / "junit.xml"
    pw_output_dir = output_dir / "playwright-results"

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(test_file),
        "-v",
        *([] if use_conftest else ["--noconftest"]),
        *(["-x"] if stop_on_first_failure else []),
        "--base-url",
        base_url,
        "--junitxml",
        str(junit_path),
        "--output",
        str(pw_output_dir),
        "--tracing",
        "retain-on-failure",
        "--screenshot",
        "only-on-failure",
    ]

    started = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=build_sandboxed_env(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    duration = round(time.monotonic() - started, 2)

    total, passed, failed, errors, skipped, failures = _parse_junit_xml(junit_path)
    return ExecutionResult(
        exit_code=proc.returncode,
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        duration_seconds=duration,
        test_file_path=str(test_file),
        junit_xml_path=str(junit_path),
        stdout=proc.stdout[-8000:],
        stderr=proc.stderr[-4000:],
        failures=failures,
    )


def executor_node(state: QAState) -> QAState:
    """LangGraph Executor node: runs generated pytest file in a sandboxed subprocess."""
    out_dir = Path(state["output_dir"])
    result = run_sandboxed_pytest(
        test_file=Path(state["generated_test_path"]),
        base_url=state["base_url"],
        output_dir=out_dir,
    )
    result_dict = result.model_dump()
    (out_dir / "execution.json").write_text(
        json.dumps(result_dict, indent=2), encoding="utf-8"
    )
    return {"execution": result_dict}
