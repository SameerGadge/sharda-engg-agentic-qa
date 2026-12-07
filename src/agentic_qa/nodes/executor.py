from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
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


def _run_streaming_pytest(cmd: list[str], env: dict[str, str], timeout: int = 180) -> tuple[int, str, str]:
    """Run pytest while streaming combined stdout/stderr lines to the terminal."""
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        proc.kill()

    timer = threading.Timer(float(timeout), _on_timeout)
    timer.start()
    lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            print(f"  | {line}", end="", flush=True)
        returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.stdout is not None:
            proc.stdout.close()

    full_out = "".join(lines)
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output=full_out)
    return returncode, full_out, ""


def run_sandboxed_pytest(
    test_file: Path,
    base_url: str,
    output_dir: Path,
    stop_on_first_failure: bool = False,
    use_conftest: bool = False,
    stream_output: bool = False,
    headed: bool = False,
    slow_mo: int = 0,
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
        *(["--headed"] if headed else []),
        *(["--slowmo", str(slow_mo)] if slow_mo > 0 else []),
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
    env = build_sandboxed_env()
    if stream_output:
        returncode, raw_stdout, raw_stderr = _run_streaming_pytest(cmd, env=env, timeout=180)
    else:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        returncode, raw_stdout, raw_stderr = proc.returncode, proc.stdout, proc.stderr
    duration = round(time.monotonic() - started, 2)

    total, passed, failed, errors, skipped, failures = _parse_junit_xml(junit_path)
    return ExecutionResult(
        exit_code=returncode,
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        duration_seconds=duration,
        test_file_path=str(test_file),
        junit_xml_path=str(junit_path),
        stdout=raw_stdout[-8000:],
        stderr=raw_stderr[-4000:],
        failures=failures,
    )


def executor_node(state: QAState) -> QAState:
    """LangGraph Executor node: runs generated pytest file in a sandboxed subprocess."""
    out_dir = Path(state["output_dir"])
    result = run_sandboxed_pytest(
        test_file=Path(state["generated_test_path"]),
        base_url=state["base_url"],
        output_dir=out_dir,
        stream_output=bool(state.get("stream_output", False)),
        headed=bool(state.get("headed", False)),
        slow_mo=int(state.get("slow_mo") or 0),
    )
    result_dict = result.model_dump()
    (out_dir / "execution.json").write_text(
        json.dumps(result_dict, indent=2), encoding="utf-8"
    )
    return {"execution": result_dict}
