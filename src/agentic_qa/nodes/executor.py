from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from agentic_qa.models import ExecutionResult, FailureDetail, QAState
from agentic_qa.utils import atomic_write_text, find_unsafe_python_issues, parse_junit_xml_records


ALLOWED_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LANG",
        "TZ",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "DBUS_SESSION_BUS_ADDRESS",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "PYTHONDONTWRITEBYTECODE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "QA_FAST_TIMEOUT_MS",
        "PWDEBUG",
        "CI",
        "GITHUB_ACTIONS",
        "RUNNER_TEMP",
        "RUNNER_OS",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
    }
)
ALLOWED_ENV_PREFIXES = ("LC_", "PLAYWRIGHT_")
SENSITIVE_ENV_SUBSTRINGS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "CREDENTIAL")


def build_sandboxed_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a minimal allowlisted copy of *base_env* stripped of credentials and tokens."""
    source = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for k, v in source.items():
        upper = k.upper()
        if any(marker in upper for marker in SENSITIVE_ENV_SUBSTRINGS):
            continue
        if k in ALLOWED_ENV_KEYS or k.startswith(ALLOWED_ENV_PREFIXES):
            clean[k] = v
    return clean


def _default_playwright_browsers_path() -> str | None:
    """Resolve the host's default ms-playwright browser cache path before isolating HOME."""
    existing = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if existing:
        return existing
    home = Path.home()
    candidates = [
        home / "Library" / "Caches" / "ms-playwright",  # macOS
        home / ".cache" / "ms-playwright",  # Linux
        home / "AppData" / "Local" / "ms-playwright",  # Windows
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)
    return None


def _build_pytest_cmd(
    *,
    target_test: Path,
    base_url: str,
    junit_path: Path,
    pw_output_dir: Path,
    use_conftest: bool,
    stop_on_first_failure: bool,
    headed: bool,
    slow_mo: int,
    empty_ini_path: Path | None = None,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pytest",
        str(target_test),
        "-v",
        *(
            []
            if use_conftest
            else [
                "--noconftest",
                *(["-c", str(empty_ini_path)] if empty_ini_path is not None else []),
                "-W",
                "ignore:Session-scoped fixtures defined as instance methods are deprecated:pytest.PytestRemovedIn10Warning",
            ]
        ),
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


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate *proc* and any child Playwright/Chromium processes in its session."""
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _run_pytest_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    stream_output: bool = False,
    timeout: int = 180,
) -> tuple[int, str, str]:
    """Run pytest in an isolated process group, killing all children cleanly on timeout."""
    popen_kwargs: dict[str, object] = {
        "env": env,
        "cwd": str(cwd) if cwd is not None else None,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT if stream_output else subprocess.PIPE,
        "text": True,
        "bufsize": 1 if stream_output else -1,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]

    if not stream_output:
        try:
            raw_stdout, raw_stderr = proc.communicate(timeout=timeout)
            return proc.returncode, _coerce_text(raw_stdout), _coerce_text(raw_stderr)
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            try:
                out_tail, err_tail = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out_tail, err_tail = "", ""
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=timeout,
                output=_coerce_text(exc.output) + _coerce_text(out_tail),
                stderr=_coerce_text(exc.stderr) + _coerce_text(err_tail),
            ) from None
        except BaseException:
            _kill_process_group(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise

    lines: list[str] = []

    def _drain_stdout() -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                lines.append(line)
                print(f"  | {line}", end="", flush=True)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        reader.join(timeout=2.0)
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                proc.stdout.close()
            except OSError:
                pass
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=timeout,
            output="".join(lines),
        ) from None
    except BaseException:
        _kill_process_group(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        reader.join(timeout=2.0)
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                proc.stdout.close()
            except OSError:
                pass
        raise
    finally:
        reader.join(timeout=2.0)
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                proc.stdout.close()
            except OSError:
                pass

    return returncode, "".join(lines), ""


def _parse_junit_xml(junit_path: Path) -> tuple[int, int, int, int, int, list[FailureDetail]]:
    total, passed, failed, errors, skipped, records = parse_junit_xml_records(junit_path)
    failures = [FailureDetail(**rec) for rec in records]
    return total, passed, failed, errors, skipped, failures


def run_sandboxed_pytest(
    test_file: Path,
    base_url: str,
    output_dir: Path,
    stop_on_first_failure: bool = False,
    use_conftest: bool = False,
    stream_output: bool = False,
    headed: bool = False,
    slow_mo: int = 0,
    enforce_ast_safety: bool = True,
    timeout: int = 180,
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> ExecutionResult:
    """Execute *test_file* via pytest in a credential-scrubbed subprocess."""
    output_dir.mkdir(parents=True, exist_ok=True)
    test_file_resolved = test_file.resolve()
    junit_path = (output_dir / "junit.xml").resolve()
    pw_output_dir = (output_dir / "playwright-results").resolve()
    # Always remove stale JUnit XML so crashes/timeouts never reuse an older run's results.
    junit_path.unlink(missing_ok=True)

    if enforce_ast_safety and test_file_resolved.is_file():
        code_text = test_file_resolved.read_text(encoding="utf-8")
        unsafe_issues = find_unsafe_python_issues(code_text)
        if unsafe_issues:
            msg = "SecurityError: Refused to execute unsafe generated test code:\n" + "\n".join(
                f"- {issue}" for issue in unsafe_issues
            )
            return ExecutionResult(
                exit_code=1,
                total=0,
                passed=0,
                failed=0,
                errors=1,
                skipped=0,
                duration_seconds=0.0,
                test_file_path=str(test_file),
                junit_xml_path=str(junit_path),
                stdout="",
                stderr=msg[-4000:],
                failures=[FailureDetail(test_name="security_policy", message=msg[:2000])],
            )

    started = time.monotonic()
    env = build_sandboxed_env()
    if extra_env:
        env.update(extra_env)
    isolate_generated = not use_conftest
    cwd_ctx = (
        tempfile.TemporaryDirectory(prefix="sharda_exec_cwd_")
        if isolate_generated
        else nullcontext(None)
    )
    try:
        with cwd_ctx as tmp_cwd:
            target_test = test_file_resolved
            empty_ini: Path | None = None
            run_cwd = cwd
            if tmp_cwd is not None:
                tmp_root = Path(tmp_cwd)
                run_cwd = tmp_root
                # Isolate generated test from repo root (`__file__`), pyproject.toml, and host HOME.
                if test_file_resolved.is_file():
                    target_test = tmp_root / test_file_resolved.name
                    shutil.copy2(test_file_resolved, target_test)
                empty_ini = tmp_root / "pytest_sandbox.ini"
                empty_ini.write_text("[pytest]\n", encoding="utf-8")
                pw_cache = _default_playwright_browsers_path()
                if pw_cache:
                    env["PLAYWRIGHT_BROWSERS_PATH"] = pw_cache
                isolated_home = tmp_root / "sandbox_home"
                isolated_home.mkdir(exist_ok=True)
                env["HOME"] = str(isolated_home)
                env.pop("PYTHONPATH", None)

            cmd = _build_pytest_cmd(
                target_test=target_test,
                base_url=base_url,
                junit_path=junit_path,
                pw_output_dir=pw_output_dir,
                use_conftest=use_conftest,
                stop_on_first_failure=stop_on_first_failure,
                headed=headed,
                slow_mo=slow_mo,
                empty_ini_path=empty_ini,
            )
            returncode, raw_stdout, raw_stderr = _run_pytest_subprocess(
                cmd,
                env=env,
                cwd=run_cwd,
                stream_output=stream_output,
                timeout=timeout,
            )
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - started, 2)
        raw_stdout = exc.output if isinstance(exc.output, str) else ""
        raw_stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        timeout_msg = f"Sandboxed pytest execution timed out after {timeout}s."
        return ExecutionResult(
            exit_code=124,
            total=0,
            passed=0,
            failed=0,
            errors=1,
            skipped=0,
            duration_seconds=duration,
            test_file_path=str(test_file),
            junit_xml_path=str(junit_path),
            stdout=raw_stdout[-8000:],
            stderr=(raw_stderr + ("\n" if raw_stderr else "") + timeout_msg)[-4000:],
            failures=[FailureDetail(test_name="execution_timeout", message=timeout_msg)],
        )

    duration = round(time.monotonic() - started, 2)
    total, passed, failed, errors, skipped, failures = _parse_junit_xml(junit_path)
    if returncode != 0 and total == 0 and failed == 0 and errors == 0:
        errors = 1
        crash_detail = (
            raw_stderr or raw_stdout or f"pytest exited with code {returncode} without writing JUnit XML."
        ).strip()
        failures = [FailureDetail(test_name="pytest_crash", message=crash_detail[-2000:])]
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
        enforce_ast_safety=True,
    )
    result_dict = result.model_dump()
    atomic_write_text(out_dir / "execution.json", json.dumps(result_dict, indent=2))
    return {"execution": result_dict}
