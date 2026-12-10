from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_qa import cli
from agentic_qa import llm as qa_llm
from agentic_qa import models as qa_models
from agentic_qa.graph import build_phase2a_graph
from agentic_qa.nodes.executor import build_sandboxed_env, run_sandboxed_pytest
from agentic_qa.nodes.explorer import explore_site
from agentic_qa.nodes.reporter import reporter_node
from agentic_qa.nodes.triager import triager_node
from agentic_qa.server import serve_fixtures
from agentic_qa.utils import is_first_party_url


def test_is_first_party_url() -> None:
    assert is_first_party_url("http://127.0.0.1:8000/script.js", "http://127.0.0.1:8000") is True
    assert is_first_party_url("http://localhost:8000/style.css", "http://localhost:8000") is True
    assert is_first_party_url("https://maps.google.com/", "https://sharda-engg.in") is False
    assert is_first_party_url("data:image/png;base64,abc", "http://127.0.0.1:8000") is False


def test_triager_prevents_issue_for_script_errors(tmp_path: Path) -> None:
    fake_report = qa_models.TriageReport(
        overall_status="issues_found",
        summary="Generated script used wrong method.",
        findings=[
            qa_models.TriagedFinding(
                test_name="test_advisory_example",
                classification="test_flaky_or_broken_script",
                severity="medium",
                root_cause="Wrong assertion syntax",
                suggested_fix="Use snake_case",
            )
        ],
        should_open_issue=True,
    )
    fake_structured = SimpleNamespace(invoke=lambda _prompt, **_kw: fake_report)
    fake_llm = SimpleNamespace(with_structured_output=lambda _cls: fake_structured)
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=fake_llm):
        out = triager_node(
            {
                "output_dir": str(tmp_path),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "execution": {"exit_code": 1, "failed": 1, "errors": 0},
                "generated_test_code": "def test_x(): pass",
            }
        )
    assert out["triage"]["should_open_issue"] is False


def test_sandboxed_env_strips_tokens_and_keys() -> None:
    dirty = {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PLAYWRIGHT_BROWSERS_PATH": "/tmp/pw",
        "PLAYWRIGHT_API_KEY": "secret_pw_key",
        "QA_FAST_TIMEOUT_MS": "3000",
        "GITHUB_TOKEN": "ghp_secret",
        "GH_TOKEN": "gho_secret",
        "GEMINI_API_KEY": "AIza_secret",
        "GOOGLE_API_KEY": "AIza_secret2",
        "OPENAI_API_KEY": "sk-secret",
        "AWS_SECRET_ACCESS_KEY": "aws_secret",
        "DB_PASSWORD": "pw",
        "SSH_AUTH_SOCK": "/tmp/ssh.sock",
        "CUSTOM_API_TOKEN": "tok_secret",
        "UNRELATED_HOST_VAR": "drop_me",
    }
    clean = build_sandboxed_env(dirty)
    assert clean == {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PLAYWRIGHT_BROWSERS_PATH": "/tmp/pw",
        "QA_FAST_TIMEOUT_MS": "3000",
    }


def test_cli_refuses_non_local_url_without_flag() -> None:
    rc = cli.main(["--base-url", "https://sharda-engg.in", "--explore-only"])
    assert rc == 2


def test_cli_target_selects_fixtures_or_live(tmp_path: Path) -> None:
    with patch("agentic_qa.cli.explorer_node") as mock_exp:
        mock_exp.return_value = {"inventory": {"mobile_metrics": {}}}

        rc_default = cli.main(["--explore-only", "--output-dir", str(tmp_path / "default")])
        assert rc_default == 0
        assert mock_exp.call_args[0][0]["base_url"].startswith("http://127.0.0.1:")

        rc_live_flag = cli.main(["--live", "--explore-only", "--output-dir", str(tmp_path / "live_flag")])
        assert rc_live_flag == 0
        assert mock_exp.call_args[0][0]["base_url"] == cli.LIVE_SITE_URL

        rc_live = cli.main(["--target", "live", "--explore-only", "--output-dir", str(tmp_path / "live")])
        assert rc_live == 0
        assert mock_exp.call_args[0][0]["base_url"] == cli.LIVE_SITE_URL

        rc_fix = cli.main(["--target", "fixtures", "--explore-only", "--output-dir", str(tmp_path / "fix")])
        assert rc_fix == 0
        assert mock_exp.call_args[0][0]["base_url"].startswith("http://127.0.0.1:")

    assert cli.main(["--live", "--target", "fixtures", "--explore-only"]) == 2
    assert cli.main(["--live", "--base-url", "http://127.0.0.1:8000", "--explore-only"]) == 2


def test_explorer_and_sandboxed_executor_against_fixtures(tmp_path: Path) -> None:
    with serve_fixtures("fixtures") as base_url:
        inventory = explore_site(base_url)
        assert inventory.title == "Sharda Engineering Works, Nagpur | Machining and Auto Repair"
        assert inventory.unresolved_hash_anchors == []
        assert not inventory.mobile_metrics.has_horizontal_overflow
        assert not inventory.first_party_console_errors
        assert not inventory.first_party_http_errors
        assert len(inventory.forms) == 1
        assert inventory.forms[0].form_id == "enquiry-form"

        # Verify sandboxed pytest execution on a minimal generated test
        test_file = tmp_path / "test_sample.py"
        test_file.write_text(
            "from playwright.sync_api import Page, expect\n\n"
            "def test_advisory_footer_year(page: Page, base_url: str) -> None:\n"
            "    page.goto(base_url, wait_until='load')\n"
            "    expect(page.locator('#year')).not_to_be_empty()\n",
            encoding="utf-8",
        )
        result = run_sandboxed_pytest(
            test_file=test_file,
            base_url=base_url,
            output_dir=tmp_path / "exec_out",
        )
        assert result.exit_code == 0
        assert result.total == 1
        assert result.passed == 1
        assert result.failed == 0


def test_reporter_and_graph_compilation(tmp_path: Path) -> None:
    graph = build_phase2a_graph()
    assert set(graph.nodes.keys()) >= {
        "explorer",
        "planner",
        "writer",
        "executor",
        "triager",
        "reporter",
    }

    plan = qa_models.TestPlan(
        target_url="http://127.0.0.1:8000",
        summary="Advisory checks",
        cases=[
            {
                "id": "footer-year",
                "title": "Footer year renders",
                "category": "functional",
                "priority": "low",
                "steps": ["Load page", "Check #year"],
                "expected_outcome": "#year shows current year",
                "selectors": ["#year"],
            }
        ],
    )
    execution = qa_models.ExecutionResult(
        exit_code=0,
        total=1,
        passed=1,
        failed=0,
        errors=0,
        skipped=0,
        duration_seconds=1.2,
        test_file_path=str(tmp_path / "test_gen.py"),
        junit_xml_path=str(tmp_path / "junit.xml"),
        stdout="1 passed",
        stderr="",
    )
    triage = qa_models.TriageReport(
        overall_status="healthy",
        summary="All advisory checks passed.",
        findings=[],
        should_open_issue=False,
    )

    with patch("agentic_qa.nodes.reporter._publish_github_issue") as mock_pub:
        out = reporter_node(
            {
                "base_url": "http://127.0.0.1:8000",
                "output_dir": str(tmp_path),
                "publish_issue": True,
                "plan": plan.model_dump(),
                "execution": execution.model_dump(),
                "triage": triage.model_dump(),
            }
        )
        mock_pub.assert_not_called()

    assert Path(out["report_path"]).is_file()
    assert Path(out["issue_draft_path"]).is_file()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_status"] == "healthy"
    assert summary["should_open_issue"] is False


def test_cli_streaming_and_headed_flags(tmp_path: Path, capsys) -> None:
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(qa_models.QAState)
    graph.add_node(
        "explorer",
        lambda _s: {
            "inventory": {
                "title": "Demo",
                "nav_links": [],
                "forms": [],
                "media": [],
                "mobile_metrics": {"has_horizontal_overflow": False},
            }
        },
    )
    graph.add_edge(START, "explorer")
    graph.add_edge("explorer", END)
    app = graph.compile()

    final = cli._stream_graph(app, {"base_url": "http://127.0.0.1:8000"}, verbose=True)
    captured = capsys.readouterr().out
    assert "[explorer] starting..." in captured
    assert "[explorer] completed in " in captured
    assert "title='Demo'" in captured
    assert final["inventory"]["title"] == "Demo"

    with patch("agentic_qa.cli.explorer_node") as mock_exp:
        mock_exp.return_value = {"inventory": {"mobile_metrics": {}}}
        rc = cli.main(
            [
                "--target",
                "live",
                "--explore-only",
                "--headed",
                "--slowmo",
                "250",
                "--quiet",
                "--output-dir",
                str(tmp_path / "live"),
            ]
        )
        assert rc == 0
        passed_state = mock_exp.call_args[0][0]
        assert passed_state["headed"] is True
        assert passed_state["slow_mo"] == 250
        assert passed_state["stream_output"] is False


def test_run_sandboxed_pytest_streams_output(tmp_path: Path, capsys) -> None:
    test_file = tmp_path / "test_stream_ok.py"
    test_file.write_text("def test_ok() -> None:\n    assert 1 + 1 == 2\n", encoding="utf-8")

    result = run_sandboxed_pytest(
        test_file=test_file,
        base_url="http://127.0.0.1:8000",
        output_dir=tmp_path / "exec_stream",
        stream_output=True,
    )
    captured = capsys.readouterr().out
    assert "  | " in captured
    assert "test_ok PASSED" in captured
    assert result.exit_code == 0
    assert result.passed == 1
    assert "1 passed" in result.stdout


def test_build_gemini_llm_loads_dotenv_before_resolving_model(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def fake_load_dotenv() -> bool:
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-from-dotenv")
        return True

    with (
        patch.object(qa_llm, "load_dotenv", side_effect=fake_load_dotenv),
        patch.object(qa_llm, "ChatGoogleGenerativeAI") as mock_chat,
    ):
        qa_llm.build_gemini_llm()

    mock_chat.assert_called_once()
    assert mock_chat.call_args.kwargs["model"] == "gemini-custom-from-dotenv"
    assert mock_chat.call_args.kwargs["google_api_key"] == "test-key"

    from agentic_qa import model_rotation

    model_rotation.reset_model_rotation()
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash,gemini-3.6-flash,gemini-3.5-flash-lite")
    seen_models: list[str] = []
    with (
        patch.object(qa_llm, "load_dotenv", return_value=True),
        patch.object(qa_llm, "ChatGoogleGenerativeAI", side_effect=lambda **kw: seen_models.append(kw["model"])),
    ):
        for _ in range(4):
            qa_llm.build_gemini_llm()
        qa_llm.build_gemini_llm(model_name="gemini-3.6-flash")
    assert seen_models == [
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
    ]


def test_writer_sanitizer_normalizes_camel_case_and_repairs_lambda(tmp_path: Path) -> None:
    from agentic_qa.nodes.writer import (
        _find_script_issues,
        _normalize_playwright_assertions,
        writer_node,
    )

    normalized = _normalize_playwright_assertions(
        "expect(loc).toHave_count(3)\nexpect(loc).toBeVisible()\nexpect(loc).not_toHaveText('x')"
    )
    assert "to_have_count(3)" in normalized
    assert "to_be_visible()" in normalized
    assert "not_to_have_text('x')" in normalized

    bad_code = (
        "from playwright.sync_api import Page, expect\n"
        "def test_advisory_imgs(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    expect(page.locator('img').first).to_have_attribute('alt', lambda v: v is not None)\n"
    )
    issues = _find_script_issues(bad_code)
    assert any("lambda" in msg for msg in issues)

    hollow_wa = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_wa(page: Page, base_url: str) -> None:\n"
        "    page.add_init_script('window.__openedWindows = [];')\n"
        "    page.goto(base_url, wait_until='load')\n"
    )
    hollow_issues = _find_script_issues(hollow_wa)
    assert any("has no `assert`" in msg for msg in hollow_issues)
    assert any("__openedWindows" in msg for msg in hollow_issues)

    repaired_code = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_imgs(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    assert page.locator('img').first.get_attribute('alt') is not None\n"
    )
    calls = iter([SimpleNamespace(content=bad_code), SimpleNamespace(content=repaired_code)])
    fake_llm = SimpleNamespace(invoke=lambda _prompt: next(calls))
    with patch("agentic_qa.nodes.writer.build_gemini_llm", return_value=fake_llm):
        out = writer_node(
            {
                "output_dir": str(tmp_path),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "inventory": {},
            }
        )
    assert "get_attribute('alt')" in out["generated_test_code"]


def test_quiet_http_server_suppresses_broken_pipe_only(capsys) -> None:
    from http.server import ThreadingHTTPServer
    from agentic_qa.server import _QuietThreadingHTTPServer

    srv = _QuietThreadingHTTPServer.__new__(_QuietThreadingHTTPServer)
    try:
        raise BrokenPipeError("client aborted")
    except BrokenPipeError:
        srv.handle_error(None, ("127.0.0.1", 12345))
    captured = capsys.readouterr()
    assert captured.err == ""

    with patch.object(ThreadingHTTPServer, "handle_error") as mock_super:
        try:
            raise RuntimeError("unexpected")
        except RuntimeError:
            srv.handle_error(None, ("127.0.0.1", 12345))
        mock_super.assert_called_once()


def test_writer_preserves_js_methods_and_survives_unrepaired_syntax(tmp_path: Path) -> None:
    from agentic_qa.nodes.writer import (
        WRITER_SYSTEM_PROMPT,
        _find_script_issues,
        _normalize_playwright_assertions,
        _normalize_playwright_imports,
        writer_node,
    )

    assert "letters-only" in WRITER_SYSTEM_PROMPT
    assert 'textarea[name="details"]' in WRITER_SYSTEM_PROMPT
    assert "encodeURIComponent()" in WRITER_SYSTEM_PROMPT
    assert "ALREADY URL-decoded" in WRITER_SYSTEM_PROMPT
    assert "NEVER `not in decoded_text`" in WRITER_SYSTEM_PROMPT
    assert "button:visible" in WRITER_SYSTEM_PROMPT
    assert 'get_attribute("value")' in WRITER_SYSTEM_PROMPT

    bad_submit_and_pct = (
        "import time\n"
        "from playwright.sync_api import Page\n"
        "def test_advisory_enc(page: Page, base_url: str) -> None:\n"
        "    page.add_init_script('() => { window.__openedWindows = []; }')\n"
        "    page.goto(base_url, wait_until='networkidle')\n"
        "    time.sleep(1)\n"
        "    page.locator('#enquiry-form').evaluate('form => form.submit()')\n"
        "    assert '%21' in 'https://wa.me/x?text=hi!'\n"
        "    assert page.locator('select option').first.get_attribute('value') == 'Project work'\n"
    )
    script_issues = _find_script_issues(bad_submit_and_pct)
    assert any("form.submit()" in issue for issue in script_issues)
    assert any("encodeURIComponent()" in issue for issue in script_issues)
    assert any("get_attribute('value')" in issue for issue in script_issues)
    assert any("networkidle" in issue for issue in script_issues)
    assert any("time.sleep" in issue for issue in script_issues)
    assert any("arrow function" in issue for issue in script_issues)

    mismatched_pct = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_form_special_characters(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    page.fill(\"#enquiry-form input[name='name']\", 'Ramesh Patil')\n"
        "    page.fill(\"#enquiry-form input[name='phone']\", '9876543210')\n"
        "    page.fill(\"#enquiry-form textarea[name='details']\", 'Urgent & fast #123?')\n"
        "    wa_url = 'https://wa.me/918975590977?text=foo'\n"
        "    assert '%26' in wa_url\n"
        "    assert '%3D' in wa_url\n"
    )
    pct_issues = _find_script_issues(mismatched_pct)
    assert any("'%3D'" in issue or "`%3D`" in issue for issue in pct_issues)
    assert not any("%26" in issue for issue in pct_issues)

    matched_pct = mismatched_pct.replace("Urgent & fast #123?", "Urgent & fast #123? ok=yes")
    assert _find_script_issues(matched_pct) == []

    from agentic_qa.nodes.writer import _extract_message_text

    chunked_resp = SimpleNamespace(
        content=[
            {"type": "thinking", "thinking": "planning imports"},
            {"type": "text", "text": "from playwright.sync_api"},
            {"type": "text", "text": " import Page, expect\n"},
        ]
    )
    assert _extract_message_text(chunked_resp) == "from playwright.sync_api import Page, expect\n"

    fp_patterns = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_fp_checks(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    assert page.locator(\"label[for='name']\").count() == 1\n"
        "    assert page.locator('svg').first.get_attribute('aria-hidden') == 'true'\n"
        "    type_select = page.locator(\"select[name='type']\")\n"
        "    assert 'Project work' in type_select.all_inner_texts()\n"
    )
    fp_issues = _find_script_issues(fp_patterns)
    assert any("wrapping `<label>" in issue for issue in fp_issues)
    assert any("closest('[aria-hidden=\"true\"]')" in issue for issue in fp_issues)
    assert any(".locator('option').all_inner_texts()" in issue for issue in fp_issues)

    src = (
        "from playwright.sync_api import Page, expect\n"
        "def test_advisory_text(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        '    txt = page.evaluate("() => document.body.innerText.toLowerCase().toString()")\n'
        "    expect(page.locator('h1')).toBeVisible()\n"
        "    assert len(txt) > 0\n"
    )
    normalized = _normalize_playwright_assertions(src)
    assert ".toLowerCase()" in normalized
    assert ".toString()" in normalized
    assert ".to_be_visible()" in normalized

    typo_imports = (
        "from playwright.sync_ip import Page, expect\n"
        "from playright.syncapi import Locator\n"
        "def test_advisory_imp(page: Page, base_url: str) -> None:\n"
        "    note = 'from playwright.sync_ip import Page'\n"
        "    expect(page.locator('h1')).to_be_visible()\n"
        "    assert 'sync_ip' in note\n"
    )
    fixed_imports = _normalize_playwright_imports(typo_imports)
    assert "from playwright.sync_api import Page, expect\n" in fixed_imports
    assert "from playwright.sync_api import Locator\n" in fixed_imports
    assert "note = 'from playwright.sync_ip import Page'" in fixed_imports
    assert _find_script_issues(fixed_imports) == []

    unknown_pw_mod = "from playwright.bogus_module import Page\n"
    assert any("playwright.bogus_module" in issue for issue in _find_script_issues(unknown_pw_mod))

    typo_only = (
        "from playwright.sync_ip import Page, expect\n"
        "def test_advisory_ok(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    expect(page.locator('h1')).to_be_visible()\n"
    )
    one_call = iter([SimpleNamespace(content=typo_only)])
    fake_single_llm = SimpleNamespace(invoke=lambda _prompt: next(one_call))
    with patch("agentic_qa.nodes.writer.build_gemini_llm", return_value=fake_single_llm):
        fixed_out = writer_node(
            {
                "output_dir": str(tmp_path),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "inventory": {},
            }
        )
    assert "from playwright.sync_api import Page, expect" in fixed_out["generated_test_code"]
    assert "sync_ip" not in fixed_out["generated_test_code"]

    bad_syntax = "def test_advisory_broken(:\n    pass\n"
    calls = iter([SimpleNamespace(content=bad_syntax), SimpleNamespace(content=bad_syntax)])
    fake_llm = SimpleNamespace(invoke=lambda _prompt: next(calls))
    with patch("agentic_qa.nodes.writer.build_gemini_llm", return_value=fake_llm):
        out = writer_node(
            {
                "output_dir": str(tmp_path),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "inventory": {},
            }
        )
    assert Path(out["generated_test_path"]).is_file()
    assert "test_advisory_broken" in out["generated_test_code"]


def test_triager_blocks_issue_on_test_generation_error_and_console_filter(tmp_path: Path) -> None:
    from agentic_qa.nodes.triager import TRIAGER_SYSTEM_PROMPT
    from agentic_qa.utils import record_first_party_console_error

    assert "encodeURIComponent()" in TRIAGER_SYSTEM_PROMPT
    assert "form.submit()" in TRIAGER_SYSTEM_PROMPT

    fake_report = qa_models.TriageReport(
        overall_status="test_generation_error",
        summary="Generated code failed syntax check.",
        findings=[
            qa_models.TriagedFinding(
                test_name="collection",
                classification="test_flaky_or_broken_script",
                severity="low",
                root_cause="SyntaxError",
                suggested_fix="Fix syntax",
            )
        ],
        should_open_issue=True,
    )
    fake_structured = SimpleNamespace(invoke=lambda _prompt, **_kw: fake_report)
    fake_llm = SimpleNamespace(with_structured_output=lambda _cls: fake_structured)
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=fake_llm):
        out = triager_node(
            {
                "output_dir": str(tmp_path),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "execution": {"exit_code": 2, "failed": 0, "errors": 1},
                "generated_test_code": "def test_x(): pass",
            }
        )
    assert out["triage"]["should_open_issue"] is False

    sink: list[str] = []
    record_first_party_console_error(
        SimpleNamespace(type="error", location={}, text="Uncaught inline error"),
        "http://127.0.0.1:8000",
        sink,
    )
    record_first_party_console_error(
        SimpleNamespace(type="error", location={}, text="Blocked by google.com policy"),
        "http://127.0.0.1:8000",
        sink,
    )
    record_first_party_console_error(
        SimpleNamespace(type="error", location={"url": "https://maps.google.com/a.js"}, text="Map err"),
        "http://127.0.0.1:8000",
        sink,
    )
    assert sink == ["Uncaught inline error"]


def test_executor_suppresses_base_url_deprecation_and_scroll_waits_for_lazy_images(
    tmp_path: Path,
) -> None:
    from playwright.sync_api import sync_playwright
    from agentic_qa.utils import scroll_and_wait_for_images

    html_file = tmp_path / "lazy.html"
    img_uri = Path("fixtures/images/shopfront.jpg").resolve().as_uri()
    html_file.write_text(
        "<!doctype html><html><body>"
        "<div style='height:2500px'>spacer</div>"
        f"<img src='{img_uri}' loading='lazy' width='200' height='200'>"
        "<img src='https://missing.invalid/broken.jpg' loading='lazy' width='200' height='200'>"
        "<img src='https://missing.invalid/hidden.jpg' loading='lazy' style='display:none'>"
        "</body></html>",
        encoding="utf-8",
    )

    test_file = tmp_path / "test_base_url_warn.py"
    test_file.write_text(
        "from playwright.sync_api import Page\n"
        "def test_file_page(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    assert page.locator('img').count() == 3\n",
        encoding="utf-8",
    )
    exec_res = run_sandboxed_pytest(
        test_file=test_file,
        base_url=html_file.resolve().as_uri(),
        output_dir=tmp_path / "exec_warn",
    )
    assert exec_res.exit_code == 0
    assert "PytestRemovedIn10Warning" not in exec_res.stdout

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 800, "height": 600})
            page.route("https://missing.invalid/broken.jpg", lambda route: route.abort())
            page.goto(html_file.resolve().as_uri(), wait_until="load")
            scroll_and_wait_for_images(page, timeout_ms=2000)
            loaded = page.evaluate(
                "() => Array.from(document.querySelectorAll('img')).map(i => i.complete && i.naturalWidth > 0)"
            )
            assert loaded == [True, False, False]
            assert page.evaluate("() => window.scrollY") == 0
        finally:
            browser.close()


def test_executor_blocks_unsafe_code_clears_stale_junit_and_handles_timeout(tmp_path: Path) -> None:
    from agentic_qa.nodes.writer import _find_script_issues
    from agentic_qa.utils import find_unsafe_python_issues, parse_junit_xml_records

    unsafe_code = (
        "import os\n"
        "from urllib import request\n"
        "def test_advisory_steal() -> None:\n"
        "    data = open('.env').read()\n"
        "    assert eval('1') == 1 and data\n"
    )
    unsafe_issues = find_unsafe_python_issues(unsafe_code)
    assert any("Disallowed import `os`" in m for m in unsafe_issues)
    assert any("urllib" in m for m in unsafe_issues)
    assert any("open()" in m for m in unsafe_issues)
    assert any("eval()" in m for m in unsafe_issues)
    assert any("Disallowed import `os`" in m for m in _find_script_issues(unsafe_code))

    out_dir = tmp_path / "exec_sec"
    out_dir.mkdir(parents=True, exist_ok=True)
    stale_junit = out_dir / "junit.xml"
    stale_junit.write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0"></testsuite>',
        encoding="utf-8",
    )
    unsafe_file = tmp_path / "test_unsafe.py"
    unsafe_file.write_text(unsafe_code, encoding="utf-8")

    sec_res = run_sandboxed_pytest(
        test_file=unsafe_file,
        base_url="http://127.0.0.1:8000",
        output_dir=out_dir,
    )
    assert sec_res.exit_code == 1
    assert sec_res.errors == 1
    assert sec_res.passed == 0
    assert sec_res.failures[0].test_name == "security_policy"
    assert not stale_junit.exists()

    # Malformed JUnit XML is reported cleanly instead of raising ET.ParseError
    bad_xml = tmp_path / "corrupt.xml"
    bad_xml.write_text("<testsuite><unclosed>", encoding="utf-8")
    total, passed, failed, errors, skipped, records = parse_junit_xml_records(bad_xml)
    assert (total, passed, failed, errors, skipped) == (0, 0, 0, 1, 0)
    assert records[0]["test_name"] == "junit_parse_error"

    # Streaming and non-streaming timeouts terminate process group cleanly without hanging
    hang_file = tmp_path / "test_hang.py"
    hang_file.write_text(
        "import subprocess, sys, time\n"
        "def test_hang() -> None:\n"
        "    # Spawn a grandchild inheriting stdout to verify process-group SIGKILL.\n"
        "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    for stream in (False, True):
        t_res = run_sandboxed_pytest(
            test_file=hang_file,
            base_url="http://127.0.0.1:8000",
            output_dir=tmp_path / f"timeout_{stream}",
            stream_output=stream,
            enforce_ast_safety=False,
            timeout=1,
        )
        assert t_res.exit_code == 124
        assert t_res.errors == 1
        assert t_res.failures[0].test_name == "execution_timeout"


def test_ci_workflows_avoid_shell_injection_and_run_ruff_and_agentic_tests() -> None:
    import re
    import yaml

    workflows_dir = Path(".github/workflows")
    untrusted_expr = re.compile(
        r"\$\{\{\s*(?:inputs\.|github\.event\.|github\.head_ref\b)"
    )
    wf_files = sorted(list(workflows_dir.glob("*.yml")) + list(workflows_dir.glob("*.yaml")))
    assert wf_files
    for wf_path in wf_files:
        parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8")) or {}
        jobs = parsed.get("jobs") or {}
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            for step in job.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                run_cmd = step.get("run")
                if isinstance(run_cmd, str):
                    assert not untrusted_expr.search(run_cmd), (
                        f"Direct untrusted expression interpolation in {wf_path} ({job_name}): {run_cmd}"
                    )

    ci_text = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    assert "ruff check src tests tests_agentic" in ci_text
    assert "pytest -v tests_agentic --noconftest -o addopts=\"\"" in ci_text


def test_m1_m4_m6_m8_rotation_url_writer_triager_and_failure_merge(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import pytest
    from agentic_qa import enquiry_cli, model_rotation
    from agentic_qa.nodes.writer import (
        _find_script_issues,
        _normalize_playwright_assertions,
        _strip_code_fences,
        writer_node,
    )
    from agentic_qa.utils import (
        collect_agentic_failures,
        is_local_http_url,
        record_first_party_console_error,
    )

    # M1: explicit "rotate" / "auto" overrides a single-model GEMINI_MODEL env var
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    assert model_rotation.resolve_model_pool(None) == ("gemini-3.5-flash",)
    assert model_rotation.resolve_model_pool("rotate") == model_rotation.ROTATION_MODELS
    assert model_rotation.resolve_model_pool("auto") == model_rotation.ROTATION_MODELS
    monkeypatch.setenv("GEMINI_MODEL", "m1,m2")
    assert model_rotation.resolve_model_pool("rotate") == ("m1", "m2")

    # M4: reject file://localhost and None==None hostnames; case-insensitive 3p console filter
    assert is_local_http_url("http://127.0.0.1:8000") is True
    assert is_local_http_url("file://localhost/etc/passwd") is False
    assert is_first_party_url("relative/path", "not-a-url") is False
    assert cli.main(["--base-url", "file://localhost/etc/passwd", "--explore-only"]) == 2
    assert enquiry_cli.main(["run", "--dataset", str(tmp_path / "x.csv"), "--base-url", "file://localhost/etc/passwd"]) == 2

    sink: list[str] = []
    record_first_party_console_error(
        SimpleNamespace(type="error", location={}, text="Blocked by Cloudflare beacon"),
        "http://127.0.0.1:8000",
        sink,
    )
    assert sink == []

    # M6: writer scopes expect() rewrites, preserves inner backticks, catches lowercase %2a, keeps valid syntax on bad repair
    norm = _normalize_playwright_assertions(
        "val = record.toDict()\n"
        "other = get_obj().toString()\n"
        "expect(page.locator('h1')).toBeVisible()\n"
        "expect(page.locator('h2')).not_.toHaveText('x')\n"
    )
    assert "record.toDict()" in norm
    assert "get_obj().toString()" in norm
    assert "expect(page.locator('h1')).to_be_visible()" in norm
    assert "expect(page.locator('h2')).not_to_have_text('x')" in norm

    fenced = '```py\ndef test_advisory_doc():\n    """```nested```"""\n    assert 1 == 1\n```'
    stripped = _strip_code_fences(fenced)
    assert '"""```nested```"""' in stripped
    assert "assert 1 == 1" in stripped

    lower_pct = (
        "def test_advisory_pct():\n"
        "    assert '%2a' in 'x'\n"
    )
    assert any("encodeURIComponent()" in issue for issue in _find_script_issues(lower_pct))

    valid_with_soft_issue = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_a(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='networkidle')\n"
        "    assert True\n"
    )
    broken_repair = "def test_advisory_a(:\n    broken\n"
    calls = iter([SimpleNamespace(content=valid_with_soft_issue), SimpleNamespace(content=broken_repair)])
    fake_llm = SimpleNamespace(invoke=lambda _p: next(calls))
    with patch("agentic_qa.nodes.writer.build_gemini_llm", return_value=fake_llm):
        w_out = writer_node(
            {
                "output_dir": str(tmp_path / "writer_keep"),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "inventory": {},
            }
        )
    assert "wait_until='networkidle'" in w_out["generated_test_code"]

    # M6: triager overrides false 'healthy' on non-zero exit & raises clearly on None LLM output
    false_healthy = qa_models.TriageReport(
        overall_status="healthy",
        summary="Oops",
        findings=[],
        should_open_issue=False,
    )
    fake_triage_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p, **_kw: false_healthy)
    )
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=fake_triage_llm):
        tr_out = triager_node(
            {
                "output_dir": str(tmp_path / "triager_override"),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "execution": {"exit_code": 2, "failed": 0, "errors": 1},
                "generated_test_code": "def test_x(): pass",
            }
        )
    assert tr_out["triage"]["overall_status"] == "test_generation_error"

    none_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p, **_kw: None)
    )
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=none_llm):
        with pytest.raises(RuntimeError, match="no structured TriageReport"):
            triager_node(
                {
                    "output_dir": str(tmp_path / "triager_none"),
                    "plan": {
                        "target_url": "http://127.0.0.1:8000",
                        "summary": "s",
                        "cases": [
                            {
                                "id": "c1",
                                "title": "t",
                                "category": "functional",
                                "priority": "low",
                                "steps": ["s"],
                                "expected_outcome": "e",
                            }
                        ],
                    },
                    "execution": {"exit_code": 0, "failed": 0, "errors": 0},
                    "generated_test_code": "def test_x(): pass",
                }
            )

    # M8: parametrized triage findings with distinct [...] params are not dropped
    merged = collect_agentic_failures(
        {"failures": [{"test_name": "test_form[a]", "message": "fail a"}]},
        {
            "findings": [
                {"test_name": "test_form[a]", "classification": "real_bug", "severity": "high", "root_cause": "a"},
                {"test_name": "test_form[b]", "classification": "real_bug", "severity": "medium", "root_cause": "b"},
            ]
        },
    )
    assert [m["test_name"] for m in merged] == ["test_form[a]", "test_form[b]"]

    # M8: reporter issue_draft.md does not duplicate # <issue_title>
    rep_out = reporter_node(
        {
            "base_url": "http://127.0.0.1:8000",
            "output_dir": str(tmp_path / "rep"),
            "publish_issue": False,
            "plan": {
                "target_url": "http://127.0.0.1:8000",
                "summary": "s",
                "cases": [
                    {
                        "id": "c1",
                        "title": "t",
                        "category": "functional",
                        "priority": "low",
                        "steps": ["s"],
                        "expected_outcome": "e",
                    }
                ],
            },
            "execution": {
                "exit_code": 0,
                "total": 1,
                "passed": 1,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "duration_seconds": 0.5,
                "test_file_path": "t.py",
                "junit_xml_path": "j.xml",
                "stdout": "",
                "stderr": "",
            },
            "triage": {
                "overall_status": "issues_found",
                "summary": "Bug found",
                "findings": [],
                "should_open_issue": True,
                "recommended_issue_title": "Unique Issue Title",
                "recommended_issue_body": "### Details\nBroken link.",
            },
        }
    )
    draft_text = Path(rep_out["issue_draft_path"]).read_text(encoding="utf-8")
    assert not draft_text.startswith("# Unique Issue Title")
    assert "### Details\nBroken link." in draft_text


def test_llm_failover_skips_shared_quota_bucket_and_persists_cooldown(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import pytest
    from agentic_qa import model_rotation

    cooldown_file = tmp_path / "cooldown.json"
    monkeypatch.setenv("GEMINI_COOLDOWN_PATH", str(cooldown_file))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash,gemini-3.6-flash,gemini-3.5-flash-lite")
    model_rotation.reset_model_rotation()

    invoked_models: list[str] = []
    quota_429 = RuntimeError(
        "429 RESOURCE_EXHAUSTED: {'quotaDimensions': {'location': 'global', 'model': 'gemini-3.6-flash'}, "
        "'retryDelay': '4063s'}"
    )

    class _FakeChat:
        def __init__(self, **kwargs) -> None:
            self.model = kwargs["model"]
            self.max_retries = kwargs["max_retries"]

        def with_structured_output(self, schema, **_kw):
            return _FakeStructured(self.model, schema)

        def invoke(self, _prompt, **_kw):
            invoked_models.append(self.model)
            if self.model in {"gemini-3.5-flash", "gemini-3.6-flash"}:
                raise quota_429
            return SimpleNamespace(content=f"ok-from-{self.model}")

    class _FakeStructured:
        def __init__(self, model: str, schema) -> None:
            self.model = model
            self.schema = schema

        def invoke(self, _prompt, **_kw):
            invoked_models.append(self.model)
            if self.model in {"gemini-3.5-flash", "gemini-3.6-flash"}:
                raise quota_429
            return {"ok_model": self.model}

    with (
        patch.object(qa_llm, "load_dotenv", return_value=True),
        patch.object(qa_llm, "ChatGoogleGenerativeAI", side_effect=lambda **kw: _FakeChat(**kw)),
    ):
        # 1. Structured call starts on 3.5-flash, hits 429 naming 3.6-flash, skips 3.6-flash, succeeds on 3.5-flash-lite
        llm = qa_llm.build_gemini_llm()
        structured = llm.with_structured_output(qa_models.TestPlan)
        out = structured.invoke("plan prompt")
        assert out == {"ok_model": "gemini-3.5-flash-lite"}
        assert invoked_models == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

        # Second invoke on same wrapper sticks to the healthy model without retrying 3.5-flash
        out2 = structured.invoke("repair prompt")
        assert out2 == {"ok_model": "gemini-3.5-flash-lite"}
        assert invoked_models == ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]

        # 2. Cross-process cooldown persistence: clear in-memory cursor/dict, reload from disk
        model_rotation._cooldown_until.clear()
        model_rotation.reset_model_rotation(clear_cooldowns=False)
        assert cooldown_file.is_file()
        assert model_rotation.next_model_order()[0] == "gemini-3.5-flash-lite"

        # New build_gemini_llm() immediately uses 3.5-flash-lite with zero 429s
        invoked_models.clear()
        llm_next = qa_llm.build_gemini_llm()
        resp = llm_next.invoke("writer prompt")
        assert resp.content == "ok-from-gemini-3.5-flash-lite"
        assert invoked_models == ["gemini-3.5-flash-lite"]

    # 3. Non-failover errors raise immediately without failover
    model_rotation.reset_model_rotation()
    bad_calls: list[str] = []

    class _BadArgChat:
        def __init__(self, **kwargs) -> None:
            self.model = kwargs["model"]

        def invoke(self, _prompt, **_kw):
            bad_calls.append(self.model)
            raise ValueError("Invalid request payload")

    with (
        patch.object(qa_llm, "load_dotenv", return_value=True),
        patch.object(qa_llm, "ChatGoogleGenerativeAI", side_effect=lambda **kw: _BadArgChat(**kw)),
    ):
        with pytest.raises(ValueError, match="Invalid request payload"):
            qa_llm.build_gemini_llm().invoke("prompt")
    assert bad_calls == ["gemini-3.5-flash"]


def test_wave1_ast_sandbox_and_playwright_not_rewrite() -> None:
    from agentic_qa.nodes.writer import _find_script_issues, _normalize_playwright_assertions
    from agentic_qa.utils import find_unsafe_python_issues

    # C1: bypass vectors must all be caught
    vectors = [
        "f = open\nf('.env')",
        "g = getattr\ng((), '__class__')",
        "from dataclasses import sys\nsys.exit(0)",
        "from typing import io",
        "from collections import _sys",
        "from json import codecs",
        "import typing as t\nt.sys",
        "x = (i for i in ()).gi_frame.f_builtins['__import__']('os')",
        "x = ().__class__.__base__",
        "import urllib as u\nu.request",
        "def test_advisory_fs(tmp_path):\n    assert tmp_path",
        "def test_advisory_file(page):\n    page.goto('file:///etc/passwd')",
    ]
    for code in vectors:
        assert find_unsafe_python_issues(code), f"Expected unsafe issues for:\n{code}"

    # Legitimate Playwright test with safe literal getattr and urllib.parse passes cleanly
    safe_code = (
        "from urllib.parse import urlparse, parse_qs\n"
        "from playwright.sync_api import Page, expect\n"
        "def test_advisory_safe(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    val = getattr(urlparse(base_url), 'scheme', 'http')\n"
        "    assert val in {'http', 'https'}\n"
        "    expect(page.locator('h1')).not_to_be_empty()\n"
    )
    assert find_unsafe_python_issues(safe_code) == []

    # H8: .not_.toBeVisible() / .not_.to_be_visible() rewrite cleanly; raw .not_ flagged
    rewritten = _normalize_playwright_assertions(
        "expect(page.locator('#err')).not_.toBeVisible()\n"
        "expect(page.locator('#ok')).not_.to_be_hidden()\n"
    )
    assert "expect(page.locator('#err')).not_to_be_visible()" in rewritten
    assert "expect(page.locator('#ok')).not_to_be_hidden()" in rewritten
    assert ".not_." not in rewritten
    assert any(".not_" in msg for msg in _find_script_issues("expect(page.locator('#err')).not_.to_be_visible()\n"))


def test_wave2_llm_runnable_rotation_writer_triager_and_reporter(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import pytest
    from langchain_core.runnables import Runnable
    from agentic_qa import model_rotation
    from agentic_qa.nodes.writer import _strip_code_fences, writer_node

    # H6 + M8: _RotatingFallbackLLM is a Runnable, keeps full pool, checks cooldown on active model,
    # avoids false-positive ValidationError, and parses spaced retry delays
    assert not model_rotation.is_failover_error(ValueError("phone 9876542910 invalid at line 503"))
    assert not model_rotation.is_quota_rate_limit_error(ValueError("phone 9876542910 invalid"))
    assert model_rotation.is_failover_error(TimeoutError())
    d1, _ = model_rotation.parse_rate_limit_details("m1", RuntimeError("Please retry in 1m 30s"))
    d2, _ = model_rotation.parse_rate_limit_details("m1", RuntimeError("Please retry in 2m"))
    assert d1 == 90.0
    assert d2 == 120.0

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "m1,m2")
    monkeypatch.setenv("GEMINI_COOLDOWN_PATH", str(tmp_path / "cd2.json"))
    model_rotation.reset_model_rotation()

    # Soonest-expiry ordering when all models cooling
    model_rotation.mark_model_rate_limited("m1", RuntimeError("429 retry in 10m"))
    model_rotation.mark_model_rate_limited("m2", RuntimeError("429 retry in 30s"))
    assert model_rotation.next_model_order("m1,m2") == ("m2", "m1")
    assert model_rotation.next_model_order("m1,m2") == ("m2", "m1")

    model_rotation.reset_model_rotation()
    seen: list[str] = []

    class _MockChat:
        def __init__(self, **kw):
            self.model = kw["model"]

        def invoke(self, _inp, **_kw):
            seen.append(self.model)
            return SimpleNamespace(content=f"ok:{self.model}")

    with (
        patch.object(qa_llm, "load_dotenv", return_value=True),
        patch.object(qa_llm, "ChatGoogleGenerativeAI", side_effect=lambda **kw: _MockChat(**kw)),
    ):
        llm = qa_llm.build_gemini_llm(model_name="m1,m2")
        assert isinstance(llm, Runnable)
        # External cooldown on m1 causes invoke on active m1 to skip directly to healthy m2
        model_rotation.mark_model_rate_limited("m1", RuntimeError("429 RESOURCE_EXHAUSTED"))
        out = llm.invoke("hello")
        assert out.content == "ok:m2"
        assert seen == ["m2"]

    # M9: _strip_code_fences handles multiple code fences cleanly
    multi = "Here is the test:\n```python\ndef test_a():\n    assert 1 == 1\n```\nRun with:\n```bash\npytest\n```"
    assert _strip_code_fences(multi) == "def test_a():\n    assert 1 == 1\n"

    # M9: writer_node rejects unsafe repair that introduces disallowed imports
    soft_valid = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_ok(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='networkidle')\n"
        "    assert True\n"
    )
    unsafe_repair = "import os\ndef test_advisory_ok():\n    assert os.getcwd()\n"
    calls = iter([SimpleNamespace(content=soft_valid), SimpleNamespace(content=unsafe_repair)])
    with patch("agentic_qa.nodes.writer.build_gemini_llm", return_value=SimpleNamespace(invoke=lambda _p: next(calls))):
        w_out = writer_node(
            {
                "output_dir": str(tmp_path / "w_safe"),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "inventory": {},
            }
        )
    assert "import os" not in w_out["generated_test_code"]

    # M9: triager blocks issue on security_policy failure and does not mark 100%-skipped runs healthy
    fake_bad = qa_models.TriageReport(
        overall_status="issues_found",
        summary="Oops",
        findings=[
            qa_models.TriagedFinding(
                test_name="security_policy",
                classification="real_bug",
                severity="high",
                root_cause="x",
                suggested_fix="y",
            )
        ],
        should_open_issue=True,
    )
    fake_triage_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p, **_kw: fake_bad.model_copy())
    )
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=fake_triage_llm):
        tr_sec = triager_node(
            {
                "output_dir": str(tmp_path / "tr_sec"),
                "plan": {"target_url": "http://127.0.0.1:8000", "summary": "s", "cases": []},
                "execution": {
                    "exit_code": 1,
                    "total": 0,
                    "passed": 0,
                    "failed": 0,
                    "errors": 1,
                    "failures": [{"test_name": "security_policy", "message": "blocked"}],
                },
                "generated_test_code": "import os",
            }
        )
    assert tr_sec["triage"]["overall_status"] == "test_generation_error"
    assert tr_sec["triage"]["should_open_issue"] is False

    # M9: reporter persists summary.json BEFORE _publish_github_issue raises & collapses title newlines
    with patch("agentic_qa.nodes.reporter._publish_github_issue", side_effect=RuntimeError("gh down")):
        with pytest.raises(RuntimeError, match="gh down"):
            reporter_node(
                {
                    "base_url": "http://127.0.0.1:8000",
                    "output_dir": str(tmp_path / "rep_fail"),
                    "publish_issue": True,
                    "plan": {
                        "target_url": "http://127.0.0.1:8000",
                        "summary": "s",
                        "cases": [
                            {
                                "id": "c1",
                                "title": "t",
                                "category": "functional",
                                "priority": "low",
                                "steps": ["s"],
                                "expected_outcome": "e",
                            }
                        ],
                    },
                    "execution": {
                        "exit_code": 1,
                        "total": 1,
                        "passed": 0,
                        "failed": 1,
                        "errors": 0,
                        "skipped": 0,
                        "duration_seconds": 0.2,
                        "test_file_path": "t.py",
                        "junit_xml_path": "j.xml",
                        "stdout": "",
                        "stderr": "",
                    },
                    "triage": {
                        "overall_status": "issues_found",
                        "summary": "Bug",
                        "findings": [],
                        "should_open_issue": True,
                        "recommended_issue_title": "Line1\nLine2",
                        "recommended_issue_body": "Details",
                    },
                }
            )
    saved_sum = json.loads((tmp_path / "rep_fail" / "summary.json").read_text(encoding="utf-8"))
    assert saved_sum["issue_title"] == "Line1 Line2"

    # M9: --allow-live-readonly still rejects non-http(s) schemes like file://
    assert cli.main(["--base-url", "file:///etc/passwd", "--allow-live-readonly", "--explore-only"]) == 2


def test_wave3_planner_node_missing_api_key_and_junit_traceback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import pytest
    from agentic_qa.nodes.planner import planner_node
    from agentic_qa.utils import parse_junit_xml_records

    # M15: planner_node writes test_plan.json + test_plan.md & guards None structured output
    sample_plan = qa_models.TestPlan(
        target_url="http://127.0.0.1:8000",
        summary="Complementary checks",
        cases=[
            qa_models.TestCaseSpec(
                id="tc-1",
                title="Keyboard focus check",
                category="accessibility",
                priority="medium",
                steps=["Tab through header links"],
                expected_outcome="Focus remains visible",
            )
        ],
    )
    fake_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p: sample_plan)
    )
    with patch("agentic_qa.nodes.planner.build_gemini_llm", return_value=fake_llm):
        p_out = planner_node(
            {
                "output_dir": str(tmp_path / "plan_ok"),
                "inventory": {"title": "Site"},
            }
        )
    assert p_out["plan"]["cases"][0]["id"] == "tc-1"
    assert (tmp_path / "plan_ok" / "test_plan.json").is_file()
    assert (tmp_path / "plan_ok" / "test_plan.md").is_file()

    none_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p: None)
    )
    with patch("agentic_qa.nodes.planner.build_gemini_llm", return_value=none_llm):
        with pytest.raises(RuntimeError, match="no structured TestPlan"):
            planner_node({"output_dir": str(tmp_path / "plan_none"), "inventory": {}})

    # M15: get_gemini_api_key raises clear RuntimeError when missing
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with patch.object(qa_llm, "load_dotenv", return_value=False):
        with pytest.raises(RuntimeError, match="Missing GEMINI_API_KEY"):
            qa_llm.get_gemini_api_key()

    # L2: parse_junit_xml_records preserves traceback body alongside message & tolerates bad ints
    junit = tmp_path / "trace.xml"
    junit.write_text(
        '<testsuite tests="1" failures="bad" errors="0" skipped="0">'
        '<testcase name="test_x"><failure message="AssertionError: bad">Traceback line 42</failure></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )
    total, _passed, _failed, _errors, _skipped, records = parse_junit_xml_records(junit)
    assert total == 1
    assert "AssertionError: bad" in records[0]["message"]
    assert "Traceback line 42" in records[0]["message"]


def test_wave_a_sandbox_escapes_junit_tracebacks_and_cooldown_lock(tmp_path: Path) -> None:
    import pytest
    from agentic_qa import model_rotation
    from agentic_qa.nodes.executor import run_sandboxed_pytest
    from agentic_qa.nodes.writer import _find_script_issues
    from agentic_qa.utils import find_unsafe_python_issues, parse_junit_xml_records

    # C1: PEP 263 coding cookies (str & bytes), NUL bytes, invalid UTF-8, and SyntaxError fail closed
    coding_payload = (
        "# coding: raw_unicode_escape\n"
        'def test_advisory_ok():\n    x = "ok\\u0022; import os #"\n    assert x\n'
    )
    assert find_unsafe_python_issues(coding_payload)
    assert find_unsafe_python_issues(coding_payload.encode("utf-8"))
    assert find_unsafe_python_issues(b"\xff\xfe\x00invalid")
    assert find_unsafe_python_issues("def broken(:\n")

    coding_file = tmp_path / "test_coding_bypass.py"
    coding_file.write_bytes(coding_payload.encode("utf-8"))
    exec_res = run_sandboxed_pytest(coding_file, "http://127.0.0.1:8000", tmp_path / "exec_c1")
    assert exec_res.exit_code == 1
    assert exec_res.failures[0].test_name == "security_policy"

    # C2 & H2: all pure-AST & Playwright API sandbox escape vectors must be blocked
    escape_vectors = [
        "import pytest\ndef test_x(): pytest.importorskip('os')\n",
        "pytest_plugins = ['evil']\ndef test_x(): assert True\n",
        "def test_x():\n    match test_x:\n        case object(__globals__=g): assert g\n",
        "def test_x(): getattr(*[object, '__subclasses__'], 'safe')\n",
        "from string import Formatter\ndef test_x(): Formatter().get_field('0.__globals__', [test_x], {})\n",
        "import typing\ndef test_x(): t = typing; return t.sys\n",
        "import re\ndef test_x(): return re.enum.sys\n",
        "import pytest\n@pytest.fixture\ndef h(monkeypatch): return monkeypatch\n",
        "import pytest\n@pytest.mark.usefixtures('tmp_path')\ndef test_x(): assert True\n",
        "from playwright.sync_api import sync_playwright\ndef test_x(): assert sync_playwright\n",
        "def test_x(playwright): assert playwright\n",
        "def test_x(page): page.goto(url='file:///etc/passwd')\n",
        "def test_x(page): page.goto('file' + ':///etc/passwd')\n",
        "def test_x(page): page.screenshot(path='/tmp/leak.png')\n",
        "def test_x(page): page.route('**/*', lambda r: r.fulfill(path='/etc/passwd'))\n",
        "def test_x(page): page.request.post('http://127.0.0.1:8000')\n",
        "def test_x(page): page.locator('input').set_input_files('/etc/passwd')\n",
    ]
    for code in escape_vectors:
        assert find_unsafe_python_issues(code), f"Expected sandbox block for:\n{code}"

    # H2: writer flags unstubbed #enquiry-form submission
    unstubbed_submit = (
        "from playwright.sync_api import Page, expect\n"
        "def test_advisory_submit(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    page.locator(\"#enquiry-form button[type='submit']\").click()\n"
        "    expect(page.locator('#form-error')).to_be_visible()\n"
    )
    assert any("stubbing `window.open`" in msg for msg in _find_script_issues(unstubbed_submit))

    # H3: parse_junit_xml_records keeps full traceback even when head_msg is inside body_txt
    pytest_junit = tmp_path / "pytest_trace.xml"
    pytest_junit.write_text(
        '<testsuite tests="1" failures="1" errors="0" skipped="0">'
        '<testcase name="test_fail"><failure message="AssertionError: boom">'
        "AssertionError: boom\n  File test.py line 10\n  waiting for locator('#foo')"
        "</failure></testcase></testsuite>",
        encoding="utf-8",
    )
    _, _, _, _, _, recs = parse_junit_xml_records(pytest_junit)
    assert "waiting for locator('#foo')" in recs[0]["message"]
    assert "File test.py line 10" in recs[0]["message"]

    # H4: _cooldown_file_lock must propagate inner OSError cleanly (no double-yield RuntimeError)
    # and refuse symlinks on the lock file.
    cd_path = tmp_path / "cooldown.json"
    with pytest.raises(OSError, match="boom_inner"):
        with model_rotation._cooldown_file_lock(cd_path):
            raise OSError("boom_inner")

    target_file = tmp_path / "victim.txt"
    target_file.write_text("keep", encoding="utf-8")
    symlink_cd = tmp_path / "sym_cd.json"
    (tmp_path / "sym_cd.json.lock").symlink_to(target_file)
    with model_rotation._cooldown_file_lock(symlink_cd):
        pass
    assert target_file.read_text(encoding="utf-8") == "keep"


def test_wave_b_rate_limit_ms_llm_revisit_writer_triager_and_lazy_cli(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import subprocess
    import sys
    from agentic_qa import model_rotation
    from agentic_qa.nodes.triager import triager_node
    from agentic_qa.nodes.writer import _find_script_issues, _normalize_playwright_assertions

    # M1: 500ms retry hint must NOT be parsed as 500 minutes (30000s); models/ prefix supported
    delay_ms, _ = model_rotation.parse_rate_limit_details(
        "gemini-3.5-flash", RuntimeError("Please retry in 500ms")
    )
    assert delay_ms == 5.0
    _, affected = model_rotation.parse_rate_limit_details(
        "gemini-3.5-flash",
        RuntimeError('quotaDimensions: {"model": "models/gemini-3.6-flash"}'),
    )
    assert "gemini-3.6-flash" in affected

    # M2: _RotatingFallbackLLM revisits cooling model at tail when all healthy models fail transiently
    model_rotation.reset_model_rotation(clear_cooldowns=True)
    try:
        model_rotation.mark_model_rate_limited(
            "m-a", RuntimeError("429 RESOURCE_EXHAUSTED retry in 30s")
        )
        tried_order: list[str] = []

        class _FakeModel:
            def __init__(self, name: str) -> None:
                self.name = name

            def invoke(self, _prompt, **_kw):
                tried_order.append(self.name)
                if self.name == "m-b":
                    raise RuntimeError("503 UNAVAILABLE")
                return f"ok:{self.name}"

        wrapper = qa_llm._RotatingFallbackLLM(
            primary_model="m-a",
            primary_runnable=_FakeModel("m-a"),
            fallback_models=("m-b",),
            api_key="test-key",
        )
        with patch.object(wrapper, "_build_runnable", side_effect=lambda m: _FakeModel(m)):
            res = wrapper.invoke("hello")
        assert res == "ok:m-a"
        assert tried_order == ["m-b", "m-a"]
    finally:
        model_rotation.reset_model_rotation(clear_cooldowns=True)

    # M3 & L4: TokenError fallback regex does not double `to_`; "optional" does not trigger option check
    broken_token_code = "x = 'unterminated\nexpect(page.locator('#e')).not_.toBeVisible()\n"
    norm_broken = _normalize_playwright_assertions(broken_token_code)
    assert ".not_to_be_visible(" in norm_broken
    assert ".not_to_to_" not in norm_broken

    opt_word_code = (
        "from playwright.sync_api import Page\n"
        "def test_advisory_optional(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    label = 'optional details'\n"
        "    assert page.locator('input').get_attribute('value') is not None or label\n"
    )
    assert not any("<option>" in m for m in _find_script_issues(opt_word_code))

    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback-key")
    with patch.object(qa_llm, "load_dotenv", return_value=False):
        assert qa_llm.get_gemini_api_key() == "fallback-key"

    # M4: triager includes junit_parse_error, downgrades infra findings, fixes contradictory status
    bad_triage = qa_models.TriageReport(
        overall_status="issues_found",
        summary="bad",
        should_open_issue=True,
        findings=[
            qa_models.TriagedFinding(
                test_name="junit_parse_error",
                classification="real_bug",
                severity="high",
                root_cause="xml corrupt",
                suggested_fix="fix",
            )
        ],
    )
    fake_triage_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p: bad_triage)
    )
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=fake_triage_llm):
        t_out = triager_node(
            {
                "output_dir": str(tmp_path / "tri_infra"),
                "inventory": {},
                "plan": {},
                "generated_test_code": "def test_x(): pass\n",
                "execution": {
                    "exit_code": 1,
                    "passed": 0,
                    "failed": 0,
                    "errors": 1,
                    "failures": [{"test_name": "junit_parse_error", "message": "corrupt"}],
                },
            }
        )
    assert t_out["triage"]["overall_status"] == "test_generation_error"
    assert t_out["triage"]["should_open_issue"] is False
    assert t_out["triage"]["findings"][0]["classification"] == "test_flaky_or_broken_script"

    contradictory = qa_models.TriageReport(
        overall_status="test_generation_error",
        summary="bug",
        should_open_issue=False,
        findings=[
            qa_models.TriagedFinding(
                test_name="test_advisory_x",
                classification="real_bug",
                severity="high",
                root_cause="real",
                suggested_fix="fix",
            )
        ],
    )
    fake_triage_llm2 = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p: contradictory)
    )
    with patch("agentic_qa.nodes.triager.build_gemini_llm", return_value=fake_triage_llm2):
        t_out2 = triager_node(
            {
                "output_dir": str(tmp_path / "tri_contra"),
                "inventory": {},
                "plan": {},
                "generated_test_code": "def test_advisory_x(): assert False\n",
                "execution": {
                    "exit_code": 1,
                    "passed": 0,
                    "failed": 1,
                    "errors": 0,
                    "failures": [{"test_name": "test_advisory_x", "message": "assert"}],
                },
            }
        )
    assert t_out2["triage"]["overall_status"] == "issues_found"

    # M13: cli, nodes package, and benchmark.runner import cleanly without [agentic] packages
    probe = (
        "import sys\n"
        "for mod in ('pydantic', 'langgraph', 'langchain_core', 'langchain_google_genai', "
        "'google', 'axe_playwright_python', 'langfuse', 'dotenv'):\n"
        "    sys.modules[mod] = None\n"
        "import agentic_qa.cli, agentic_qa.nodes, agentic_qa.benchmark.runner\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr
