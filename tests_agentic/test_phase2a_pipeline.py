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
        "GITHUB_TOKEN": "ghp_secret",
        "GH_TOKEN": "gho_secret",
        "GEMINI_API_KEY": "AIza_secret",
        "GOOGLE_API_KEY": "AIza_secret2",
        "CUSTOM_API_TOKEN": "tok_secret",
        "SAFE_VAR": "ok",
    }
    clean = build_sandboxed_env(dirty)
    assert clean == {"PATH": "/usr/bin", "SAFE_VAR": "ok"}


def test_cli_refuses_non_local_url_without_flag() -> None:
    rc = cli.main(["--base-url", "https://sharda-engg.in", "--explore-only"])
    assert rc == 2


def test_cli_target_selects_fixtures_or_live(tmp_path: Path) -> None:
    with patch("agentic_qa.cli.explorer_node") as mock_exp:
        mock_exp.return_value = {"inventory": {"mobile_metrics": {}}}
        rc_live = cli.main(["--target", "live", "--explore-only", "--output-dir", str(tmp_path / "live")])
        assert rc_live == 0
        assert mock_exp.call_args[0][0]["base_url"] == cli.LIVE_SITE_URL

        rc_fix = cli.main(["--target", "fixtures", "--explore-only", "--output-dir", str(tmp_path / "fix")])
        assert rc_fix == 0
        assert mock_exp.call_args[0][0]["base_url"].startswith("http://127.0.0.1:")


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
        "from playright.syncapi import sync_playwright\n"
        "def test_advisory_imp(page: Page, base_url: str) -> None:\n"
        "    note = 'from playwright.sync_ip import Page'\n"
        "    expect(page.locator('h1')).to_be_visible()\n"
        "    assert 'sync_ip' in note\n"
    )
    fixed_imports = _normalize_playwright_imports(typo_imports)
    assert "from playwright.sync_api import Page, expect\n" in fixed_imports
    assert "from playwright.sync_api import sync_playwright\n" in fixed_imports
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
