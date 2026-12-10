from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_qa.models import HealProposal
from agentic_qa.nodes.a11y import run_axe_scan
from agentic_qa.nodes.healer import heal_test_file
from agentic_qa.nodes.personas import PERSONA_CONFIGS, _simulate_persona_journey
from agentic_qa.nodes.visual_reviewer import capture_review_screenshots
from agentic_qa.phase2b_graph import build_phase2b_graph, phase2b_reporter_node
from agentic_qa.server import serve_fixtures


def test_axe_scan_screenshots_and_personas_against_fixtures(tmp_path: Path) -> None:
    with serve_fixtures("fixtures") as base_url:
        # 1. axe-core accessibility scan (iframes=False)
        a11y = run_axe_scan(base_url)
        assert a11y.url == base_url
        assert isinstance(a11y.violations_count, int)

        # 2. Multimodal screenshot capture
        captured = capture_review_screenshots(base_url, tmp_path / "screenshots")
        labels = [label for label, _ in captured]
        assert labels == ["desktop_1280", "mobile_375_closed", "mobile_375_menu_open"]
        for _, path in captured:
            assert path.is_file() and path.stat().st_size > 1000

        # 3. Simulated persona journeys (window.open stubbed)
        for cfg in PERSONA_CONFIGS:
            obs = _simulate_persona_journey(base_url, cfg)
            assert obs["section_visible"] is True
            assert obs["whatsapp_stub_captured"] is True
            assert obs["console_errors"] == []


def test_healer_verifies_patch_and_generates_diff(tmp_path: Path) -> None:
    broken_test = tmp_path / "test_drifted.py"
    broken_test.write_text(
        "from playwright.sync_api import Page, expect\n\n"
        "def test_quote_button(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    expect(page.locator('#old-nonexistent-form')).to_be_visible(timeout=500)\n",
        encoding="utf-8",
    )

    healed_code = (
        "from playwright.sync_api import Page, expect\n\n"
        "def test_quote_button(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    expect(page.locator('#enquiry-form')).to_be_visible(timeout=500)\n"
    )
    fake_proposal = HealProposal(
        old_selector="#old-nonexistent-form",
        new_selector="#enquiry-form",
        rationale="Replaced drifted selector with live #enquiry-form ID.",
        updated_code=healed_code,
    )

    fake_structured = SimpleNamespace(invoke=lambda _prompt, **_kw: fake_proposal)
    fake_llm = SimpleNamespace(with_structured_output=lambda _cls: fake_structured)

    with serve_fixtures("fixtures") as base_url:
        with patch("agentic_qa.nodes.healer.build_gemini_llm", return_value=fake_llm):
            res = heal_test_file(
                target_file=broken_test,
                base_url=base_url,
                output_dir=tmp_path / "out",
                create_draft_pr=False,
            )

    assert res.attempted is True
    assert res.healed is True
    assert res.verified_passing is True
    assert res.old_selector == "#old-nonexistent-form"
    assert res.new_selector == "#enquiry-form"
    assert res.draft_pr_url is None
    assert Path(res.patch_path).is_file()
    patch_text = Path(res.patch_path).read_text(encoding="utf-8")
    assert "-    expect(page.locator('#old-nonexistent-form'))" in patch_text
    assert "+    expect(page.locator('#enquiry-form'))" in patch_text


def test_phase2b_graph_and_reporter(tmp_path: Path) -> None:
    graph = build_phase2b_graph()
    assert set(graph.nodes.keys()) >= {
        "a11y",
        "visual_reviewer",
        "personas",
        "healer",
        "phase2b_reporter",
    }

    out = phase2b_reporter_node(
        {
            "base_url": "http://127.0.0.1:8000",
            "output_dir": str(tmp_path),
            "a11y_report": {"violations_count": 0},
            "visual_review": {"overall_status": "pass"},
            "heal_result": {"attempted": False, "rationale": "none"},
        }
    )
    assert Path(out["phase2b_report_path"]).is_file()
    summary = json.loads((tmp_path / "phase2b_summary.json").read_text(encoding="utf-8"))
    assert summary["a11y_violations_count"] == 0
    assert summary["visual_status"] == "pass"

    from agentic_qa.nodes.healer import healer_node

    skipped = healer_node({"output_dir": str(tmp_path / "skip_heal"), "base_url": "http://127.0.0.1:8000"})
    assert skipped["heal_result"]["attempted"] is False
    assert skipped["heal_result"]["verified_passing"] is False


def test_healer_rejects_empty_fallback_and_dirty_pr_tree(tmp_path: Path) -> None:
    import pytest
    from agentic_qa.models import ExecutionResult
    from agentic_qa.nodes.healer import _create_draft_pr

    broken_test = tmp_path / "test_bad.py"
    broken_test.write_text(
        "def test_ok(page, base_url):\n    page.goto(base_url)\n",
        encoding="utf-8",
    )
    fake_exec = ExecutionResult(
        exit_code=1,
        total=1,
        passed=0,
        failed=1,
        errors=0,
        skipped=0,
        duration_seconds=0.1,
        test_file_path=str(broken_test),
        junit_xml_path=str(tmp_path / "j.xml"),
        stdout="FAILED",
        stderr="",
    )
    fake_proposal = HealProposal(
        old_selector="#missing-selector",
        new_selector="#other-selector",
        rationale="Could not replace cleanly.",
        updated_code="",
    )
    fake_structured = SimpleNamespace(invoke=lambda _prompt, **_kw: fake_proposal)
    fake_llm = SimpleNamespace(with_structured_output=lambda _cls: fake_structured)

    with (
        patch("agentic_qa.nodes.healer.run_sandboxed_pytest", return_value=fake_exec),
        patch("agentic_qa.nodes.healer._fetch_live_html_snapshot", return_value="<html></html>"),
        patch("agentic_qa.nodes.healer.build_gemini_llm", return_value=fake_llm),
    ):
        res = heal_test_file(
            target_file=broken_test,
            base_url="http://127.0.0.1:8000",
            output_dir=tmp_path / "out",
        )
    assert res.attempted is True
    assert res.healed is False
    assert res.verified_passing is False
    assert not (tmp_path / "out" / "healer" / "heal.patch").exists()

    with patch("agentic_qa.nodes.healer.subprocess.run") as mock_run:
        mock_run.return_value = SimpleNamespace(stdout=" M dirty.py\n")
        with pytest.raises(RuntimeError, match="uncommitted changes"):
            _create_draft_pr(Path("tests/test_a.py"), "diff", tmp_path / "body.md", "title")


def test_healer_integrity_guards_scoped_replace_and_git_rollback(tmp_path: Path) -> None:
    import pytest
    from agentic_qa.models import ExecutionResult
    from agentic_qa.nodes.healer import (
        _create_draft_pr,
        _replace_selector_in_strings,
        _validate_healed_code_integrity,
    )

    # Scoped string replacement must not corrupt Python identifiers or comments
    src = (
        "def test_btn(page, base_url):\n"
        "    # click button element\n"
        "    submit_button = page.locator('button.nav-toggle')\n"
        "    expect(submit_button).to_be_visible()\n"
    )
    replaced, count = _replace_selector_in_strings(src, "button", "a")
    assert count == 1
    assert "submit_button = page.locator('a.nav-toggle')" in replaced
    assert "# click button element" in replaced

    # Integrity checks reject deleted tests, weakened assertions, added skips, and unsafe imports
    orig = (
        "from playwright.sync_api import Page, expect\n\n"
        "def test_quote(page: Page, base_url: str) -> None:\n"
        "    page.goto(base_url, wait_until='load')\n"
        "    expect(page.locator('#old-form')).to_be_visible()\n"
    )
    assert any("removed" in m for m in _validate_healed_code_integrity(orig, "def test_other(): assert True\n"))
    assert any(
        "weakened assertions" in m
        for m in _validate_healed_code_integrity(
            orig,
            "from playwright.sync_api import Page\ndef test_quote(page: Page, base_url: str) -> None:\n    assert True\n",
        )
    )
    assert any(
        "skip/xfail" in m
        for m in _validate_healed_code_integrity(
            orig,
            "import pytest\nfrom playwright.sync_api import Page, expect\n"
            "@pytest.mark.skip(reason='broken')\n"
            "def test_quote(page: Page, base_url: str) -> None:\n"
            "    expect(page.locator('#new')).to_be_visible()\n",
        )
    )
    assert any(
        "Unsafe change" in m
        for m in _validate_healed_code_integrity(
            orig,
            "import os\nfrom playwright.sync_api import Page, expect\n"
            "def test_quote(page: Page, base_url: str) -> None:\n"
            "    os.system('echo hi')\n"
            "    expect(page.locator('#new')).to_be_visible()\n",
        )
    )

    # Early returns (missing file / already passing) still write heal_summary.json
    missing_res = heal_test_file(
        target_file=tmp_path / "does_not_exist.py",
        base_url="http://127.0.0.1:8000",
        output_dir=tmp_path / "out_missing",
    )
    assert missing_res.attempted is False
    assert (tmp_path / "out_missing" / "healer" / "heal_summary.json").is_file()

    passing_test = tmp_path / "test_passing.py"
    passing_test.write_text(orig, encoding="utf-8")
    fake_pass_exec = ExecutionResult(
        exit_code=0,
        total=1,
        passed=1,
        failed=0,
        errors=0,
        skipped=0,
        duration_seconds=0.1,
        test_file_path=str(passing_test),
        junit_xml_path=str(tmp_path / "j.xml"),
        stdout="1 passed",
        stderr="",
    )
    with patch("agentic_qa.nodes.healer.run_sandboxed_pytest", return_value=fake_pass_exec):
        pass_res = heal_test_file(
            target_file=passing_test,
            base_url="http://127.0.0.1:8000",
            output_dir=tmp_path / "out_pass",
        )
    assert pass_res.verified_passing is True
    assert (tmp_path / "out_pass" / "healer" / "heal_summary.json").is_file()

    # _create_draft_pr rejects out-of-repo absolute paths and resets dirty tree on commit failure
    with pytest.raises(RuntimeError, match="outside repository root"):
        _create_draft_pr(Path("/tmp/outside.py"), "diff", tmp_path / "body.md", "title")

    git_calls: list[list[str]] = []

    def fake_git(cmd, **_kw):
        git_calls.append(list(cmd))
        if cmd[:2] == ["git", "status"]:
            return SimpleNamespace(stdout="")
        if cmd[:3] == ["git", "rev-parse", "--abbrev-ref"]:
            return SimpleNamespace(stdout="main\n")
        if cmd[:2] == ["git", "commit"]:
            raise subprocess.CalledProcessError(1, cmd, stderr="commit hook failed")
        return SimpleNamespace(stdout="")

    import subprocess

    with patch("agentic_qa.nodes.healer.subprocess.run", side_effect=fake_git):
        with pytest.raises(subprocess.CalledProcessError):
            _create_draft_pr(Path("tests/test_a.py"), "diff", tmp_path / "body.md", "line1\nline2")

    assert ["git", "reset", "--hard", "HEAD"] in git_calls
    assert ["git", "checkout", "main"] in git_calls
    assert any(c[:3] == ["git", "branch", "-D"] for c in git_calls)
    commit_cmd = next(c for c in git_calls if c[:2] == ["git", "commit"])
    assert "\n" not in commit_cmd[3]


def test_personas_ground_truth_pinning_and_visual_reviewer_drifted_nav(tmp_path: Path) -> None:
    from agentic_qa.models import PersonaResult
    from agentic_qa.nodes.personas import personas_node

    # Personas node enforces observed whatsapp_stub_captured=False and identity fields
    fake_obs = {
        "persona_id": "walkin_customer",
        "persona_name": "Walk-in Customer",
        "viewport": "375x812",
        "section_visible": True,
        "section_excerpt": "",
        "contact_excerpt": "",
        "footer_excerpt": "",
        "whatsapp_stub_captured": False,
        "console_errors": ["Uncaught pageerror: boom"],
    }
    hallucinated = PersonaResult(
        persona_id="wrong_id",
        persona_name="Wrong",
        viewport="999x999",
        goal_completed=True,
        clarity_score=5,
    )
    llm_build_calls: list[object] = []

    def fake_build_llm(**kw):
        llm_build_calls.append(kw)
        return SimpleNamespace(
            with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _p: hallucinated.model_copy())
        )

    with (
        patch("agentic_qa.nodes.personas._simulate_persona_journey", return_value=fake_obs),
        patch("agentic_qa.nodes.personas.build_gemini_llm", side_effect=fake_build_llm),
    ):
        out = personas_node({"base_url": "http://127.0.0.1:8000", "output_dir": str(tmp_path / "per")})

    assert len(llm_build_calls) == 2
    first_res = out["personas_report"]["results"][0]
    assert first_res["persona_id"] == "walkin_customer"
    assert first_res["viewport"] == "375x812"
    assert first_res["goal_completed"] is False
    assert first_res["console_errors"] == ["Uncaught pageerror: boom"]

    # Visual reviewer tolerates missing/drifted button.nav-toggle without crashing Phase 2B
    no_toggle_html = tmp_path / "drifted.html"
    no_toggle_html.write_text("<!doctype html><html><body><h1>Drifted nav</h1></body></html>", encoding="utf-8")
    captured = capture_review_screenshots(no_toggle_html.resolve().as_uri(), tmp_path / "vis_shots")
    assert [label for label, _ in captured] == [
        "desktop_1280",
        "mobile_375_closed",
        "mobile_375_menu_open",
    ]
    assert all(p.is_file() for _, p in captured)


def test_wave1_healer_syntax_error_security_eof_diff_and_path_traversal(tmp_path: Path) -> None:
    import pytest
    from agentic_qa.nodes.healer import (
        _build_git_unified_diff,
        _create_draft_pr,
        _repo_relative_path,
        _validate_healed_code_integrity,
    )

    # C2: SyntaxError in original_code must NOT skip AST security validation of candidate_code
    broken_orig = "def test_broken(:\n    pass\n"
    evil_cand = "import os\ndef test_broken():\n    os.system('echo pwned')\n    assert True\n"
    issues = _validate_healed_code_integrity(broken_orig, evil_cand)
    assert any("Disallowed import `os`" in msg for msg in issues)

    # H9a: Unified diff without trailing newline includes `\ No newline at end of file`
    diff_text = _build_git_unified_diff(
        "def test_a():\n    assert 1 == 1",
        "def test_a():\n    assert 2 == 2\n",
        rel_target=Path("tests/t.py"),
    )
    assert "\\ No newline at end of file\n" in diff_text
    assert "-    assert 1 == 1\n" in diff_text
    assert "+    assert 2 == 2\n" in diff_text

    # H9b: Relative `../outside` path resolves outside repo and is rejected by _create_draft_pr
    outside_rel = _repo_relative_path(Path("../outside_repo_test.py"), repo_root=tmp_path)
    assert outside_rel.is_absolute()
    with pytest.raises(RuntimeError, match="outside repository root"):
        _create_draft_pr(Path("../outside_repo_test.py"), diff_text, tmp_path / "body.md", "title")


def test_wave2_personas_survives_drifted_site_and_healer_class_and_counter_guards(
    tmp_path: Path,
) -> None:
    from agentic_qa.nodes.healer import _validate_healed_code_integrity
    from agentic_qa.nodes.personas import PERSONA_CONFIGS, _simulate_persona_journey

    # H12: broken site without #auto or #enquiry-form records step_errors instead of crashing Phase 2B
    broken_html = tmp_path / "broken_site.html"
    broken_html.write_text("<!doctype html><html><body><h1>Broken Page</h1></body></html>", encoding="utf-8")
    with patch("agentic_qa.nodes.personas.PERSONA_STEP_TIMEOUT_MS", 500):
        obs = _simulate_persona_journey(broken_html.resolve().as_uri(), PERSONA_CONFIGS[1])
    assert obs["whatsapp_stub_captured"] is False
    assert len(obs["step_errors"]) >= 1

    # M9: healer integrity catches removed Test* class method, added pytestmark skip, and duplicate unsafe calls
    orig_cls = "class TestSuite:\n    def test_one(self):\n        assert 1 + 1 == 2\n"
    removed_cls = "class TestSuite:\n    pass\n"
    assert any("TestSuite.test_one" in msg for msg in _validate_healed_code_integrity(orig_cls, removed_cls))

    skipped_mod = "import pytest\npytestmark = pytest.mark.skip\n" + orig_cls
    assert any("pytestmark" in msg for msg in _validate_healed_code_integrity(orig_cls, skipped_mod))

    orig_one_open = "def test_x():\n    open('a')\n    assert 1 + 1 == 2\n"
    cand_two_open = "def test_x():\n    open('a')\n    open('b')\n    assert 1 + 1 == 2\n"
    assert any("Unsafe change rejected" in msg for msg in _validate_healed_code_integrity(orig_one_open, cand_two_open))


def test_wave3_a11y_and_visual_reviewer_nodes(tmp_path: Path) -> None:
    import pytest
    from agentic_qa.models import A11yReport, VisualReviewReport
    from agentic_qa.nodes.a11y import a11y_node
    from agentic_qa.nodes.visual_reviewer import visual_reviewer_node

    fake_a11y = A11yReport(
        url="http://127.0.0.1:8000",
        violations_count=0,
        passes_count=20,
        violations=[],
    )
    with patch("agentic_qa.nodes.a11y.run_axe_scan", return_value=fake_a11y):
        a_out = a11y_node({"base_url": "http://127.0.0.1:8000", "output_dir": str(tmp_path / "a11y")})
    assert a_out["a11y_report"]["passes_count"] == 20
    assert (tmp_path / "a11y" / "a11y_report.json").is_file()
    assert (tmp_path / "a11y" / "a11y_report.md").is_file()

    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    fake_vis = VisualReviewReport(overall_status="pass", summary="Looks clean", findings=[])
    fake_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _msgs: fake_vis)
    )
    with (
        patch("agentic_qa.nodes.visual_reviewer.capture_review_screenshots", return_value=[("desktop_1280", shot)]),
        patch("agentic_qa.nodes.visual_reviewer.build_gemini_llm", return_value=fake_llm),
    ):
        v_out = visual_reviewer_node({"base_url": "http://127.0.0.1:8000", "output_dir": str(tmp_path / "vis")})
    assert v_out["visual_review"]["overall_status"] == "pass"
    assert (tmp_path / "vis" / "visual_review.json").is_file()

    none_llm = SimpleNamespace(
        with_structured_output=lambda _cls: SimpleNamespace(invoke=lambda _msgs: None)
    )
    with (
        patch("agentic_qa.nodes.visual_reviewer.capture_review_screenshots", return_value=[("desktop_1280", shot)]),
        patch("agentic_qa.nodes.visual_reviewer.build_gemini_llm", return_value=none_llm),
    ):
        with pytest.raises(RuntimeError, match="no structured VisualReviewReport"):
            visual_reviewer_node({"base_url": "http://127.0.0.1:8000", "output_dir": str(tmp_path / "vis2")})


def test_wave_a_healer_blocks_stdlib_reexport_and_coding_cookie() -> None:
    from agentic_qa.nodes.healer import _validate_healed_code_integrity

    # H1: original file legitimately imports typing & urllib.parse; healer must still block `from typing import sys`
    orig = (
        "from typing import TYPE_CHECKING\n"
        "from urllib.parse import urlparse\n"
        "def test_ok(page, base_url):\n"
        "    assert urlparse(base_url).scheme in {'http', 'https'}\n"
    )
    bad_reexport = "from typing import sys\n" + orig
    issues = _validate_healed_code_integrity(orig, bad_reexport)
    assert any("Unsafe change rejected" in msg for msg in issues)

    # C1: healer rejects PEP 263 coding cookie added to candidate
    bad_cookie = "# coding: raw_unicode_escape\n" + orig
    cookie_issues = _validate_healed_code_integrity(orig, bad_cookie)
    assert any("PEP 263" in msg for msg in cookie_issues)

    # All real Phase 1 test files remain valid against themselves
    for test_path in sorted(Path("tests").glob("test_*.py")):
        src = test_path.read_text(encoding="utf-8")
        assert _validate_healed_code_integrity(src, src) == [], f"Unexpected issue in {test_path}"


def test_wave_b_healer_class_annassign_pytestmark_and_fstring_escape() -> None:
    import ast
    from agentic_qa.nodes.healer import _replace_selector_in_strings, _validate_healed_code_integrity

    orig_cls = (
        "import pytest\n"
        "class TestEnquiry:\n"
        "    def test_one(self):\n"
        "        assert 1 + 1 == 2\n"
    )
    # M5: class decorator, class-body pytestmark, and annotated pytestmark skips all rejected
    for cand in (
        "import pytest\n@pytest.mark.skip(reason='bypass')\nclass TestEnquiry:\n    def test_one(self):\n        assert 1 + 1 == 2\n",
        "import pytest\nclass TestEnquiry:\n    pytestmark = pytest.mark.skip(reason='bypass')\n    def test_one(self):\n        assert 1 + 1 == 2\n",
        "from typing import Any\nimport pytest\npytestmark: Any = pytest.mark.xfail(reason='bypass')\nclass TestEnquiry:\n    def test_one(self):\n        assert 1 + 1 == 2\n",
    ):
        issues = _validate_healed_code_integrity(orig_cls, cand)
        assert any("pytestmark" in msg for msg in issues), f"Expected skip rejection for:\n{cand}"

    # L2: triple-quoted f-string trailing quote must remain valid Python
    fstr_src = 'val = "x"\ns = f"""hello {val} #old"""\n'
    replaced, count = _replace_selector_in_strings(fstr_src, "#old", '#new"')
    assert count == 1
    ast.parse(replaced)
