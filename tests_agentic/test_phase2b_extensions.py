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
