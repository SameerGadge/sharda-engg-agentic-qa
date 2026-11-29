from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_qa import cli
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
