from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from agentic_qa import pipeline


def test_build_pipeline_stages_full_default() -> None:
    # Default runs against local fixtures/ (no --live flag) and builds static dashboard before serving.
    default_stages = pipeline.build_pipeline_stages(
        fixtures="fixtures",
        artifacts_dir="out_art",
        model="gemini-3.5-flash-lite",
        python_executable="python-test",
    )
    assert [s.name for s in default_stages] == [
        "Phase 1 (Deterministic Playwright)",
        "Phase 2A (Advisory LangGraph)",
        "Phase 2B (Extensions)",
        "Phase 3 (Benchmark)",
        "Phase 4A (Dashboard)",
    ]
    assert default_stages[0].command == [
        "python-test",
        "-m",
        "pytest",
        "tests",
        "-v",
        "--junitxml",
        "out_art/phase1/junit.xml",
    ]
    assert "--live" not in default_stages[1].command
    assert "--live" not in default_stages[2].command
    assert "--static-only" in default_stages[4].command

    # Passing live=True (or backward-compatible target="live") emits --live on Phases 1, 2A, and 2B.
    for kwargs in ({"live": True}, {"target": "live"}):
        stages = pipeline.build_pipeline_stages(
            **kwargs,
            fixtures="fixtures",
            artifacts_dir="out_art",
            model="gemini-3.5-flash-lite",
            python_executable="python-test",
        )
        assert stages[0].command == [
            "python-test",
            "-m",
            "pytest",
            "tests",
            "-v",
            "--live",
            "--junitxml",
            "out_art/phase1/junit.xml",
        ]
        assert "--live" in stages[1].command
        assert "--live" in stages[2].command
        assert "--with-personas" in stages[2].command
        assert "--model" in stages[1].command
        assert "--model" in stages[3].command
        assert "--static-only" in stages[4].command
        assert "--phase1-junit" in stages[4].command


def test_build_pipeline_stages_skip_agentic_and_with_tests() -> None:
    stages = pipeline.build_pipeline_stages(
        skip_agentic=True,
        with_agentic_tests=True,
        pdf=True,
        python_executable="python-test",
    )
    names = [s.name for s in stages]
    assert names == [
        "Phase 1 (Deterministic Playwright)",
        "Phase 2A (Explorer only)",
        "Phase 3 (Benchmark - deterministic)",
        "Phase 4A (Dashboard)",
        "Agentic Suite Unit/Integration Tests",
    ]
    assert "--explore-only" in stages[1].command
    assert "--skip-agentic" in stages[2].command
    assert "--pdf" in stages[3].command


def test_run_pipeline_continues_and_reports_failure(tmp_path: Path) -> None:
    stages = [
        pipeline.PipelineStage(name="s1", command=["cmd1"]),
        pipeline.PipelineStage(name="s2", command=["cmd2"]),
        pipeline.PipelineStage(name="s3", command=["cmd3"]),
    ]
    seen: list[list[str]] = []

    def fake_runner(cmd):
        seen.append(list(cmd))
        return 1 if cmd == ["cmd1"] else 0

    results = pipeline.run_pipeline(
        stages,
        artifacts_dir=tmp_path / "artifacts",
        fail_fast=False,
        runner=fake_runner,
    )
    assert (tmp_path / "artifacts" / "phase1").is_dir()
    assert len(results) == 3
    assert seen == [["cmd1"], ["cmd2"], ["cmd3"]]
    assert [r.returncode for r in results] == [1, 0, 0]


def test_run_pipeline_fail_fast(tmp_path: Path) -> None:
    stages = [
        pipeline.PipelineStage(name="s1", command=["cmd1"]),
        pipeline.PipelineStage(name="s2", command=["cmd2"]),
    ]
    results = pipeline.run_pipeline(
        stages,
        artifacts_dir=tmp_path / "artifacts",
        fail_fast=True,
        runner=lambda _cmd: 2,
    )
    assert len(results) == 1
    assert results[0].returncode == 2


def test_main_exit_code_reflects_stage_failures(tmp_path: Path) -> None:
    # Default launches both dashboards after pipeline stages (both fixtures and --live).
    with (
        patch("agentic_qa.pipeline._default_runner", return_value=0) as mock_run,
        patch("agentic_qa.dashboard_server.serve_dashboards", return_value=0) as mock_serve,
    ):
        rc = pipeline.main(
            ["--artifacts-dir", str(tmp_path), "--skip-agentic", "--skip-benchmark"]
        )
    assert rc == 0
    assert mock_run.call_count == 3
    assert "--live" not in mock_run.call_args_list[0][0][0]
    mock_serve.assert_called_once()
    assert mock_serve.call_args.kwargs["port"] == 8000
    assert mock_serve.call_args.kwargs["lab_port"] == 8010

    with (
        patch("agentic_qa.pipeline._default_runner", return_value=0) as mock_live_run,
        patch("agentic_qa.dashboard_server.serve_dashboards", return_value=0) as mock_live_serve,
    ):
        rc_live = pipeline.main(
            ["--live", "--artifacts-dir", str(tmp_path), "--skip-agentic", "--skip-benchmark"]
        )
    assert rc_live == 0
    assert "--live" in mock_live_run.call_args_list[0][0][0]
    assert "--live" in mock_live_run.call_args_list[1][0][0]
    mock_live_serve.assert_called_once()

    # --no-serve skips starting dashboards; non-zero stage exits propagate exit code 1.
    with (
        patch("agentic_qa.pipeline._default_runner", side_effect=[1, 0, 0]),
        patch("agentic_qa.dashboard_server.serve_dashboards", return_value=0) as mock_no_serve,
    ):
        rc_fail = pipeline.main(
            ["--no-serve", "--artifacts-dir", str(tmp_path), "--skip-agentic", "--skip-benchmark"]
        )
    assert rc_fail == 1
    mock_no_serve.assert_not_called()

    # --fail-fast stops on failure and does not launch dashboards.
    with (
        patch("agentic_qa.pipeline._default_runner", side_effect=[1, 0, 0]),
        patch("agentic_qa.dashboard_server.serve_dashboards", return_value=0) as mock_ff_serve,
    ):
        rc_ff = pipeline.main(
            ["--fail-fast", "--artifacts-dir", str(tmp_path), "--skip-agentic", "--skip-benchmark"]
        )
    assert rc_ff == 1
    mock_ff_serve.assert_not_called()

    # Conflicting --live + --target fixtures exits with code 2.
    assert pipeline.main(["--live", "--target", "fixtures"]) == 2


def test_pytest_conftest_rejects_live_and_target_fixtures_conflict() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_metadata_and_nav.py", "--live", "--target", "fixtures", "-k", "test_title"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Cannot combine --live with --target fixtures" in (proc.stdout + proc.stderr)

    proc2 = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_metadata_and_nav.py", "--live", "--fixtures-dir", "fixtures", "-k", "test_title"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode != 0
    assert "Cannot combine --fixtures-dir" in (proc2.stdout + proc2.stderr)


def test_wave2_pipeline_clears_stale_phase1_junit_and_iframe_pageerror_filter(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from agentic_qa.utils import record_first_party_page_error

    art_dir = tmp_path / "art"
    p1_junit = art_dir / "phase1" / "junit.xml"
    p1_junit.parent.mkdir(parents=True, exist_ok=True)
    p1_junit.write_text("<testsuite/>", encoding="utf-8")

    pipeline.run_pipeline(
        [pipeline.PipelineStage(name="Phase 1 (Deterministic Playwright)", command=["true"])],
        artifacts_dir=art_dir,
        runner=lambda _cmd: 1,
    )
    assert not p1_junit.exists()

    sink: list[str] = []
    record_first_party_page_error(
        SimpleNamespace(stack="Error: map fail\n    at https://maps.google.com/api.js:1:2", __str__=lambda self: "Error: map fail"),
        "https://sharda-engg.in",
        sink,
    )
    record_first_party_page_error(
        SimpleNamespace(stack="Error: site bug\n    at https://sharda-engg.in/script.js:10:2", __str__=lambda self: "Error: site bug"),
        "https://sharda-engg.in",
        sink,
    )
    assert len(sink) == 1 and "site bug" in sink[0]


def test_build_pipeline_stages_forwards_custom_fixtures_to_phase1() -> None:
    stages = pipeline.build_pipeline_stages(
        target="fixtures",
        fixtures="/custom/site_mirror",
        skip_agentic=True,
        skip_benchmark=True,
        python_executable="python-test",
    )
    assert "--fixtures-dir" in stages[0].command
    idx = stages[0].command.index("--fixtures-dir")
    assert stages[0].command[idx + 1] == "/custom/site_mirror"


def test_pipeline_main_propagates_serve_dashboards_nonzero_exit(tmp_path: Path) -> None:
    from unittest.mock import patch

    with (
        patch.object(
            pipeline,
            "run_pipeline",
            return_value=[pipeline.StageResult(name="Phase 1", command=["echo"], returncode=0, duration_seconds=0.1)],
        ),
        patch("agentic_qa.dashboard_server.serve_dashboards", return_value=2),
    ):
        rc = pipeline.main(["--artifacts-dir", str(tmp_path / "art"), "--skip-agentic", "--skip-benchmark"])
    assert rc == 2
