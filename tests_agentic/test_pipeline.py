from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from agentic_qa import pipeline


def test_build_pipeline_stages_full_default() -> None:
    stages = pipeline.build_pipeline_stages(
        target="live",
        fixtures="fixtures",
        artifacts_dir="out_art",
        model="gemini-3.5-flash-lite",
        python_executable="python-test",
    )
    names = [s.name for s in stages]
    assert names == [
        "Phase 1 (Deterministic Playwright)",
        "Phase 2A (Advisory LangGraph)",
        "Phase 2B (Extensions)",
        "Phase 3 (Benchmark)",
        "Phase 4A (Dashboard)",
    ]
    assert stages[0].command == [
        "python-test",
        "-m",
        "pytest",
        "tests",
        "-v",
        "--target",
        "live",
        "--junitxml",
        "out_art/phase1/junit.xml",
    ]
    assert "--with-personas" in stages[2].command
    assert "--model" in stages[1].command
    assert "--model" in stages[3].command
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
    with patch("agentic_qa.pipeline._default_runner", return_value=0) as mock_run:
        rc = pipeline.main(
            ["--artifacts-dir", str(tmp_path), "--skip-agentic", "--skip-benchmark"]
        )
    assert rc == 0
    assert mock_run.call_count == 3

    with patch("agentic_qa.pipeline._default_runner", side_effect=[1, 0, 0]):
        rc_fail = pipeline.main(
            ["--artifacts-dir", str(tmp_path), "--skip-agentic", "--skip-benchmark"]
        )
    assert rc_fail == 1
