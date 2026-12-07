from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Sequence


@dataclass(frozen=True)
class PipelineStage:
    name: str
    command: list[str]


@dataclass(frozen=True)
class StageResult:
    name: str
    command: list[str]
    returncode: int
    duration_seconds: float


def build_pipeline_stages(
    *,
    target: str = "fixtures",
    fixtures: str = "fixtures",
    artifacts_dir: str = "artifacts",
    model: str | None = None,
    with_personas: bool = True,
    skip_phase2b: bool = False,
    skip_benchmark: bool = False,
    skip_agentic: bool = False,
    with_agentic_tests: bool = False,
    quiet: bool = False,
    pdf: bool = False,
    pdf_path: str | None = None,
    python_executable: str | None = None,
) -> list[PipelineStage]:
    """Build the ordered list of commands for the full QA pipeline."""
    py = python_executable or sys.executable
    art = Path(artifacts_dir)
    phase1_junit = art / "phase1" / "junit.xml"
    phase2a_dir = art / "phase2a"
    phase2b_dir = art / "phase2b"
    phase3_dir = art / "phase3"
    dashboard_dir = art / "dashboard"

    stages: list[PipelineStage] = [
        PipelineStage(
            name="Phase 1 (Deterministic Playwright)",
            command=[
                py,
                "-m",
                "pytest",
                "tests",
                "-v",
                "--target",
                target,
                "--junitxml",
                str(phase1_junit),
            ],
        )
    ]

    p2a_cmd = [
        py,
        "-m",
        "agentic_qa.cli",
        "--target",
        target,
        "--fixtures",
        fixtures,
        "--output-dir",
        str(phase2a_dir),
    ]
    if skip_agentic:
        p2a_cmd.append("--explore-only")
    elif model:
        p2a_cmd.extend(["--model", model])
    if quiet:
        p2a_cmd.append("--quiet")

    stages.append(
        PipelineStage(
            name="Phase 2A (Explorer only)" if skip_agentic else "Phase 2A (Advisory LangGraph)",
            command=p2a_cmd,
        )
    )

    if not skip_agentic and not skip_phase2b:
        p2b_cmd = [
            py,
            "-m",
            "agentic_qa.cli",
            "--phase2b",
            "--target",
            target,
            "--fixtures",
            fixtures,
            "--output-dir",
            str(phase2b_dir),
        ]
        if with_personas:
            p2b_cmd.append("--with-personas")
        if model:
            p2b_cmd.extend(["--model", model])
        if quiet:
            p2b_cmd.append("--quiet")
        stages.append(PipelineStage(name="Phase 2B (Extensions)", command=p2b_cmd))

    if not skip_benchmark:
        p3_cmd = [
            py,
            "-m",
            "agentic_qa.benchmark.runner",
            "--fixtures",
            fixtures,
            "--output-dir",
            str(phase3_dir),
        ]
        if skip_agentic:
            p3_cmd.append("--skip-agentic")
        elif model:
            p3_cmd.extend(["--model", model])
        stages.append(
            PipelineStage(
                name="Phase 3 (Benchmark - deterministic)"
                if skip_agentic
                else "Phase 3 (Benchmark)",
                command=p3_cmd,
            )
        )

    dash_cmd = [
        py,
        "-m",
        "agentic_qa.dashboard",
        "--artifacts-dir",
        str(art),
        "--output-dir",
        str(dashboard_dir),
        "--phase1-junit",
        str(phase1_junit),
    ]
    if pdf_path:
        dash_cmd.extend(["--pdf-path", pdf_path])
    elif pdf:
        dash_cmd.append("--pdf")

    stages.append(
        PipelineStage(
            name="Phase 4A (Dashboard)",
            command=dash_cmd,
        )
    )

    if with_agentic_tests:
        stages.append(
            PipelineStage(
                name="Agentic Suite Unit/Integration Tests",
                command=[
                    py,
                    "-m",
                    "pytest",
                    "-v",
                    "tests_agentic",
                    "--noconftest",
                    "-o",
                    "addopts=",
                ],
            )
        )

    return stages


def _default_runner(cmd: Sequence[str]) -> int:
    completed = subprocess.run(list(cmd), check=False)
    return int(completed.returncode)


def run_pipeline(
    stages: Sequence[PipelineStage],
    *,
    artifacts_dir: str | Path = "artifacts",
    fail_fast: bool = False,
    runner: Callable[[Sequence[str]], int] | None = None,
) -> list[StageResult]:
    """Execute *stages* sequentially, ensuring output directories exist."""
    active_runner = runner or _default_runner
    (Path(artifacts_dir) / "phase1").mkdir(parents=True, exist_ok=True)
    results: list[StageResult] = []
    total = len(stages)

    for idx, stage in enumerate(stages, start=1):
        print(f"\n=== [{idx}/{total}] {stage.name} ===", flush=True)
        print(f"$ {' '.join(stage.command)}", flush=True)
        t0 = time.monotonic()
        rc = active_runner(stage.command)
        elapsed = round(time.monotonic() - t0, 2)
        results.append(
            StageResult(
                name=stage.name,
                command=list(stage.command),
                returncode=rc,
                duration_seconds=elapsed,
            )
        )
        status = "PASS" if rc == 0 else f"FAIL (exit {rc})"
        print(f"--- [{idx}/{total}] {stage.name}: {status} in {elapsed}s ---", flush=True)
        if rc != 0 and fail_fast:
            break

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-pipeline",
        description="Run the full QA pipeline (Phases 1, 2A, 2B, 3, and 4A dashboard) in one go.",
    )
    parser.add_argument(
        "--target",
        choices=["fixtures", "live"],
        default="fixtures",
        help="Target for Phases 1, 2A, and 2B: 'fixtures' (default) or 'live' (read-only).",
    )
    parser.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static site mirror for Phases 2A, 2B, and 3.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Root directory for all generated artifacts (default: artifacts).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Gemini model override for Phases 2A, 2B, and 3.",
    )
    parser.add_argument(
        "--no-personas",
        action="store_true",
        help="Disable simulated persona journeys in Phase 2B.",
    )
    parser.add_argument(
        "--skip-phase2b",
        action="store_true",
        help="Skip Phase 2B extensions (a11y, visual review, personas).",
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip Phase 3 bug-injection benchmark.",
    )
    parser.add_argument(
        "--skip-agentic",
        action="store_true",
        help="No-LLM mode: runs Phase 1, Phase 2A Explorer only, Phase 3 --skip-agentic, and Phase 4A dashboard.",
    )
    parser.add_argument(
        "--with-agentic-tests",
        action="store_true",
        help="Also run tests_agentic/ unit and integration tests at the end.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately if any stage exits non-zero (default continues so the dashboard still builds).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Pass --quiet to Phase 2A/2B agentic-qa runs.",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Also export the generated dashboard report as a PDF.",
    )
    parser.add_argument(
        "--pdf-path",
        default=None,
        help="Optional output path for the exported PDF report (implies --pdf).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    stages = build_pipeline_stages(
        target=args.target,
        fixtures=args.fixtures,
        artifacts_dir=args.artifacts_dir,
        model=args.model,
        with_personas=not args.no_personas,
        skip_phase2b=args.skip_phase2b,
        skip_benchmark=args.skip_benchmark,
        skip_agentic=args.skip_agentic,
        with_agentic_tests=args.with_agentic_tests,
        quiet=args.quiet,
        pdf=args.pdf,
        pdf_path=args.pdf_path,
    )

    t0 = time.monotonic()
    results = run_pipeline(
        stages,
        artifacts_dir=args.artifacts_dir,
        fail_fast=args.fail_fast,
    )
    total_elapsed = round(time.monotonic() - t0, 2)

    print("\n=== Pipeline Summary ===", flush=True)
    failed = 0
    for r in results:
        label = "PASS" if r.returncode == 0 else f"FAIL({r.returncode})"
        if r.returncode != 0:
            failed += 1
        print(f"  - {r.name}: {label} ({r.duration_seconds}s)", flush=True)
    print(
        f"Completed {len(results)}/{len(stages)} stages in {total_elapsed}s | "
        f"dashboard={Path(args.artifacts_dir) / 'dashboard' / 'index.html'}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
