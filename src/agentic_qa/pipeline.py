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
    live: bool = False,
    target: str | None = None,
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
    is_live = live or (target == "live")
    py = python_executable or sys.executable
    art = Path(artifacts_dir)
    phase1_junit = art / "phase1" / "junit.xml"
    phase2a_dir = art / "phase2a"
    phase2b_dir = art / "phase2b"
    phase3_dir = art / "phase3"
    dashboard_dir = art / "dashboard"

    p1_cmd = [
        py,
        "-m",
        "pytest",
        "tests",
        "-v",
    ]
    if is_live:
        p1_cmd.append("--live")
    elif fixtures != "fixtures":
        p1_cmd.extend(["--fixtures-dir", fixtures])
    p1_cmd.extend(["--junitxml", str(phase1_junit)])

    stages: list[PipelineStage] = [
        PipelineStage(
            name="Phase 1 (Deterministic Playwright)",
            command=p1_cmd,
        )
    ]

    p2a_cmd = [
        py,
        "-m",
        "agentic_qa.cli",
        *(["--live"] if is_live else []),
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
            *(["--live"] if is_live else []),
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
        "--static-only",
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
    phase1_dir = Path(artifacts_dir) / "phase1"
    phase1_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale Phase 1 JUnit XML before starting so crashes never feed old results to the dashboard.
    if any("Phase 1" in s.name for s in stages):
        (phase1_dir / "junit.xml").unlink(missing_ok=True)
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
        description=(
            "Run the full QA pipeline (Phases 1, 2A, 2B, 3, and 4A) against local fixtures/ "
            "(or live site with --live) and launch both interactive dashboards by default."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run Phases 1, 2A, and 2B read-only against https://sharda-engg.in (default: local fixtures/).",
    )
    parser.add_argument(
        "--target",
        choices=["fixtures", "live"],
        default=None,
        help="Backward-compatible target selector: 'fixtures' (default) or 'live' (shorthand: --live).",
    )
    parser.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static site mirror for Phases 1, 2A, 2B, and 3.",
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
    parser.add_argument(
        "--no-serve",
        action="store_true",
        help="Exit after generating dashboard artifacts instead of starting both interactive dashboard servers.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for the interactive dashboards (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for Main QA Dashboard (default: 8000).",
    )
    parser.add_argument(
        "--lab-port",
        type=int,
        default=8010,
        help="Bind port for standalone Enquiry Lab dashboard (default: 8010).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.live and args.target == "fixtures":
        print("Cannot combine --live with --target fixtures.", file=sys.stderr)
        return 2

    is_live = args.live or (args.target == "live")
    stages = build_pipeline_stages(
        live=is_live,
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
    art = Path(args.artifacts_dir)
    print(
        f"Completed {len(results)}/{len(stages)} stages in {total_elapsed}s | "
        f"dashboard={art / 'dashboard' / 'index.html'}",
        flush=True,
    )

    if not args.no_serve and not (args.fail_fast and failed):
        from agentic_qa.dashboard_server import serve_dashboards

        phase1_junit = art / "phase1" / "junit.xml"
        dash_rc = serve_dashboards(
            artifacts_dir=art,
            output_dir=art / "dashboard",
            lab_output_dir=art / "enquiry_lab",
            host=args.host,
            port=args.port,
            lab_port=args.lab_port,
            fixtures_dir=Path(args.fixtures),
            phase1_junit=phase1_junit if phase1_junit.is_file() else None,
        )
        if failed:
            return 1
        return int(dash_rc or 0)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
