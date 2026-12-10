from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

from urllib.parse import urlparse

from agentic_qa.model_rotation import ROTATION_MODELS
from agentic_qa.server import serve_fixtures
from agentic_qa.utils import LIVE_SITE_URL, is_local_http_url


def explorer_node(state: dict) -> dict:
    from agentic_qa.nodes.explorer import explorer_node as _explorer_node

    return _explorer_node(state)


def build_phase2a_graph():
    from agentic_qa.graph import build_phase2a_graph as _build

    return _build()


def build_phase2b_graph():
    from agentic_qa.phase2b_graph import build_phase2b_graph as _build

    return _build()


def _is_local_url(url: str) -> bool:
    return is_local_http_url(url)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-qa",
        description="Phase 2A/2B LangGraph QA pipeline (advisory) for local fixtures or live site.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Target the live site (https://sharda-engg.in, read-only) instead of local fixtures/.",
    )
    parser.add_argument(
        "--target",
        choices=["fixtures", "live"],
        default=None,
        help="Target to test: 'fixtures' (default) or 'live' (shorthand: --live).",
    )
    parser.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static site mirror (used by default when --live and --base-url are omitted).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional explicit base URL (must be localhost/127.0.0.1 unless --allow-live-readonly is set).",
    )
    parser.add_argument(
        "--allow-live-readonly",
        action="store_true",
        help="Allow read-only targeting of a non-local URL.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for pipeline outputs (defaults to artifacts/phase2a or artifacts/phase2b).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Gemini model name, comma-separated rotation list, or 'rotate' "
            f"(defaults to GEMINI_MODEL env var or rotating {', '.join(ROTATION_MODELS)})."
        ),
    )
    parser.add_argument(
        "--publish-issue",
        action="store_true",
        help="Create a GitHub issue via `gh` when triage recommends opening one.",
    )
    parser.add_argument(
        "--explore-only",
        action="store_true",
        help="Run only the deterministic Explorer node (no Gemini API key required).",
    )
    parser.add_argument(
        "--phase2b",
        action="store_true",
        help="Run Phase 2B extensions (axe-core, multimodal screenshot review, optional personas, healer).",
    )
    parser.add_argument(
        "--with-personas",
        action="store_true",
        help="Include simulated persona journeys in Phase 2B.",
    )
    parser.add_argument(
        "--heal-file",
        default=None,
        help="Path to a failing Playwright test file for the Phase 2B Healer to repair.",
    )
    parser.add_argument(
        "--create-draft-pr",
        action="store_true",
        help="Open a GitHub Draft PR if the Phase 2B Healer produces a verified passing patch.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Launch Chromium with a visible browser window instead of headless mode.",
    )
    parser.add_argument(
        "--slowmo",
        type=int,
        default=0,
        help="Slow down Playwright operations by N milliseconds (useful with --headed).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live node-start logs, streamed pytest lines, and per-node summaries.",
    )
    return parser


def _format_node_summary(node_name: str, node_out: dict) -> list[str]:
    """Return concise human-readable summary lines for a completed LangGraph node."""
    lines: list[str] = []
    if node_name == "explorer":
        inv = node_out.get("inventory") or {}
        mob = inv.get("mobile_metrics") or {}
        lines.append(
            f"  title={inv.get('title')!r}, nav_links={len(inv.get('nav_links', []))}, "
            f"forms={len(inv.get('forms', []))}, media={len(inv.get('media', []))}, "
            f"mobile_overflow={mob.get('has_horizontal_overflow')}"
        )
    elif node_name == "planner":
        plan = node_out.get("plan") or {}
        cases = plan.get("cases") or []
        lines.append(f"  planned {len(cases)} test cases:")
        for c in cases:
            lines.append(f"    - [{str(c.get('priority', '')).upper()}] {c.get('id')}: {c.get('title')}")
    elif node_name == "writer":
        code = node_out.get("generated_test_code") or ""
        path = node_out.get("generated_test_path") or ""
        lines.append(f"  wrote {path} ({len(code.splitlines())} lines)")
    elif node_name == "executor":
        ex = node_out.get("execution") or {}
        lines.append(
            f"  pytest exit={ex.get('exit_code')} | {ex.get('passed')}/{ex.get('total')} passed "
            f"(failed={ex.get('failed')}, errors={ex.get('errors')}, {ex.get('duration_seconds')}s)"
        )
    elif node_name == "triager":
        tr = node_out.get("triage") or {}
        findings = tr.get("findings") or []
        lines.append(
            f"  status={tr.get('overall_status')} | should_open_issue={tr.get('should_open_issue')} | "
            f"findings={len(findings)}"
        )
        for f in findings:
            lines.append(
                f"    - {f.get('test_name')}: {f.get('classification')} ({f.get('severity')})"
            )
    elif node_name == "reporter":
        lines.append(
            f"  report={node_out.get('report_path')} | issue_draft={node_out.get('issue_draft_path')}"
        )
    elif node_name == "a11y":
        a11y = node_out.get("a11y_report") or {}
        ids = [v.get("id") for v in (a11y.get("violations") or [])[:5]]
        extra = f" ({', '.join(str(i) for i in ids)})" if ids else ""
        lines.append(
            f"  violations={a11y.get('violations_count')}, passes={a11y.get('passes_count')}{extra}"
        )
    elif node_name == "visual_reviewer":
        vis = node_out.get("visual_review") or {}
        lines.append(
            f"  status={vis.get('overall_status')} | findings={len(vis.get('findings') or [])} | "
            f"screenshots={len(vis.get('screenshots') or [])}"
        )
    elif node_name == "personas":
        per = node_out.get("personas_report") or {}
        for r in per.get("results") or []:
            lines.append(
                f"    - {r.get('persona_id')}: goal_completed={r.get('goal_completed')}, "
                f"clarity={r.get('clarity_score')}/5"
            )
    elif node_name == "healer":
        heal = node_out.get("heal_result") or {}
        if heal.get("attempted"):
            lines.append(
                f"  healed={heal.get('healed')}, verified_passing={heal.get('verified_passing')}, "
                f"{heal.get('old_selector')} -> {heal.get('new_selector')}"
            )
        else:
            lines.append(f"  skipped ({heal.get('rationale', 'not requested')})")
    elif node_name == "phase2b_reporter":
        lines.append(f"  report={node_out.get('phase2b_report_path')}")
    return lines


def _stream_graph(app, initial_state: dict, verbose: bool = True) -> dict:
    final_state = dict(initial_state)
    t0 = time.monotonic()
    if not verbose:
        for chunk in app.stream(initial_state, stream_mode="updates"):
            for node_name, node_out in chunk.items():
                elapsed = round(time.monotonic() - t0, 2)
                print(f"[{node_name}] completed ({elapsed}s total)", flush=True)
                if isinstance(node_out, dict):
                    final_state.update(node_out)
        return final_state

    node_starts: dict[str, float] = {}
    for item in app.stream(initial_state, stream_mode=["debug", "updates"]):
        if isinstance(item, tuple) and len(item) == 2:
            mode, payload = item
        else:
            mode, payload = "updates", item

        if mode == "debug" and isinstance(payload, dict) and payload.get("type") == "task":
            task_payload = payload.get("payload") or {}
            node_name = task_payload.get("name")
            if node_name:
                node_starts[node_name] = time.monotonic()
                print(f"[{node_name}] starting...", flush=True)
        elif mode == "updates" and isinstance(payload, dict):
            for node_name, node_out in payload.items():
                now = time.monotonic()
                total_elapsed = round(now - t0, 2)
                node_elapsed = round(now - node_starts.get(node_name, now), 2)
                print(
                    f"[{node_name}] completed in {node_elapsed}s ({total_elapsed}s total)",
                    flush=True,
                )
                if isinstance(node_out, dict):
                    final_state.update(node_out)
                    for summary_line in _format_node_summary(node_name, node_out):
                        print(summary_line, flush=True)
    return final_state


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.live and args.target == "fixtures":
        print("Cannot combine --live with --target fixtures.", file=sys.stderr)
        return 2
    if args.base_url and (args.live or args.target):
        print("Pass either --live/--target or --base-url, not both.", file=sys.stderr)
        return 2

    target_mode = "live" if args.live else (args.target or "fixtures")

    if args.base_url:
        parsed_base = urlparse(args.base_url)
        if parsed_base.scheme.lower() not in {"http", "https"} or not parsed_base.hostname:
            print(
                f"Invalid --base-url {args.base_url!r}: must be an http:// or https:// URL with a hostname.",
                file=sys.stderr,
            )
            return 2

    if args.base_url and not _is_local_url(args.base_url) and not args.allow_live_readonly:
        print(
            "Refusing non-local --base-url without --allow-live-readonly "
            "(use --live for read-only live checks or pass --allow-live-readonly).",
            file=sys.stderr,
        )
        return 2

    default_out = "artifacts/phase2b" if args.phase2b else "artifacts/phase2a"
    output_dir = args.output_dir or default_out

    if args.base_url:
        url_ctx = nullcontext(args.base_url.rstrip("/"))
    elif target_mode == "live":
        url_ctx = nullcontext(LIVE_SITE_URL)
    else:
        url_ctx = serve_fixtures(args.fixtures)

    with url_ctx as target_url:
        verbose = not args.quiet
        initial_state = {
            "base_url": target_url,
            "fixtures_dir": str(Path(args.fixtures).resolve()),
            "output_dir": output_dir,
            "model_name": args.model,
            "publish_issue": args.publish_issue,
            "stream_output": verbose,
            "headed": args.headed,
            "slow_mo": max(0, args.slowmo),
            "run_personas": args.with_personas,
            "heal_file": args.heal_file,
            "create_draft_pr": args.create_draft_pr,
        }

        if verbose:
            print(f"Target: {target_url} | Output: {output_dir}", flush=True)

        if args.explore_only:
            if verbose:
                print("[explorer] starting...", flush=True)
            try:
                result = explorer_node(initial_state)
            except ModuleNotFoundError as exc:
                print(
                    f"Missing optional dependency ({exc.name}). Install with: pip install -e '.[agentic]'",
                    file=sys.stderr,
                )
                return 2
            print(f"Explorer inventory written to {Path(output_dir) / 'inventory.json'}")
            print(json.dumps(result["inventory"]["mobile_metrics"], indent=2))
            return 0

        if args.phase2b:
            try:
                app2b = build_phase2b_graph()
            except ModuleNotFoundError as exc:
                print(
                    f"Missing optional dependency ({exc.name}). Install with: pip install -e '.[agentic]'",
                    file=sys.stderr,
                )
                return 2
            final_state = _stream_graph(app2b, initial_state, verbose=verbose)
            a11y = final_state.get("a11y_report") or {}
            visual = final_state.get("visual_review") or {}
            print(
                f"Phase 2B complete | a11y_violations={a11y.get('violations_count')} | "
                f"visual={visual.get('overall_status')} | "
                f"report={final_state['phase2b_report_path']}"
            )
            return 0

        try:
            app2a = build_phase2a_graph()
        except ModuleNotFoundError as exc:
            print(
                f"Missing optional dependency ({exc.name}). Install with: pip install -e '.[agentic]'",
                file=sys.stderr,
            )
            return 2
        final_state = _stream_graph(app2a, initial_state, verbose=verbose)
        triage = final_state["triage"]
        execution = final_state["execution"]
        print(
            f"Phase 2A complete | status={triage['overall_status']} | "
            f"{execution['passed']}/{execution['total']} passed | "
            f"report={final_state['report_path']}"
        )
        if final_state.get("issue_url"):
            print(f"Opened GitHub issue: {final_state['issue_url']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
