from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

from agentic_qa.graph import build_phase2a_graph
from agentic_qa.llm import DEFAULT_GEMINI_MODEL
from agentic_qa.nodes.explorer import explorer_node
from agentic_qa.server import serve_fixtures


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-qa",
        description="Phase 2A LangGraph QA pipeline (advisory) against local fixtures.",
    )
    parser.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static site mirror (used when --base-url is omitted).",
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
        default="artifacts/phase2a",
        help="Directory for Phase 2A outputs (inventory, plan, generated tests, report).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model name (defaults to GEMINI_MODEL env var or {DEFAULT_GEMINI_MODEL}).",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.base_url and not _is_local_url(args.base_url) and not args.allow_live_readonly:
        print(
            "Refusing non-local --base-url without --allow-live-readonly "
            "(per project-context rule #5: keep runs on local fixtures/ by default).",
            file=sys.stderr,
        )
        return 2

    url_ctx = (
        nullcontext(args.base_url)
        if args.base_url
        else serve_fixtures(args.fixtures)
    )

    with url_ctx as target_url:
        initial_state = {
            "base_url": target_url,
            "fixtures_dir": str(Path(args.fixtures).resolve()),
            "output_dir": args.output_dir,
            "model_name": args.model,
            "publish_issue": args.publish_issue,
        }

        if args.explore_only:
            result = explorer_node(initial_state)
            print(f"Explorer inventory written to {Path(args.output_dir) / 'inventory.json'}")
            print(json.dumps(result["inventory"]["mobile_metrics"], indent=2))
            return 0

        app = build_phase2a_graph()
        final_state = dict(initial_state)
        t0 = time.monotonic()
        for chunk in app.stream(initial_state, stream_mode="updates"):
            for node_name, node_out in chunk.items():
                elapsed = round(time.monotonic() - t0, 2)
                print(f"[{node_name}] completed ({elapsed}s total)", flush=True)
                if isinstance(node_out, dict):
                    final_state.update(node_out)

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
