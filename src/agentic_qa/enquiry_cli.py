from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
import sys
from urllib.parse import urlparse

from agentic_qa.enquiry_creation import write_template_csv
from agentic_qa.enquiry_tests import run_enquiry_csv
from agentic_qa.server import serve_fixtures
from agentic_qa.utils import LIVE_SITE_URL, is_local_http_url


def _is_local_url(url: str) -> bool:
    return is_local_http_url(url)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-enquiry-test",
        description="Standalone CSV-driven enquiry-form test runner and template creator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    tmpl = sub.add_parser(
        "template",
        help="Write a starter 4-column CSV template (case_id,name,phone,expected_error).",
    )
    tmpl.add_argument(
        "--output",
        default="artifacts/enquiry_tests/template.csv",
        help="Output CSV path (default: artifacts/enquiry_tests/template.csv).",
    )

    sub.add_parser(
        "generate",
        add_help=False,
        help="Generate synthetic Indic/edge-case CSV rows via Gemini (accepts --rows, --languages, --prompt-only).",
    )

    run = sub.add_parser(
        "run",
        help="Execute a 4-column CSV dataset against #enquiry-form in headless Chromium.",
    )
    run.add_argument(
        "--dataset",
        required=True,
        help="Path to the input CSV file (columns: case_id, name, phone, expected_error).",
    )
    run.add_argument(
        "--live",
        action="store_true",
        help="Target the live site (https://sharda-engg.in, read-only) instead of local fixtures/.",
    )
    run.add_argument(
        "--target",
        choices=["fixtures", "live"],
        default=None,
        help="Target to test: 'fixtures' (default) or 'live' (shorthand: --live).",
    )
    run.add_argument(
        "--fixtures",
        default="fixtures",
        help="Path to local static site mirror (used by default when --live and --base-url are omitted).",
    )
    run.add_argument(
        "--base-url",
        default=None,
        help="Optional explicit base URL (must be localhost/127.0.0.1 unless --allow-live-readonly is set).",
    )
    run.add_argument(
        "--allow-live-readonly",
        action="store_true",
        help="Allow read-only targeting of a non-local URL.",
    )
    run.add_argument(
        "--output-dir",
        default="artifacts/enquiry_tests",
        help="Directory for results.json and results.csv (default: artifacts/enquiry_tests).",
    )
    run.add_argument(
        "--headed",
        action="store_true",
        help="Launch Chromium with a visible browser window instead of headless mode.",
    )
    run.add_argument(
        "--slowmo",
        type=int,
        default=0,
        help="Slow down Playwright operations by N milliseconds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "generate":
        from agentic_qa.enquiry_synthetic import main as synthetic_main

        return synthetic_main(raw_argv[1:])

    args = _build_parser().parse_args(raw_argv)

    if args.command == "template":
        path = write_template_csv(args.output)
        print(f"Template CSV written: {path}")
        return 0

    if args.command == "run":
        if args.slowmo < 0:
            print("--slowmo must be >= 0.", file=sys.stderr)
            return 2
        if args.live and args.target == "fixtures":
            print("Cannot combine --live with --target fixtures.", file=sys.stderr)
            return 2
        if args.base_url and (args.live or args.target):
            print("Pass either --live/--target or --base-url, not both.", file=sys.stderr)
            return 2

        resolved_target = "live" if args.live else (args.target or "fixtures")

        if args.base_url:
            try:
                parsed_base = urlparse(args.base_url)
                base_scheme = parsed_base.scheme.lower()
                base_host = parsed_base.hostname
            except ValueError:
                base_scheme = ""
                base_host = None
            if base_scheme not in {"http", "https"} or not base_host:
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

        if args.base_url:
            url_ctx = nullcontext(args.base_url.rstrip("/"))
        elif resolved_target == "live":
            url_ctx = nullcontext(LIVE_SITE_URL)
        else:
            url_ctx = serve_fixtures(args.fixtures)

        target_mode = "custom" if args.base_url else resolved_target
        try:
            with url_ctx as target_url:
                payload = run_enquiry_csv(
                    args.dataset,
                    target_url,
                    output_dir=args.output_dir,
                    headed=args.headed,
                    slow_mo=args.slowmo,
                    run_params={"target_mode": target_mode},
                )
        except (FileNotFoundError, ValueError, UnicodeDecodeError, csv.Error) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        out_dir = Path(args.output_dir)
        print(
            f"Enquiry CSV run complete | target={payload['target']} | "
            f"{payload['passed']}/{payload['total']} passed ({payload['duration_seconds']}s)"
        )
        print(f"Results: {out_dir / 'results.json'} | {out_dir / 'results.csv'}")
        for r in payload["results"]:
            status = "PASS" if r["passed"] else "FAIL"
            detail = f" — {r['failure_reason']}" if r["failure_reason"] else ""
            print(f"  [{status}] {r['case_id']}{detail}")

        return 0 if payload["failed"] == 0 else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
