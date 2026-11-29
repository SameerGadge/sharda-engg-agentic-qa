# Sharda Engineering Works — Agentic QA Pipeline

Automated QA test suite and CI pipeline for [https://sharda-engg.in](https://sharda-engg.in) (Sharda Engineering Works, Nagpur).

> **Current Status:** Phases 1 (Deterministic CI Gate), 2A (LangGraph QA Loop), 2B (Extensions), and 3 (Evaluation Benchmark & Bug Injection) are implemented. Phase 4 is planned in [`.agents/rules/project-context.md`](.agents/rules/project-context.md).

## Repository Structure

```text
.
├── .agents/
│   └── rules/
│       └── project-context.md       # Architecture, phases, and project guardrails
├── .github/
│   └── workflows/
│       └── ci.yml                   # Deterministic GitHub Actions CI gate
├── docs/
│   └── maintenance.md               # Detailed guide to files, tests, and maintenance
├── fixtures/                        # Local static snapshot of sharda-engg.in for offline QA
├── tests/
│   ├── conftest.py                  # Shared fixtures & first-party error diagnostics
│   ├── test_enquiry_form.py         # Form validation & WhatsApp URL/message tests
│   ├── test_links_and_assets.py     # tel:/wa.me links, media loading & console/network checks
│   └── test_metadata_and_nav.py     # Metadata, #anchor resolution & 375px mobile layout tests
├── .gitignore
└── pyproject.toml
```

## Quickstart

### Prerequisites
- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Local Setup

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
playwright install chromium
```

### Running the Test Suite

Run against the local static mirror in `fixtures/` (zero traffic to the live site):

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory fixtures &
pytest -v --base-url http://127.0.0.1:8000
```

Run against the live production site (default `base_url` configured in `pyproject.toml`, strictly read-only):

```bash
pytest -v
```

Inspect Playwright traces after a failure:

```bash
playwright show-trace test-results/<test-folder>/trace.zip
```

## CI/CD Gate

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the deterministic Playwright suite on:
- `push` to `main` or `master`
- `pull_request`
- Nightly `schedule` (`0 2 * * *` UTC)
- Manual `workflow_dispatch`

On any test failure, Playwright traces and screenshots in `test-results/` are uploaded as the `playwright-failure-artifacts` artifact (retained for 14 days).

## Phase 2A — Advisory LangGraph Pipeline

Phase 2A runs `Explorer -> Planner -> Writer -> Executor -> Triager -> Reporter` against the local `fixtures/` mirror using Google AI Studio's free-tier Gemini API (`gemini-3.5-flash-lite`).

```bash
uv pip install -e ".[agentic]"
cp .env.example .env  # set GEMINI_API_KEY
agentic-qa            # serves fixtures/ locally and writes outputs to artifacts/phase2a/
```

Run only the deterministic Explorer (no API key required):

```bash
agentic-qa --explore-only
```

Run Phase 2A + Phase 2B unit & fixture integration tests:

```bash
pytest -v tests_agentic --noconftest -o addopts=""
```

## Phase 2B — Advisory Extensions

Run `axe-core` accessibility scan (`iframes: false`), multimodal Gemini screenshot review, optional persona agents, and selector-drift healer against `fixtures/`:

```bash
agentic-qa --phase2b --with-personas
# Optional: heal a broken selector test file and generate a verified patch
agentic-qa --phase2b --heal-file path/to/failing_test.py
```

## Phase 3 — Evaluation Benchmark & Bug Injection

Runs an 8-scenario benchmark (`baseline` + 5 injected bugs + 2 selector-drift mutations) against non-destructive temporary copies of `fixtures/` served locally via Python's `http.server`, reporting detection rate, false-positive rate, healing accuracy, token cost, and latency (with optional Langfuse tracing):

```bash
agentic-benchmark --model gemini-3.5-flash-lite
# Fast deterministic + axe-core check without LLM calls:
agentic-benchmark --skip-agentic
```

Outputs are written to `artifacts/phase3/benchmark_report.md` and `artifacts/phase3/benchmark_results.json`.

## Documentation

See [`docs/maintenance.md`](docs/maintenance.md) for a complete module-by-module reference, selector contracts, third-party noise isolation details, and common maintenance tasks.
