# Sharda Engineering Works — Agentic QA Pipeline

Automated end-to-end QA system for [https://sharda-engg.in](https://sharda-engg.in) (Sharda Engineering Works, Nagpur).

It combines a **deterministic Playwright CI gate** (blocking, zero AI flakiness) with an **advisory LangGraph + Gemini AI QA layer** that explores the site, generates and runs new tests in a credential-free sandbox, scans accessibility, reviews screenshots visually, simulates customer journeys, repairs broken selectors, benchmarks itself against injected bugs, and builds a static HTML dashboard.

> **Safety first:** Everything runs read-only or against a local static mirror ([`fixtures/`](fixtures/)) so no live forms, databases, or WhatsApp messages are ever sent to the site owner.

---

## How the System Works (Big Picture)

```text
  Phase 1 (Blocking CI Gate)
  └── tests/ ──► 16 deterministic Playwright tests (metadata, nav, 375px layout, form validation/normalization, links, assets)

  Phase 2A (Advisory LangGraph Loop — against local fixtures/)
  └── Explorer ──► Planner (Gemini) ──► Writer (Gemini + AST/regex sanitizer) ──► Executor (Sandboxed) ──► Triager ──► Reporter

  Phase 2B (Advisory Extensions — against local fixtures/)
  ├── axe-core A11y Scanner (iframes: false)
  ├── Multimodal Screenshot Reviewer (Desktop 1280px + Mobile 375px closed/open)
  ├── Optional Persona Agents (Walk-in Customer + Industrial Project Buyer)
  └── Selector-Drift Healer (verifies fix via pytest before creating patch / Draft PR)

  Phase 3 (Evaluation Benchmark — against non-destructive copies of fixtures/)
  └── 8 scenarios (baseline + 5 bugs + 2 selector drifts) ──► Detection, FP Rate, Healing, Tokens, Latency (+ Langfuse)

  Phase 4A (QA Dashboard)
  └── Reads Phase 1–3 + Enquiry CSV artifacts ──► Static index.html + PDF export + optional `--serve` interactive CSV runner

  Standalone Enquiry CSV Runner (Outside CI)
  └── agentic-enquiry-test (4-column CSV: case_id, name, phone, expected_error) ──► results.json + results.csv
```

---

## What Each Part Does & How It Works

### 1. Deterministic CI Gate (`tests/`, `.github/workflows/ci.yml`)
- **What it does:** Acts as the strict pass/fail gate on every push, pull request, and nightly schedule (`02:00 UTC`).
- **How it does it:**
  - Navigates with `wait_until="load"` (never `networkidle`, avoiding Google Maps / analytics stalls).
  - [`tests/conftest.py`](tests/conftest.py) filters console, uncaught JS, and HTTP `>= 400` checks strictly to the first-party host (`sharda-engg.in` or `127.0.0.1`), ignoring third-party iframe/beacon noise.
  - [`tests/test_metadata_and_nav.py`](tests/test_metadata_and_nav.py) checks `<title>`, `<meta name="description">`, `<link rel="canonical">`, all `#anchor` targets, mobile hamburger toggling (`aria-expanded`), and zero horizontal overflow at `375px`.
  - [`tests/test_enquiry_form.py`](tests/test_enquiry_form.py) stubs `window.open` before page load via `add_init_script`, verifies field-specific empty/whitespace and invalid Indian mobile/name validation on `#enquiry-form`, checks `aria-invalid`/`aria-describedby` + invalid border styling (`#b42318`), and asserts normalized Unicode names, `+91 XXXXX XXXXX` phone formatting, and exact `https://wa.me/918975590977?text=...` payloads.
  - [`tests/test_links_and_assets.py`](tests/test_links_and_assets.py) verifies `tel:` and `wa.me` attributes, scrolls lazy `<img>` tags into view to verify loading (`naturalWidth > 0`), and checks `<video>` + `poster` headers.
  - Uploads Playwright traces and screenshots on failure (`test-results/`).

### 2. Local Offline Mirror (`fixtures/`, `src/agentic_qa/server.py`)
- **What it does:** Serves a complete local static snapshot of `https://sharda-engg.in` (`index.html`, `style.css`, `script.js`, and `images/`) on `http://127.0.0.1:<ephemeral-port>`.
- **How it does it:** [`serve_fixtures()`](src/agentic_qa/server.py) starts a quiet `ThreadingHTTPServer` in a background thread for the duration of a run and shuts it down cleanly afterward. The Cloudflare-injected email-decode script tag was stripped from `fixtures/index.html` so local runs produce zero `404` errors.

### 3. Advisory LangGraph Loop — Phase 2A (`src/agentic_qa/graph.py`)
Runs `Explorer -> Planner -> Writer -> Executor -> Triager -> Reporter` via `agentic-qa`:
1. **Explorer ([`nodes/explorer.py`](src/agentic_qa/nodes/explorer.py)):** Opens the site in headless Chromium (zero LLM cost) and extracts a structured `PageInventory` JSON (headings, nav links, anchors, forms, media, desktop/mobile viewport overflow, first-party errors).
2. **Planner ([`nodes/planner.py`](src/agentic_qa/nodes/planner.py)):** Sends `PageInventory` + a summary of Phase 1 coverage to Gemini (rotating `gemini-3.5-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` on free tier) to produce 4–6 complementary test cases (`test_plan.json` / `test_plan.md`).
3. **Writer ([`nodes/writer.py`](src/agentic_qa/nodes/writer.py)):** Generates a standalone `pytest-playwright` file (`artifacts/phase2a/generated_tests/test_agentic_generated.py`), enforces `window.open` stubbing and Python `snake_case` assertions via a token-aware AST/regex sanitizer (`_normalize_playwright_assertions`, `_find_script_issues`) without altering JavaScript string literals, and runs 1 automatic repair pass on syntax or API issues.
4. **Executor ([`nodes/executor.py`](src/agentic_qa/nodes/executor.py)):** Runs the LLM-generated test file inside a subprocess whose environment is scrubbed of `GITHUB_TOKEN`, `GH_TOKEN`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `*_TOKEN`, parsing `junit.xml` into `execution.json`.
5. **Triager ([`nodes/triager.py`](src/agentic_qa/nodes/triager.py)):** Classifies any failure as `real_bug`, `test_flaky_or_broken_script`, `selector_drift`, or `environment_or_third_party`. Deterministic Python guards ensure an issue is only recommended when a `real_bug` or `selector_drift` is found—never when tests pass or only script-generation errors occurred.
6. **Reporter ([`nodes/reporter.py`](src/agentic_qa/nodes/reporter.py)):** Writes `report.md`, `issue_draft.md`, and `summary.json`. In [`.github/workflows/agentic-qa.yml`](.github/workflows/agentic-qa.yml), GitHub Issue creation runs in a **separate job** (`issues: write`) that reads only artifacts and never executes generated code.

### 4. Advisory Extensions — Phase 2B (`src/agentic_qa/phase2b_graph.py`)
Runs via `agentic-qa --phase2b`:
- **Accessibility Scanner ([`nodes/a11y.py`](src/agentic_qa/nodes/a11y.py)):** Injects `axe-core` with `options={"iframes": False}` (isolating the Google Maps iframe) and saves WCAG violation reports (`a11y_report.md`).
- **Multimodal Screenshot Reviewer ([`nodes/visual_reviewer.py`](src/agentic_qa/nodes/visual_reviewer.py)):** Captures `desktop_1280.png`, `mobile_375_closed.png`, and `mobile_375_menu_open.png`, then sends the images to Gemini for layout/contrast/clipping inspection (`visual_review.md`).
- **Optional Persona Agents ([`nodes/personas.py`](src/agentic_qa/nodes/personas.py)):** Enabled with `--with-personas`. Simulates a mobile walk-in two-wheeler repair customer (`375x812`) and a desktop OEM project buyer (`1280x800`) with `window.open` stubbed, scoring UX clarity (`personas_report.md`).
- **Selector-Drift Healer ([`nodes/healer.py`](src/agentic_qa/nodes/healer.py)):** Given `--heal-file` (or detected `selector_drift`), inspects the failing test + live DOM, identifies `old_selector -> new_selector`, applies a targeted replacement (falling back to full code only if needed), **verifies the candidate passes in the sandboxed `pytest` runner**, and emits `heal.patch` (plus an optional Draft PR with `--create-draft-pr`).

### 5. Bug-Injection Evaluation Benchmark — Phase 3 (`src/agentic_qa/benchmark/`)
- **What it does:** Tests the QA pipeline itself against 8 isolated temporary copies of `fixtures/` (`fixtures/` is never modified):
  - `baseline` (zero-bug control)
  - 5 injected bugs: `broken_anchor`, `wrong_whatsapp_number`, `removed_required_check`, `missing_alt_text`, `broken_image_path`
  - 2 selector-drift mutations: `selector_drift_form_id` (`#enquiry-form` -> `#quote-enquiry-form`) and `selector_drift_nav_toggle` (`button.nav-toggle` -> `button.mobile-menu-btn`)
- **Latest measured run (`gemini-3.5-flash-lite`):**
  - Combined bug detection rate: **100.0%** (Phase 1: `80.0%` + `axe-core` caught `missing_alt_text`)
  - False-positive rate on `baseline`: **0.0%** (Phase 1 and Agentic)
  - Selector-drift healing accuracy: **100.0%** (`2/2` verified passing)
  - Token usage & cost: `107,301` tokens (`$0.00` on Google AI Studio free tier; `$0.015815` estimated paid equivalent), `479.31s` total
- **Langfuse Observability ([`observability.py`](src/agentic_qa/observability.py)):** Emits OpenTelemetry spans and scores (`combined_detected`, `latency_seconds`, `heal_verified_passing`) when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, and cleanly no-ops otherwise.

### 6. QA Dashboard — Phase 4A (`src/agentic_qa/dashboard.py`, `src/agentic_qa/dashboard_server.py`)
- **What it does:** Combines Phase 1 JUnit XML, Phase 2A, Phase 2B, Phase 3, and Enquiry CSV JSON artifacts into a standalone, responsive `index.html` + `dashboard_data.json` (using **IST** timestamps, recording `Target` per run, retaining up to 30 historical runs, ordering sections ascending by phase, and visually separating Phase 3 expected bug detections from unexpected script errors / baseline false positives) with zero external CDN dependencies and optional PDF export (`--pdf`).
- **Interactive Local Server (`--serve`):** Starts a local HTTP server (`_QuietThreadingHTTPServer`) with an **Enquiry Form CSV Dataset Tests** runner panel for uploading/editing CSV datasets (stored under `artifacts/enquiry_tests/uploads/`), downloading starter templates or results CSVs, choosing `Local Fixtures` or `Live Site (read-only)`, and running tests live in the browser.
- **CI Workflow ([`.github/workflows/dashboard.yml`](.github/workflows/dashboard.yml)):** Manual `workflow_dispatch` job that installs base dependencies (`pip install -e .`), builds and uploads `qa-dashboard-site` (and deploys to GitHub Pages when `deploy_pages: true` is set on a public repo or paid plan).

### 7. Standalone Enquiry CSV Runner & Synthetic Lab (`enquiry_tests.py`, `enquiry_creation.py`, `enquiry_synthetic.py`, `enquiry_dashboard.py`, `enquiry_cli.py`)
- **Separated pipelines:** CSV ingestion & single-session Playwright execution ([`enquiry_tests.py`](src/agentic_qa/enquiry_tests.py)) is decoupled from CSV template creation ([`enquiry_creation.py`](src/agentic_qa/enquiry_creation.py)) and synthetic LLM generation ([`enquiry_synthetic.py`](src/agentic_qa/enquiry_synthetic.py)) so base CSV testing requires no `[agentic]` dependencies.
- **Standalone Synthetic Generator (`agentic-enquiry-generate` / `agentic-enquiry-test generate`):** Builds a prompt first (`--prompt-only` to inspect before creation) with user-configurable `--rows`, `--languages` (Indic scripts), and edge-case categories (Unicode/format chars, combining marks, incomplete/disallowed phones, precedence), then invokes Gemini structured output (`google-genai` Interactions API).
- **Separate Enquiry Lab Dashboard (`agentic-enquiry-lab` / linked from `index.html`):** Combines Prompt Preview, Synthetic CSV Generator, CSV Form Tester, and Recent Runs History (parameters + results persisted in `artifacts/enquiry_tests/history.json`), while keeping the existing main dashboard CSV tester unchanged.
- **4-column CSV schema:** `case_id,name,phone,expected_error` (BOM-safe UTF-8; blank `expected_error` asserts valid WhatsApp submission with `window.open` stubbed, non-empty asserts exact `#form-error` text and field-specific `aria-invalid="true"`).
- **Outputs:** Writes `results.json`, `results.csv`, and `history.json` to `artifacts/enquiry_tests/` without adding runtime to the Phase 1 CI gate.

---

## Project Layout

```text
.
├── .agents/rules/project-context.md   # Architecture, phases, and safety guardrails
├── .github/workflows/
│   ├── ci.yml                         # Phase 1 blocking CI gate (live site, read-only)
│   ├── agentic-qa.yml                 # Phase 2A/2B advisory workflow (sandboxed + issue job)
│   └── dashboard.yml                  # Phase 4A static dashboard builder & Pages deploy
├── docs/
│   └── maintenance.md                 # Module-by-module maintenance reference
├── fixtures/                          # Local static mirror of sharda-engg.in
├── src/agentic_qa/
│   ├── benchmark/                     # Phase 3 mutations & benchmark runner
│   ├── nodes/                         # Explorer, Planner, Writer, Executor, Triager,
│   │                                  # Reporter, A11y, Visual Reviewer, Personas, Healer
│   ├── cli.py                         # `agentic-qa` CLI entrypoint
│   ├── dashboard.py                   # `agentic-dashboard` static generator & `--serve`
│   ├── dashboard_server.py            # Local interactive HTTP server for CSV runner
│   ├── enquiry_cli.py                 # `agentic-enquiry-test` standalone CSV CLI
│   ├── enquiry_creation.py            # 4-column CSV template/serialization pipeline
│   ├── enquiry_dashboard.py           # `agentic-enquiry-lab` separate synthetic + CSV dashboard
│   ├── enquiry_synthetic.py           # `agentic-enquiry-generate` standalone Gemini generator
│   ├── enquiry_tests.py               # 4-column CSV ingestion, Playwright runner & history
│   ├── graph.py / phase2b_graph.py    # LangGraph state machines
│   ├── llm.py                         # Gemini API client config
│   ├── models.py                      # Pydantic schemas & QAState
│   ├── observability.py               # Token/cost tracker & Langfuse tracing
│   ├── pipeline.py                    # `agentic-pipeline` full end-to-end runner
│   ├── server.py                      # Local ephemeral static HTTP server (`_QuietThreadingHTTPServer`)
│   └── utils.py                       # First-party origin helper
├── tests/                             # Phase 1 deterministic Playwright suite
├── tests_agentic/                     # Unit & integration tests for Phases 2A–4A & CSV CLI
├── .env.example
└── pyproject.toml
```

---

## Setup & Commands

### 1. Install
Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (or `pip`):

```bash
uv venv --python 3.12
source .venv/bin/activate

# Phase 1 only:
uv pip install -e .
playwright install chromium

# Full suite (Phases 1–4A):
uv pip install -e ".[agentic]"
playwright install chromium
```

Configure API keys (free Google AI Studio key; optional Langfuse Cloud Hobby keys):

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=... (and GEMINI_MODEL=gemini-3.5-flash,gemini-3.6-flash,gemini-3.5-flash-lite)
```

### 2. Choose Target: Local Fixture vs Live Site

Both `pytest` (Phase 1) and `agentic-qa` (Phases 2A/2B) let you choose between `--target fixtures` (local static mirror, default) and `--target live` (`https://sharda-engg.in`, strictly read-only with `window.open` stubbed). GitHub Actions workflows also expose a **Target (`fixtures` / `live`)** dropdown under **Run workflow**.

```bash
# Phase 1 against local fixtures/ (starts ephemeral server automatically):
pytest -v
# or explicitly:
pytest tests -v --target fixtures

# Phase 1 against live site (strictly read-only; window.open stubbed):
pytest tests -v --target live

# Phase 2A Explorer only (no API key needed):
agentic-qa --explore-only --target fixtures
agentic-qa --explore-only --target live

# Phase 2A full loop (choose fixtures or live):
agentic-qa --target fixtures
agentic-qa --target live

# Phase 2B extensions (a11y + visual review + optional personas):
agentic-qa --phase2b --with-personas --target fixtures
agentic-qa --phase2b --with-personas --target live

# Phase 3 bug-injection benchmark (full Gemini + Healer):
agentic-benchmark --model rotate
# Or fast deterministic + axe-core only (no LLM calls):
agentic-benchmark --skip-agentic

# Phase 4A dashboard (static export, PDF export, or interactive local server):
agentic-dashboard --artifacts-dir artifacts --output-dir artifacts/dashboard
agentic-dashboard --artifacts-dir artifacts --output-dir artifacts/dashboard --pdf
agentic-dashboard --serve --port 8000 --phase1-junit artifacts/phase1/junit.xml

# Standalone enquiry-form CSV tests & synthetic generator (outside CI):
agentic-enquiry-test template --output artifacts/enquiry_tests/template.csv
agentic-enquiry-generate --rows 25 --languages Hindi,Marathi,Tamil --prompt-only
agentic-enquiry-generate --rows 25 --languages Hindi,Marathi,Tamil --output artifacts/enquiry_tests/synthetic.csv
agentic-enquiry-test run --dataset artifacts/enquiry_tests/synthetic.csv --target fixtures
agentic-enquiry-test run --dataset artifacts/enquiry_tests/template.csv --target live
agentic-enquiry-lab --port 8010

# Full pipeline in one go (Phases 1 -> 2A -> 2B -> 3 -> 4A dashboard):
agentic-pipeline --target fixtures
# With PDF report export, live read-only target, or fast no-LLM run:
agentic-pipeline --pdf
agentic-pipeline --target live
agentic-pipeline --skip-agentic

# Unit & integration tests for Phases 2A–4A:
pytest -v tests_agentic --noconftest -o addopts=""
```

---

## Detailed Maintenance Reference

See [`docs/maintenance.md`](docs/maintenance.md) for selector contracts, troubleshooting, and per-module maintenance instructions.
