# Maintenance & Reference Guide

This document describes every file, fixture, selector contract, and CI configuration across Phases 1–4A and the standalone Enquiry CSV runner so the suite can be updated safely as [https://sharda-engg.in](https://sharda-engg.in) evolves.

---

## 1. Packaging & Configuration

### [`pyproject.toml`](../pyproject.toml)
- **Dependencies:** `playwright>=1.49.0`, `pytest>=8.0.0`, `pytest-playwright>=0.6.2`.
- **`[tool.pytest.ini_options]`:**
  - `testpaths = ["tests"]`: restricts test discovery to `tests/`.
  - `pythonpath = ["."]`: allows `from tests.conftest import ...` regardless of whether `pytest` is invoked directly or via `python -m pytest`.
  - `addopts = "--tracing retain-on-failure --screenshot only-on-failure --output test-results"`: captures failure traces and screenshots without bloating passing runs.
- **Target Selection (`tests/conftest.py`):**
  - `pytest` (default; backward-compatible `--target fixtures`) automatically serves `fixtures/` over `127.0.0.1` (override the local mirror directory with `--fixtures-dir <path>`).
  - `pytest --live` (or `--target live`) runs read-only against `https://sharda-engg.in`.
  - `pytest --base-url <url>` targets a custom/benchmark server (mutually exclusive with `--live`/`--target`/`--fixtures-dir`).

### [`.gitignore`](../.gitignore)
Excludes Python virtual environments (`.venv/`, `venv/`), bytecode/build artifacts (`__pycache__/`, `*.egg-info/`, `.pytest_cache/`), Playwright failure artifacts (`test-results/`, `playwright-report/`, `blob-report/`), environment files (`.env`, `.env.*` except `.env.example`), and macOS `.DS_Store` files.

---

## 2. Fixtures & First-Party Diagnostics ([`tests/conftest.py`](../tests/conftest.py))

The target site embeds third-party resources (Google Maps iframe, Cloudflare email decode script, Cloudflare RUM beacon). To prevent third-party flakiness from failing deterministic CI:

- **`is_first_party_url(url, base_url)`**
  - Compares `urlparse(url).hostname` to `urlparse(base_url).hostname`.
  - Returns `False` for `data:`, `blob:`, `about:`, and external domains.
- **`FirstPartyDiagnostics`**
  - Attaches listeners to `console`, `pageerror`, `requestfailed`, and `response`.
  - **`_on_console`**: records `error`-level messages originating from the first-party host (or without a source URL when not referencing `google.com`, `gstatic.com`, `googleapis.com`, or `cloudflare`).
  - **`_on_page_error`**: records uncaught JavaScript exceptions from first-party origins (filtering out exclusively third-party iframe/noise stack traces).
  - **`_on_request_failed`**: records failed requests on the first-party host, ignoring `ERR_ABORTED` from navigation/teardown.
  - **`_on_response`**: records first-party responses with HTTP status `>= 400`.
  - **`assert_clean()`**: fails the test if any of the four lists are non-empty.
- **`_QuietThreadingHTTPServer` (`tests/conftest.py`, `src/agentic_qa/server.py`)**
  - Suppresses client-disconnect socket tracebacks (`BrokenPipeError`, `ConnectionResetError`, `ConnectionAbortedError`) when Chromium aborts in-flight asset requests during test failures/teardown, while delegating unexpected server errors to `ThreadingHTTPServer.handle_error`.
- **`diagnostics` & `home_page` fixtures**
  - `home_page` navigates to `base_url` with `wait_until="load"` and explicitly avoids `wait_until="networkidle"` (which stalls or flakes on Google Maps tiles and analytics beacons).

---

## 3. Test Suite Reference

### [`tests/test_metadata_and_nav.py`](../tests/test_metadata_and_nav.py)
Validates SEO tags, navigation structure, internal anchor targets, and responsive mobile layout.

| Component / Test | What it verifies | Maintenance trigger |
| --- | --- | --- |
| `EXPECTED_TITLE`, `EXPECTED_CANONICAL` | Exact `<title>` and `<link rel="canonical">` (`https://sharda-engg.in/`) | Title or canonical domain changes |
| `EXPECTED_NAV_ANCHORS` | Exact `(label, href)` pairs in `#site-nav a` (`Services`, `Auto repair`, `How we work`, `About`, `Gallery`, `Get a quote`) | Header nav items renamed, added, or reordered |
| `test_title_meta_description_and_canonical` | Title, single `<meta name="description">` containing `"Sharda Engineering Works"` and `"Nagpur"` (`len > 50`), and canonical href | Metadata copy updates |
| `test_header_nav_and_all_hash_anchors_resolve` | Exact `#site-nav` links, every `a[href^="#"]` resolves to exactly 1 element with matching `id`, and clicking each header link lands on a visible section | Sections added/removed or IDs changed |
| `test_mobile_menu_toggle_and_no_overflow_at_375px` | At `375x812`, `button.nav-toggle` toggles `aria-expanded` (`false`/`true`) and `#site-nav.open` visibility; clicking a nav link closes the menu; `document.documentElement.scrollWidth <= clientWidth` both closed and open | Mobile breakpoint (`820px` in `style.css`) or nav JS/CSS changes |

---

### [`tests/test_enquiry_form.py`](../tests/test_enquiry_form.py)
Validates `#enquiry-form` (`novalidate` JS-only validation) and the generated WhatsApp deep link without opening external WhatsApp tabs.

| Component / Test | What it verifies | Maintenance trigger |
| --- | --- | --- |
| `WHATSAPP_NUMBER` | Target WhatsApp number (`"918975590977"`) matching `WHATSAPP_NUMBER` in `script.js` | Business WhatsApp number changes |
| `_stub_window_open(page)` | Uses `page.add_init_script` (top-level JS statements, not an arrow wrapper) to record `window.open(url, target, features)` calls in `window.__openedWindows` | `script.js` switches from `window.open` to `location.href` |
| `_get_opened_windows(page)` | Asserts `window.__openedWindows` is an array so a missing stub fails loudly instead of silently returning `[]` | — |
| `test_enquiry_form_rejects_empty_and_whitespace_inputs` | 6 parametrized cases (empty and whitespace-only `name`/`phone`) assert field-specific `#form-error` text (`"Please enter your name."` or `"Please enter your phone number."`), `role="alert"`, `aria-invalid`, focus behavior, and that `window.open` is never called | Error text or precedence rules in `script.js` change |
| `test_enquiry_form_rejects_invalid_names_and_indian_phones` | Verifies invalid names (`"A"`, `"Ramesh123"`, `"Ramesh@Patil"`, `"..Ramesh"`) and invalid Indian mobile numbers (`"987654321"`, `"5876543210"`, `"+1 9876543210"`, `"98765abc10"`) trigger exact error messages, `aria-invalid`, and focus without opening WhatsApp | `cleanName` / `normalisePhone` rules or error copy change |
| `test_enquiry_form_accessibility_attributes_and_error_recovery` | Verifies `maxlength` (`60` / `20`), `placeholder="98765 43210"`, `aria-describedby="form-error"`, `"Phone (mobile)"` label, `#b42318` (`rgb(180, 35, 24)`) invalid border color, and name → phone → valid recovery | Form attributes, invalid CSS, or recovery behavior change |
| `test_enquiry_form_builds_exact_whatsapp_url_and_message` | 3 parametrized cases (including whitespace-collapsed English, Devanagari Unicode `"रमेश पाटील"`, and `0`/`91`-prefixed phones) verify prior error clears on valid submit, phone normalizes to `+91 XXXXX XXXXX`, empty `details` defaults to `"-"`, `target == "_blank"`, `features == "noopener"`, and URL matches `https://wa.me/918975590977?text=` with exact `encodeURIComponent` encoding (`quote(msg, safe="-_.!~*'()")`) | Form field names, normalization, select options, or message template in `script.js` change |

Expected WhatsApp message template verified by the test:
```text
Enquiry from website
Name: <cleaned name>
Phone: +91 <5 digits> <5 digits>
Work type: <selected type>
Process: <selected service>
Details: <details or '-'>
```

---

### [`tests/test_links_and_assets.py`](../tests/test_links_and_assets.py)
Validates contact links, media assets, and overall first-party runtime health.

| Component / Test | What it verifies | Maintenance trigger |
| --- | --- | --- |
| `EXPECTED_TEL_HREF`, `EXPECTED_WA_HREF` | `tel:+918975595466` and `https://wa.me/918975590977` | Phone or WhatsApp numbers change |
| `test_tel_and_whatsapp_links_are_correct` | At least 2 `a[href^="tel:"]` links match `EXPECTED_TEL_HREF`; at least 2 `a[href*="wa.me"]` links match `EXPECTED_WA_HREF`, `target="_blank"`, and `noopener` in `rel` | Contact CTAs added/removed or numbers changed |
| `test_first_party_assets_and_zero_first_party_errors` | Scrolls every `<img>` into view (triggering `loading="lazy"` gallery images) and asserts `complete === True`, `naturalWidth > 0`, and first-party origin; checks `<video>` `src` (`HEAD` 200, `video/*`) and `poster` (`GET` 200, `image/*`); calls `diagnostics.assert_clean()` | Gallery media converted to external CDN or video `preload` strategy changed |

---

## 4. CI Workflow ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))

- **Workflow name:** `Phase 1 Deterministic QA`
- **Triggers:**
  - `push` to `main` or `master`
  - `pull_request`
  - `schedule`: `0 2 * * *` (daily at 02:00 UTC)
  - `workflow_dispatch` (manual run from GitHub Actions UI)
- **Permissions:** `contents: read` (least privilege).
- **Jobs & Steps:**
  - `lint`: installs `ruff` and runs `ruff check src tests tests_agentic`.
  - `playwright-ci`: installs base package dependencies (`pip install -e .`), installs Chromium (`playwright install --with-deps chromium`), runs `pytest tests -v --target "${INPUT_TARGET:-$DEFAULT_TARGET}"` (defaulting to `fixtures` on push/PR and `live` on nightly schedule), and uploads `test-results/` on failure (`retention-days: 14`).
  - `agentic-tests`: installs `pip install -e ".[agentic]"` + Chromium and runs `pytest -v tests_agentic --noconftest -o addopts=""`.

---

## 5. Local Static Mirror ([`fixtures/`](../fixtures/))

`fixtures/` stores a local static snapshot of `https://sharda-engg.in` (`index.html`, `style.css`, `script.js`, and `images/`) so tests and upcoming Phase 2/3 experiments can run locally with zero traffic to the live site:

- The Cloudflare-injected `/cdn-cgi/scripts/.../email-decode.min.js` tag is stripped from `fixtures/index.html` so local static serving produces zero `404` responses.
- Serve and test locally:
  ```bash
  python3 -m http.server 8000 --bind 127.0.0.1 --directory fixtures &
  pytest -v --base-url http://127.0.0.1:8000
  ```

---

## 6. Phase 2A & 2B Advisory Pipeline ([`src/agentic_qa/`](../src/agentic_qa/))

- **CLI ([`cli.py`](../src/agentic_qa/cli.py)):** `agentic-qa` runs against local `fixtures/` on `127.0.0.1` by default, switches to `https://sharda-engg.in` (strictly read-only with `window.open` stubbed) with `--live` (or backward-compatible `--target live`), and rejects arbitrary non-local `--base-url` targets unless `--allow-live-readonly` is passed.
- **Phase 2A ([`graph.py`](../src/agentic_qa/graph.py)):** `explorer -> planner -> writer -> executor -> triager -> reporter` writes outputs to `artifacts/phase2a/`.
  - `writer.py` normalizes Playwright `expect(...)` methods via Python `tokenize` (leaving JS inside string literals untouched) and hands post-repair syntax errors to `executor.py` / `triager.py` instead of crashing.
  - `executor.py` executes generated tests in a credential-scrubbed subprocess (`build_sandboxed_env` strips `GITHUB_TOKEN`, `GH_TOKEN`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `*_TOKEN`).
  - `triager.py` deterministically prevents opening issues unless a `real_bug` or `selector_drift` finding is present (even if `overall_status == "test_generation_error"`).
- **Phase 2B ([`phase2b_graph.py`](../src/agentic_qa/phase2b_graph.py)):** `a11y -> visual_reviewer -> (optional personas) -> healer -> phase2b_reporter` writes outputs to `artifacts/phase2b/`.
  - `a11y.py` runs `axe-core` with `options={"iframes": False}` to exclude the Google Maps iframe.
  - `visual_reviewer.py` sends desktop (`1280x800`), mobile closed (`375x812`), and mobile open nav screenshots to Gemini (rotating `gemini-3.5-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`).
  - `personas.py` (`--with-personas`) simulates walk-in and industrial buyer journeys with `window.open` stubbed and first-party console filtering matching `explorer.py`.
  - `healer.py` (`--heal-file`) verifies candidate patches inside an isolated temp directory via `run_sandboxed_pytest`, guards against empty fallback diffs, and verifies a clean git working tree before creating a Draft PR with `--create-draft-pr`.
- **Advisory CI ([`.github/workflows/agentic-qa.yml`](../.github/workflows/agentic-qa.yml)):** Separates `agentic-generate-and-run` (`contents: read`) from `report-advisory-issue` (`issues: write`, reads only `artifacts/phase2a/summary.json` and `issue_draft.md`).

---

## 7. Phase 3 Evaluation Benchmark ([`src/agentic_qa/benchmark/`](../src/agentic_qa/benchmark/))

- **[`mutations.py`](../src/agentic_qa/benchmark/mutations.py):** Non-destructively copies `fixtures/` to a temp directory per scenario (`baseline`, `broken_anchor`, `wrong_whatsapp_number`, `removed_required_check`, `missing_alt_text`, `broken_image_path`, `selector_drift_form_id`, `selector_drift_nav_toggle`).
- **[`runner.py`](../src/agentic_qa/benchmark/runner.py):** Serves each mutated snapshot via `serve_fixtures()`, runs Phase 1 `pytest` (with `--tracing off --screenshot off` to avoid bloated trace artifacts), `axe-core` (`iframes: false`, computing baseline violations from clean `fixtures/` if `--scenarios` excludes `baseline`), Phase 2A LangGraph loop, and `Healer` on selector-drift scenarios. Writes `artifacts/phase3/benchmark_results.json` and `benchmark_report.md`.
- **[`observability.py`](../src/agentic_qa/observability.py):** Tracks input/output/total tokens via `UsageMetadataCallbackHandler` and emits Langfuse OpenTelemetry spans/scores when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set (no-op otherwise).

---

## 8. Phase 4A QA Dashboard ([`src/agentic_qa/dashboard.py`](../src/agentic_qa/dashboard.py), [`src/agentic_qa/dashboard_server.py`](../src/agentic_qa/dashboard_server.py))

- Aggregates `artifacts/phase2a/`, `artifacts/phase2b/`, `artifacts/phase3/benchmark_results.json`, `artifacts/enquiry_tests/results.json`, and Phase 1 JUnit XML (auto-detecting `artifacts/phase1/junit.xml` when `--phase1-junit` is omitted) into `dashboard_data.json` (using **IST** timestamps, recording `Target` per run, retaining up to 30 historical entries) and a zero-dependency `index.html` ordered ascending by phase (`Phase 2A -> Phase 2B -> Phase 3 -> Enquiry CSV -> Recent Run History`), visually separating expected bug detections from unexpected script errors and baseline false positives. Neither static generation nor serving imports `[agentic]` packages (`pydantic`, `langgraph`, etc.).
- `agentic-dashboard` (and `agentic-pipeline`, unless `--no-serve` is passed) launches both local interactive HTTP servers (`serve_dashboards()` in `dashboard_server.py`: Main QA Dashboard on `127.0.0.1:8000` and Standalone Enquiry Lab on `127.0.0.1:8010`) by default, sharing execution/render locks, enforcing same-origin `application/json` POST checks, saving uploaded CSVs to `artifacts/enquiry_tests/uploads/`, and enabling CSV upload, inline editing, starter template download, and live execution against `Local Fixtures` or `Live Site (read-only)`. Pass `--static-only` (or `--pdf` without `--serve`) to export without starting servers, or `--no-lab` to serve only the Main QA Dashboard.
- [`.github/workflows/dashboard.yml`](../.github/workflows/dashboard.yml) installs base `.` dependencies, builds the static dashboard manually via `workflow_dispatch` (`agentic-dashboard --static-only`), uploads `qa-dashboard-site`, and deploys to GitHub Pages when `deploy_pages: true` is selected (requires public repo or paid GitHub plan).

---

## 9. Standalone Enquiry CSV Runner & Synthetic Lab ([`src/agentic_qa/enquiry_tests.py`](../src/agentic_qa/enquiry_tests.py), [`enquiry_creation.py`](../src/agentic_qa/enquiry_creation.py), [`enquiry_synthetic.py`](../src/agentic_qa/enquiry_synthetic.py), [`enquiry_dashboard.py`](../src/agentic_qa/enquiry_dashboard.py), [`enquiry_cli.py`](../src/agentic_qa/enquiry_cli.py))

- Keeps **CSV ingestion & execution** (`enquiry_tests.py`) separate from **CSV creation** (`enquiry_creation.py`), **LLM synthetic generation** (`enquiry_synthetic.py`), and the **Enquiry Lab UI** (`enquiry_dashboard.py`), independent from the Phase 1 CI gate. Base CSV/dashboard imports remain usable without `pydantic` or `google-genai`.
- `enquiry_synthetic.py` (`agentic-enquiry-generate` / `agentic-enquiry-test generate`) accepts user-defined `--rows`, `--languages`, and `--edge-cases`, builds the prompt first (`--prompt-only` to inspect before creation), and invokes Gemini structured output (`store=False`).
- `enquiry_dashboard.py` (`agentic-enquiry-lab`, also linked at `enquiry_lab.html` / `/enquiry-lab` from the main dashboard) combines Synthetic Prompt Preview, Synthetic CSV Generation, CSV Form Testing, and Recent Runs History (`history.json`, storing both parameters and results).
- Expects the 4-column CSV schema `case_id,name,phone,expected_error` (UTF-8 BOM-safe), allows arbitrary `expected_error` strings so site error copy updates fail cleanly in browser assertions, verifies field-specific `aria-invalid` on known validation errors, logs/surfaces any synthetic label mismatches against the `script.js` validation mirror, and writes `results.json`, `results.csv` (LF line endings), and `history.json` to `artifacts/enquiry_tests/`. Note: input/synthetic CSVs and `results.json` preserve raw edge-case payloads verbatim so datasets remain re-runnable, while exported `results.csv` neutralizes spreadsheet-formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) with a leading `'` for safe viewing in Excel/Sheets.

---

## 10. Common Maintenance Tasks

- **If the business phone or WhatsApp number changes on the live site:**
  Update `EXPECTED_TEL_HREF` / `EXPECTED_WA_HREF` in `tests/test_links_and_assets.py` and `WHATSAPP_NUMBER` in `tests/test_enquiry_form.py`.
- **If a new section or header link is added:**
  Update `EXPECTED_NAV_ANCHORS` in `tests/test_metadata_and_nav.py` and ensure the target section has a matching `id`.
- **If CI fails on GitHub Actions:**
  Download the `playwright-failure-artifacts` zip from the failed workflow run and open the `.zip` trace file with `playwright show-trace <path/to/trace.zip>` to inspect DOM snapshots, console logs, and network requests at the exact point of failure.
