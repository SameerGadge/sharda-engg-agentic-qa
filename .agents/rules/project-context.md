# Project: Agentic Automated Testing Pipeline for https://sharda-engg.in

## Target Site (Verified Facts)
- Live URL only (no access to site repo): https://sharda-engg.in
- Static single-page site: hand-written HTML + `style.css` + `script.js` behind Cloudflare (no backend/framework).
- App logic in `script.js`: mobile nav toggle (`aria-expanded`), footer year, and enquiry form (`novalidate`, JS-only validation enforcing Unicode `\p{L}/\p{M}` name rules `<= 60` chars and Indian 10-digit mobile number rules `^[6-9]\d{9}$`) that builds `wa.me/918975590977?text=...` and calls `window.open`.
- Sections: `#services`, `#auto`, `#work-types`, `#about`, `#gallery`, `#contact`.
- Third-party noise: Google Maps iframe, Cloudflare email obfuscation, and Cloudflare RUM beacon.

## Architecture & Phases
Primary language: **Python**. Budget: **$0** (open-source + free tiers only: GitHub Actions public repo, Google AI Studio Gemini API, Langfuse Cloud Hobby).

- **Phase 1 (CI Gate — Deterministic):** `pytest` + `pytest-playwright` (defaults to local `fixtures/`; pass `--live` for read-only `https://sharda-engg.in`). Blocking CI gate on push/PR (`fixtures`) and nightly cron (`live`). Upload traces/screenshots on failure.
- **Phase 2A (Core LangGraph Loop — Advisory):** `Explorer -> Planner -> Writer -> Executor -> Triager -> Reporter` (produces plan, generated tests, results, triage report, and GitHub issue).
- **Phase 2B (Extensions — Advisory):** `Healer` (draft PRs for selector drift), multimodal screenshot reviewer, `axe-core` accessibility scan (`options={"iframes": False}`), optional persona agents.
- **Phase 3 (Evaluation Benchmark):** Serve mutated copies of `fixtures/` via `serve_fixtures()` (`server.py`) and run an 8-scenario bug-injection benchmark (zero-bug baseline + broken anchor, wrong WhatsApp number, removed required-field check, missing alt text, broken image path + 2 selector-drift mutations). Measure detection rate, false-positive rate, healing accuracy, cost, and latency. Trace with Langfuse.
- **Phase 4 (Dashboards & Standalone Enquiry Lab):** Main QA Dashboard (`dashboard.py` on `:8000`) + Standalone Enquiry Lab (`enquiry_dashboard.py` on `:8010`), interactive HTTP server (`dashboard_server.py`), 4-column Enquiry CSV runner (`enquiry_cli.py`), Gemini synthetic generator (`enquiry_synthetic.py`), and end-to-end orchestrator (`pipeline.py`); Telegram/Slack failure alerts (4B pending).

## Strict Constraints & Guardrails
1. **Deterministic CI only:** Phase 1 is the only blocking CI gate. LLM layers are advisory.
2. **Isolate third-party noise:** Filter console/network error assertions to first-party origins (`sharda-engg.in` / `localhost`). Avoid `wait_until="networkidle"`.
3. **Sandbox Executor:** Never run LLM-generated `pytest` code in a job/step with write-enabled `GITHUB_TOKEN`.
4. **Phase-by-phase:** Work strictly one phase at a time and wait for explicit approval before starting the next. Keep explanations brief.
5. **Strictly read-only against live site:** Never write data, submit live forms/messages, or trigger external actions (WhatsApp, phone, email) against `https://sharda-engg.in` without explicit instruction. Always stub side-effecting calls (e.g., `window.open`) or test against local `fixtures/`.