from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from agentic_qa.llm import build_gemini_llm
from agentic_qa.models import QAState

WRITER_SYSTEM_PROMPT = """You are a senior Python SDET writing a standalone pytest-playwright test file.

Strict Requirements:
1. Output ONLY valid Python code (no markdown prose). You may wrap in ```python ... ``` or output raw Python.
2. Use `from playwright.sync_api import Page, expect` and pytest fixtures `page: Page, base_url: str`.
3. Navigate using `page.goto(base_url, wait_until="load")`. NEVER use `wait_until="networkidle"`.
4. Whenever testing `#enquiry-form` submission, ALWAYS stub `window.open` BEFORE `page.goto` using top-level JS statements in `page.add_init_script`:
   ```python
   page.add_init_script(\"\"\"
   window.__openedWindows = [];
   window.open = function(url, target, features) {
       window.__openedWindows.push({ url, target, features });
       return null;
   };
   \"\"\")
   ```
   NEVER pass an arrow function `() => { ... }` to `add_init_script` (it will not execute).
5. Never click external `tel:`, `wa.me`, or Google Maps links, and never send live requests to external services.
6. Use deterministic Playwright Python snake_case assertions ONLY (`expect(loc).to_be_visible()`, `to_be_hidden()`, `to_have_attribute()`, `to_have_text()`, `to_contain_text()`, `to_have_count()`, `to_be_enabled()`). NEVER use JS camelCase like `toBeVisible` or `toHaveAttribute` or mixed `toHave_attribute`.
7. Use no `time.sleep`, and keep test names prefixed with `test_advisory_`.
8. Only use selectors grounded in the provided PageInventory and TestPlan."""


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip() + "\n"
    return text + "\n"


def _extract_message_text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "\n".join(parts)
    return str(content)


def writer_node(state: QAState) -> QAState:
    """LangGraph Writer node: generates and syntax-validates pytest-playwright code."""
    llm = build_gemini_llm(model_name=state.get("model_name"))

    prompt = (
        f"{WRITER_SYSTEM_PROMPT}\n\n"
        f"TestPlan:\n```json\n{json.dumps(state['plan'], indent=2)}\n```\n\n"
        f"PageInventory:\n```json\n{json.dumps(state['inventory'], indent=2)}\n```"
    )

    code = _strip_code_fences(_extract_message_text(llm.invoke(prompt)))

    # Validate Python syntax via ast.parse; allow 1 automated repair pass on SyntaxError
    try:
        ast.parse(code)
    except SyntaxError as exc:
        repair_prompt = (
            f"The Python file you generated failed `ast.parse` with SyntaxError: {exc}.\n"
            f"Fix the syntax error and return ONLY valid Python code.\n\n"
            f"```python\n{code}\n```"
        )
        code = _strip_code_fences(_extract_message_text(llm.invoke(repair_prompt)))
        ast.parse(code)

    out_dir = Path(state["output_dir"])
    gen_dir = out_dir / "generated_tests"
    gen_dir.mkdir(parents=True, exist_ok=True)
    test_file = gen_dir / "test_agentic_generated.py"
    test_file.write_text(code, encoding="utf-8")

    return {
        "generated_test_code": code,
        "generated_test_path": str(test_file),
    }
