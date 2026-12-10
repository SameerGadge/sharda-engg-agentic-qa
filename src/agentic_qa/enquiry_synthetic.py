from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Sequence
import unicodedata
import uuid

from agentic_qa.enquiry_creation import cases_to_csv_text, write_enquiry_csv
from agentic_qa.enquiry_tests import (
    ERR_INVALID_NAME,
    ERR_INVALID_PHONE,
    ERR_MISSING_NAME,
    ERR_MISSING_PHONE,
    EnquiryTestCase,
    IST,
    append_enquiry_history,
)
from agentic_qa.model_rotation import (
    ROTATION_MODELS,
    is_failover_error,
    mark_model_rate_limited,
    next_model_order,
)


class ModelOutputError(RuntimeError):
    """Raised when the upstream LLM returns empty or malformed JSON output."""


logger = logging.getLogger(__name__)


DEFAULT_SYNTHETIC_MODEL = "rotate"
SYNTHETIC_ROTATION_MODELS = ROTATION_MODELS
DEFAULT_ROW_COUNT = 20
MAX_ROW_COUNT = 200
DEFAULT_TEMPERATURE = 0.7
DEFAULT_API_TIMEOUT_SECONDS = 90.0

DEFAULT_INDIC_LANGUAGES: tuple[str, ...] = (
    "Hindi",
    "Marathi",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Bengali",
    "Gujarati",
    "Punjabi",
    "Odia",
)

LANGUAGE_SAMPLE_SNIPPETS: dict[str, tuple[str, str, str]] = {
    "hindi": ("अनिता शर्मा", "कि", "संदीप १२३"),
    "marathi": ("विक्रम कुलकर्णी", "मी", "प्रकाश ४५"),
    "tamil": ("கார்த்திக் முருகன்", "மி", "தமிழ் ௧௨"),
    "telugu": ("సునీత రెడ్డి", "కి", "రాజు ౧౨"),
    "kannada": ("ಮಂಜುನಾಥ್ ರಾವ್", "ಕಿ", "ರಾಜು ೧೨"),
    "malayalam": ("അനൂപ് നായർ", "കി", "രാജു ൧൨"),
    "bengali": ("সৌম্য চ্যাটার্জি", "কি", "সৌম্য ১২"),
    "gujarati": ("પાર્થ પટેલ", "કિ", "રાજુ ૧૨"),
    "punjabi": ("ਹਰਪ੍ਰੀਤ ਸਿੰਘ", "ਕਿ", "ਰਵੀ ੧੨"),
    "odia": ("ସୁବ୍ରତ ଦାସ", "କି", "ସୁବ୍ରତ ୧୨"),
}

EDGE_CASE_SPECS: dict[str, tuple[str, str]] = {
    "valid_indic": (
        "Valid Indic names & Unicode scripts",
        (
            "Diverse realistic multi-word names across ALL specified Indic languages/scripts with "
            "native matras, virama/halant conjuncts, anusvara, nukta, and NFD vs NFC combining sequences; "
            "mixed-script / transliterated names in the selected scripts; valid right single quote \\u2019 "
            "(\"D\\u2019Souza\"), single trailing dot (\"A. P. J. Kalam.\"), fullwidth Latin letters "
            "(\"Ｖｉｋｒａｍ\"), 2-letter minimum (e.g. \"Om\" or a 2-letter Indic word), "
            "and an EXACT 60-character maximum boundary (never 61+)."
        ),
    ),
    "invalid_unicode": (
        "Invalid Indic, Unicode & disallowed-character names",
        (
            "Vary the base names across rows (never repeat one name): single base consonant + combining "
            "vowel matra in the selected scripts ONLY (strictly 1 \\p{L} + 1 \\p{M} — NEVER 2 base letters), "
            "lone combining marks, native digits of the selected scripts inside a name, ASCII digits in name "
            "(\"Kiran404\"), invisible Unicode format chars ZWSP \\u200B, ZWNJ \\u200C, ZWJ \\u200D, Soft Hyphen "
            "\\u00AD, RLM \\u200F, Bidi RLO \\u202E; lookalike disallowed punctuation (en-dash \\u2013, em-dash "
            "\\u2014, left quote \\u2018, backtick, double quotes); leading/trailing invalid separators (\".Neha\", "
            "\"-Kulkarni\", \"Vikram-\", \"Pooja'\", \"Arjun..\"); emojis/symbols & injection-like strings "
            "(\"Deepak 🔧\", \"Sonia@Verma\", \"<script>x</script>\", \"=CMD|'/C calc'\", \"'; DROP TABLE;\"). "
            "NOTE: do NOT emit consecutive dots between letters (like 'Foo..Bar') or >60-char names here."
        ),
    ),
    "incomplete_phones": (
        "Incomplete & boundary phone numbers",
        (
            "Paired with UNIQUE, varied valid names (English and selected Indic scripts only): "
            "prefix-only (\"+91\", \"0\", \"91\", \"+\"), too short (\"7\", \"81472\", \"741852963\" 9 digits, "
            "\"+91 83920\", \"079145263\" 10 chars with leading 0, \"+91 76543 2109\" 11 digits with 91), "
            "invalid starting digits/prefixes (\"5192837465\", \"0000000000\", \"1800123456\", "
            "\"02224123456\", \"+91 0823456712\"), over-length (\"00918472910384\", \"78234561902\"), "
            "and non-Indian codes (\"+1 8472910384\", \"+44 7911123456\")."
        ),
    ),
    "disallowed_phones": (
        "Disallowed characters & Unicode digits in phone",
        (
            "Paired with UNIQUE, varied valid names (English and selected Indic scripts only): "
            "non-ASCII digits including digits from the selected Indic scripts, Arabic-Indic (\"٨٤٢١٠٩٣٥٧١\"), "
            "Fullwidth (\"８４２１０９３５７１\"), Superscripts (\"⁸⁴²¹⁰⁹³⁵⁷¹\"); invisible Unicode chars in phone "
            "(\"\\u200b7654398120\", \"89123\\u200f45670\"); unstripped letters/punctuation "
            "(\"89234+10765\", \"++917823456190\", \"65432_19870\", \"74125/89630\", \"91234*56780\", "
            "\"71234abc89\", \"83456#12907\")."
        ),
    ),
    "normalization_precedence": (
        "Valid normalization, whitespace & name-first precedence",
        (
            "Varied 6/7/8/9-start Indian mobile numbers with spaces, hyphens, dots, parens, 0 prefix, "
            "91/+91 prefix, and NBSP \\u00A0 (\"+91\\u00A084210\\u00A093571\"); whitespace-only name "
            "(\" \\t\\u00A0 \") -> ERR_MISSING_NAME; varied valid name + whitespace-only phone (\"\\u00A0\\t\") -> "
            "ERR_MISSING_PHONE; and precedence cases where BOTH name and phone are missing/invalid "
            "(must expect the name error)."
        ),
    ),
}

SYNTHETIC_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cases": {
            "type": "array",
            "description": (
                "Generated enquiry test cases matching the requested row count and validation rules."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "case_id": {
                        "type": "string",
                        "description": "Unique short kebab-case identifier, e.g. syn-indic-mr-01.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Input string for input[name='name'] (<= 60 chars, no CR/LF).",
                    },
                    "phone": {
                        "type": "string",
                        "description": "Input string for input[name='phone'] (<= 20 chars, no CR/LF).",
                    },
                    "expected_error": {
                        "type": "string",
                        "description": (
                            "Empty string '' if submission succeeds, otherwise exact #form-error text."
                        ),
                    },
                },
                "required": ["case_id", "name", "phone", "expected_error"],
            },
        }
    },
    "required": ["cases"],
}


@dataclass
class SyntheticGenerationResult:
    """Result bundle returned by synthetic enquiry dataset generation."""

    prompt: str
    model: str
    row_count_requested: int
    row_count_generated: int
    indic_languages: list[str]
    edge_cases: list[str]
    cases: list[EnquiryTestCase]
    csv_text: str
    output_path: str | None
    duration_seconds: float
    token_usage: dict[str, int]
    generated_at: str
    label_mismatches: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "model": self.model,
            "row_count_requested": self.row_count_requested,
            "row_count_generated": self.row_count_generated,
            "indic_languages": list(self.indic_languages),
            "edge_cases": list(self.edge_cases),
            "csv_text": self.csv_text,
            "output_path": self.output_path,
            "duration_seconds": self.duration_seconds,
            "token_usage": dict(self.token_usage),
            "generated_at": self.generated_at,
            "label_mismatches_count": len(self.label_mismatches),
            "label_mismatches": list(self.label_mismatches),
            "cases": [
                {
                    "case_id": c.case_id,
                    "name": c.name,
                    "phone": c.phone,
                    "expected_error": c.expected_error,
                }
                for c in self.cases
            ],
        }


def validate_row_count(row_count: int) -> int:
    """Validate user-provided synthetic dataset row count."""
    if isinstance(row_count, bool):
        raise ValueError("row_count must be an integer between 1 and 200.")
    try:
        count = int(row_count)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("row_count must be an integer between 1 and 200.") from exc
    if count < 1 or count > MAX_ROW_COUNT:
        raise ValueError(f"row_count must be between 1 and {MAX_ROW_COUNT} (got {count}).")
    return count


def validate_temperature(temperature: float | None) -> float | None:
    """Validate optional Gemini sampling temperature (0.0 to 2.0)."""
    if temperature is None:
        return None
    if isinstance(temperature, bool):
        raise ValueError("temperature must be a number between 0.0 and 2.0.")
    try:
        val = float(temperature)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("temperature must be a number between 0.0 and 2.0.") from exc
    if math.isnan(val) or math.isinf(val) or val < 0.0 or val > 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0 (got {val}).")
    return val


def normalize_languages(indic_languages: Sequence[str] | str | None) -> list[str]:
    """Normalize user-selected Indic languages from a string or sequence."""
    if indic_languages is None:
        return list(DEFAULT_INDIC_LANGUAGES)

    items: list[str] = []
    if isinstance(indic_languages, str):
        parts = [p.strip() for p in re.split(r"[,;\n]+", indic_languages)]
        items = [p for p in parts if p]
    elif isinstance(indic_languages, (list, tuple)):
        for raw in indic_languages:
            if not isinstance(raw, str):
                raise ValueError("indic_languages items must be strings.")
            for part in re.split(r"[,;\n]+", raw):
                cleaned = part.strip()
                if cleaned:
                    items.append(cleaned)
    else:
        raise ValueError("indic_languages must be a string or list of strings.")

    deduped: list[str] = []
    seen: set[str] = set()
    for lang in items:
        key = lang.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(lang)

    if not deduped:
        raise ValueError("At least one Indic language/script must be provided.")
    return deduped


def normalize_edge_cases(edge_cases: Sequence[str] | str | None) -> list[str]:
    """Normalize selected edge-case category keys."""
    if edge_cases is None:
        return list(EDGE_CASE_SPECS.keys())

    if isinstance(edge_cases, str):
        raw_items = [p.strip() for p in re.split(r"[,;\s]+", edge_cases) if p.strip()]
    elif isinstance(edge_cases, (list, tuple)):
        raw_items = []
        for p in edge_cases:
            if not isinstance(p, str):
                raise ValueError("edge_cases items must be strings.")
            cleaned = p.strip()
            if cleaned:
                raw_items.append(cleaned)
    else:
        raise ValueError("edge_cases must be a string or list of strings.")

    if not raw_items:
        raise ValueError("At least one edge-case category must be selected.")
    if any(item.lower() == "all" for item in raw_items):
        return list(EDGE_CASE_SPECS.keys())

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item not in EDGE_CASE_SPECS:
            valid = ", ".join(EDGE_CASE_SPECS.keys())
            raise ValueError(f"Unknown edge-case category {item!r}. Choose from: {valid}")
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    return normalized


def build_synthetic_prompt(
    *,
    row_count: int = DEFAULT_ROW_COUNT,
    indic_languages: Sequence[str] | str | None = None,
    edge_cases: Sequence[str] | str | None = None,
    extra_instructions: str = "",
    diversity_seed: str | None = None,
) -> str:
    """Build the model prompt first before generating synthetic enquiry test rows."""
    count = validate_row_count(row_count)
    languages = normalize_languages(indic_languages)
    categories = normalize_edge_cases(edge_cases)

    lang_display = ", ".join(languages)
    scoped_names: list[str] = ["Vikram Kulkarni", "Meera Nair"]
    scoped_matras: list[str] = []
    scoped_digits: list[str] = []
    for lang in languages:
        snippet = LANGUAGE_SAMPLE_SNIPPETS.get(lang.lower())
        if snippet:
            scoped_names.append(snippet[0])
            scoped_matras.append(f'"{snippet[1]}"')
            scoped_digits.append(f'"{snippet[2]}"')

    scoped_names_str = ", ".join(f'`"{n}"`' for n in scoped_names)
    matra_examples_str = ", ".join(scoped_matras) if scoped_matras else 'a single base consonant + combining matra (e.g., `"a\\u0301"`)'
    digit_examples_str = ", ".join(scoped_digits) if scoped_digits else "native script digits of the chosen script"
    selected_lower = {lang.lower() for lang in languages}
    unrequested = [lang for lang in DEFAULT_INDIC_LANGUAGES if lang.lower() not in selected_lower]
    scope_exclusion = (
        f"Do NOT introduce unrequested Indic scripts (such as {', '.join(unrequested)})."
        if unrequested
        else "Keep each row's script consistent with its target language."
    )

    category_lines = []
    for idx, key in enumerate(categories, start=1):
        label, desc = EDGE_CASE_SPECS[key]
        category_lines.append(f"{idx}. **{label}** (`{key}`):\n   - {desc}")
    categories_block = "\n".join(category_lines)

    boundary_hint = ""
    if "valid_indic" in categories and count >= 10:
        boundary_hint = (
            "- **Include a 60-char boundary test:** include at least one row with a valid name whose "
            "trimmed length is **EXACTLY 60 characters** (`expected_error: \"\"`).\n"
        )

    seed_line = f"- Variation seed: `{diversity_seed}` (generate fresh, varied names and numbers for this seed).\n" if diversity_seed else ""

    extra_block = ""
    cleaned_extra = str(extra_instructions or "").strip()
    if cleaned_extra:
        extra_block = f"\n## Additional User Instructions\n{cleaned_extra}\n"

    return (
        "You are generating a synthetic QA test dataset for `#enquiry-form` on "
        "Sharda Engineering Works (https://sharda-engg.in).\n\n"
        "## User Configuration\n"
        f"- Target total rows: {count} (generate EXACTLY {count} rows with unique `case_id` values).\n"
        f"- Indic languages/scripts to cover: {lang_display}\n"
        "  (Distribute valid names, script-specific combining marks/matras, and script-specific "
        "invalid/digit edge cases across ALL listed Indic languages/scripts.)\n"
        f"{seed_line}\n"
        "## Diversity, Language Scope & Randomness Rules (CRITICAL)\n"
        f"- **STRICT LANGUAGE/SCRIPT SCOPE:** ONLY use English/Latin and scripts belonging to {lang_display}. "
        f"{scope_exclusion}\n"
        "- **NEVER repeat placeholder names or numbers across rows.** In particular, do NOT repeat "
        "`\"Ramesh Patil\"`, `\"Ramesh\"`, or `\"9876543210\"` as filler across multiple rows.\n"
        "- **Randomize valid names on phone-error rows:** every row testing an invalid/incomplete/missing "
        "phone MUST pair it with a DIFFERENT, realistic valid name drawn randomly across English and "
        f"{lang_display} (such as {scoped_names_str}, and never repeating the same name repeatedly).\n"
        "- **Randomize valid phones on name-error & valid rows:** generate a DIFFERENT, freshly randomized "
        "valid 10-digit Indian mobile number starting with 6, 7, 8, or 9 on EVERY row (varying digits and "
        "formats like `6719402835`, `+91 83920 14756`, `076512 89034`, `94218-30765`, `91(68342)19057`) — "
        "never copy or cycle a fixed pool of phone numbers.\n"
        "- **Randomize invalid-name stems:** apply digits, invisible Unicodes, dashes, symbols, and invalid "
        "punctuation to DIFFERENT English and Indic names rather than modifying one name repeatedly.\n"
        "- **No filler padding rows:** distribute ALL requested rows proportionally across the selected "
        "edge-case categories; do NOT pad the tail with repetitive `syn-extra-*` valid rows recycling the "
        "same names or sequential phone numbers.\n"
        f"{boundary_hint}\n"
        "## Output Format\n"
        "Return JSON matching the provided schema (`cases` array of objects), where each row "
        "maps cleanly to the 4-column UTF-8 CSV schema `case_id,name,phone,expected_error`:\n"
        "- `case_id`: unique short kebab-case identifier (e.g., `syn-indic-valid-01`, `syn-phone-incomplete-01`).\n"
        "- `name`: string passed directly to Playwright `input[name=\"name\"].fill(name)`.\n"
        "- `phone`: string passed directly to Playwright `input[name=\"phone\"].fill(phone)`.\n"
        "- `expected_error`: empty string `\"\"` when submission should succeed and open WhatsApp; "
        "otherwise the EXACT `#form-error` string.\n"
        "- NEVER embed `\\n` or `\\r` inside `name` or `phone` (single-line `<input>` elements strip line breaks).\n"
        "- **CRITICAL HTML DOM `maxlength` constraint:** `<input name=\"name\">` has `maxlength=\"60\"` and "
        "`<input name=\"phone\">` has `maxlength=\"20\"`, which silently truncates longer strings BEFORE JavaScript runs. "
        "Therefore: keep ALL `name` values <= 60 chars (NEVER generate a >60-char `name` expecting `ERR_INVALID_NAME`, "
        "and if testing a 60-char boundary make it EXACTLY 60 chars with `expected_error: \"\"`) and ALL `phone` values <= 20 chars.\n\n"
        "## Exact Validation Rules (from fixtures/script.js)\n"
        "1. **Precedence**:\n"
        "   - `name` is validated BEFORE `phone`. If BOTH `name` and `phone` are empty or invalid, "
        "`#form-error` shows ONLY the `name` error (`aria-invalid=\"true\"` on `name` only).\n"
        "   - Therefore, every row intended to test a `phone` error MUST use a valid `name`.\n\n"
        "2. **Name rules (`cleanName`)**:\n"
        "   - Normalizes whitespace first: `raw.replace(/\\s+/g, \" \").trim()`.\n"
        f"   - Empty after trim -> `expected_error` = {ERR_MISSING_NAME!r}\n"
        "   - Otherwise must pass ALL of:\n"
        "     a) Length <= 60 chars after trimming/collapsing whitespace (remember DOM `maxlength=\"60\"`).\n"
        "     b) Regex: `/^[\\p{L}\\p{M}]+(?:[ .'\\u2019-]+[\\p{L}\\p{M}]+)*\\.?$/u`\n"
        "        - Allowed characters: Unicode letters `\\p{L}` and combining marks `\\p{M}`.\n"
        "        - Allowed separators between groups: ASCII space `' '`, `.`, `'`, `\\u2019` (`’`), `-`; "
        "optional single trailing `.`.\n"
        "        - **Consecutive separator caveat:** because `[ .'\\u2019-]+` uses `+`, consecutive separators "
        "BETWEEN letter groups (such as `\"Vikram..Joshi\"` or `\"A--B\"`) ARE ACCEPTED as valid. Do NOT emit "
        "`\"Name..Surname\"` expecting `ERR_INVALID_NAME`; only leading separators (`\".Neha\"`), trailing non-dot "
        "separators (`\"Vikram-\"`), or multiple trailing dots (`\"Arjun..\"`) fail.\n"
        "     c) At least 2 `\\p{L}` letters: `(name.match(/\\p{L}/gu) || []).length >= 2`.\n"
        f"        - Crucial subtlety: 1 base consonant + 1 combining vowel matra/diacritic (such as {matra_examples_str}) "
        "has length 2 but only 1 `\\p{L}` -> INVALID. NEVER emit 2 base letters (such as `'रर'`, `'ਕਕ'`, or `'aa'`) "
        "expecting `ERR_INVALID_NAME`, because 2 base letters count as `2 >= 2` and are VALID.\n"
        f"        - For script-digit invalid-name tests in {lang_display}, use examples like {digit_examples_str}.\n"
        f"   - If (a), (b), or (c) fails -> `expected_error` = {ERR_INVALID_NAME!r}\n"
        "   - Note on JS `\\s` vs format characters: ECMA-262 `\\s` includes spaces, `\\t`, `\\u00A0` (NBSP), "
        "`\\u2003`, `\\u3000`, and `\\uFEFF` (BOM), which `cleanName` collapses/trims. Format chars (`Cf`) "
        "such as ZWSP `\\u200B`, ZWNJ `\\u200C`, ZWJ `\\u200D`, Soft Hyphen `\\u00AD`, Word Joiner `\\u2060`, "
        "LRM/RLM `\\u200E`/`\\u200F`, and Bidi Override `\\u202E` are NOT `\\s`, `\\p{L}`, or `\\p{M}` and FAIL `cleanName`.\n\n"
        "3. **Phone rules (`normalisePhone`)**:\n"
        f"   - Empty after `trim()` -> `expected_error` = {ERR_MISSING_PHONE!r}\n"
        "   - Strips `[\\s\\-().]`:\n"
        "     a) Must match `/^\\+?\\d+$/` (ASCII `0-9` only, optional single leading `+`).\n"
        "     b) Strips leading `+`. If 12 digits starting with `\"91\"`, strips `\"91\"`; "
        "else if 11 digits starting with `\"0\"`, strips `\"0\"`.\n"
        "     c) Final 10 digits must match `/^[6-9]\\d{9}$/`.\n"
        f"   - Otherwise -> `expected_error` = {ERR_INVALID_PHONE!r}\n\n"
        f"## Required Edge-Case Categories (scale proportionally across {count} rows)\n"
        f"{categories_block}\n"
        f"{extra_block}"
    )


def _load_dotenv_best_effort() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _get_gemini_api_key() -> str:
    _load_dotenv_best_effort()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key.strip():
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "Set it in your environment or .env file (see .env.example)."
        )
    return api_key.strip()


def _resolve_model_order(model_name: str | None = None) -> tuple[str, ...]:
    _load_dotenv_best_effort()
    return next_model_order(model_name)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1)
        text = re.sub(r"\s*```$", "", text, count=1)
    return text.strip()


def _is_js_whitespace(ch: str) -> bool:
    return ch in "\t\n\r\x0b\x0c \xa0\ufeff\u2028\u2029" or unicodedata.category(ch) == "Zs"


def _js_trim(text: str) -> str:
    start = 0
    end = len(text)
    while start < end and _is_js_whitespace(text[start]):
        start += 1
    while end > start and _is_js_whitespace(text[end - 1]):
        end -= 1
    return text[start:end]


def _js_collapse_ws_and_trim(text: str) -> str:
    out: list[str] = []
    in_ws = False
    for ch in text:
        if _is_js_whitespace(ch):
            if out and not in_ws:
                out.append(" ")
            in_ws = True
        else:
            out.append(ch)
            in_ws = False
    if out and out[-1] == " ":
        out.pop()
    return "".join(out)


def _is_lm(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M")


def _utf16_len(text: str) -> int:
    """Return string length in UTF-16 code units, matching JS String.length & HTML maxlength."""
    return len(text.encode("utf-16-le")) // 2


def _slice_utf16(text: str, max_units: int) -> str:
    """Slice *text* to at most *max_units* UTF-16 code units without splitting surrogate pairs."""
    if _utf16_len(text) <= max_units:
        return text
    units = 0
    out: list[str] = []
    for ch in text:
        ch_units = 2 if ord(ch) > 0xFFFF else 1
        if units + ch_units > max_units:
            break
        out.append(ch)
        units += ch_units
    return "".join(out)


def _clamp_name_for_dom(name: str) -> str:
    """Ensure generated name fits within HTML maxlength='60' UTF-16 code units cleanly."""
    if _utf16_len(name) <= 60:
        return name
    clamped = _slice_utf16(name, 60)
    # If clamping cut inside a valid name leaving a trailing separator, trim trailing separators.
    if _clean_name_mirror(name, check_length=False) and not _clean_name_mirror(clamped):
        trimmed = clamped
        while trimmed and not _clean_name_mirror(trimmed):
            prev = trimmed
            trimmed = trimmed.rstrip(" '\u2019-\t\xa0")
            if trimmed.endswith(".."):
                trimmed = trimmed[:-1]
            elif trimmed.endswith(".") and (len(trimmed) < 2 or not _is_lm(trimmed[-2])):
                trimmed = trimmed[:-1]
            if trimmed == prev:
                break
        trimmed = trimmed.rstrip(" '\u2019-\t\xa0")
        if _clean_name_mirror(trimmed):
            return trimmed
    return clamped


def _clean_name_mirror(raw: str, *, check_length: bool = True) -> str:
    """Python mirror of cleanName() in fixtures/script.js."""
    name = _js_collapse_ws_and_trim(raw)
    if not name or (check_length and _utf16_len(name) > 60):
        return ""
    body = name[:-1] if name.endswith(".") else name
    if not body or not _is_lm(body[0]) or not _is_lm(body[-1]):
        return ""
    for ch in body:
        if not (_is_lm(ch) or ch in " .'\u2019-"):
            return ""
    letter_count = sum(1 for ch in name if unicodedata.category(ch).startswith("L"))
    if letter_count < 2:
        return ""
    return name


def _normalise_phone_mirror(raw: str) -> str:
    """Python mirror of normalisePhone() in fixtures/script.js."""
    digits = "".join(ch for ch in raw if not (_is_js_whitespace(ch) or ch in "-()."))
    if not re.fullmatch(r"\+?[0-9]+", digits):
        return ""
    if digits.startswith("+"):
        digits = digits[1:]
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not re.fullmatch(r"[6-9][0-9]{9}", digits):
        return ""
    return f"+91 {digits[:5]} {digits[5:]}"


def evaluate_expected_error(name: str, phone: str) -> str:
    """Compute exact expected #form-error text matching fixtures/script.js + DOM maxlength."""
    dom_name = _slice_utf16(name, 60)
    dom_phone = _slice_utf16(phone, 20)
    raw_name = _js_trim(dom_name)
    if not raw_name:
        return ERR_MISSING_NAME
    if not _clean_name_mirror(raw_name):
        return ERR_INVALID_NAME
    if not _js_trim(dom_phone):
        return ERR_MISSING_PHONE
    if not _normalise_phone_mirror(dom_phone):
        return ERR_INVALID_PHONE
    return ""


def _random_valid_indian_phone(
    rng: random.Random,
    used_raw: set[str],
    used_normalized: set[str] | None = None,
) -> str:
    """Generate a unique random formatted 10-digit Indian mobile number."""
    formats = (
        "{d}",
        "{d5} {d5_tail}",
        "{d5}-{d5_tail}",
        "+91 {d5} {d5_tail}",
        "0{d}",
        "({d5}) {d5_tail}",
    )
    for _ in range(100):
        first = rng.choice("6789")
        rest = "".join(rng.choice("0123456789") for _ in range(9))
        digits = first + rest
        if digits == "9876543210":
            continue
        norm = f"+91 {digits[:5]} {digits[5:]}"
        if used_normalized is not None and norm in used_normalized:
            continue
        candidate = rng.choice(formats).format(d=digits, d5=digits[:5], d5_tail=digits[5:])
        if candidate not in used_raw and _utf16_len(candidate) <= 20:
            used_raw.add(candidate)
            if used_normalized is not None:
                used_normalized.add(norm)
            return candidate
    fallback = f"{rng.choice('6789')}{rng.randint(100000000, 999999999)}"
    used_raw.add(fallback)
    if used_normalized is not None:
        used_normalized.add(f"+91 {fallback[:5]} {fallback[5:]}")
    return fallback


def _postprocess_cases(
    cases: list[EnquiryTestCase],
    *,
    rng: random.Random | None = None,
    mismatches_out: list[dict[str, str]] | None = None,
) -> list[EnquiryTestCase]:
    """Enforce DOM maxlength, diversify repeated valid phones, and log/correct script.js label mismatches."""
    gen_rng = rng or random.Random()
    used_phones: set[str] = {c.phone for c in cases}
    seen_valid_norm_phones: set[str] = set()
    cleaned: list[EnquiryTestCase] = []

    for case in cases:
        name = _clamp_name_for_dom(case.name)
        phone = _slice_utf16(case.phone, 20)
        norm_phone = _normalise_phone_mirror(phone)
        if norm_phone:
            if norm_phone in seen_valid_norm_phones:
                phone = _random_valid_indian_phone(gen_rng, used_phones, seen_valid_norm_phones)
            else:
                seen_valid_norm_phones.add(norm_phone)

        verified_error = evaluate_expected_error(name, phone)
        if case.expected_error != verified_error:
            mismatch = {
                "case_id": case.case_id,
                "name": name,
                "phone": phone,
                "model_expected_error": case.expected_error,
                "mirror_expected_error": verified_error,
            }
            if mismatches_out is not None:
                mismatches_out.append(mismatch)
            logger.warning(
                "Synthetic label mismatch for %s (name=%r, phone=%r): model expected %r, "
                "script.js mirror expected %r (corrected to mirror expectation).",
                case.case_id,
                name,
                phone,
                case.expected_error,
                verified_error,
            )
        cleaned.append(
            EnquiryTestCase(
                case_id=case.case_id,
                name=name,
                phone=phone,
                expected_error=verified_error,
            )
        )
    return cleaned


def _parse_generated_cases(
    raw_json_text: str,
    *,
    row_count: int,
    mismatches_out: list[dict[str, str]] | None = None,
) -> list[EnquiryTestCase]:
    cleaned_json = _strip_json_fences(raw_json_text)
    if not cleaned_json:
        raise ModelOutputError("Model returned an empty response instead of JSON cases.")
    try:
        payload = json.loads(cleaned_json)
    except json.JSONDecodeError as exc:
        raise ModelOutputError(f"Model returned invalid JSON: {exc}") from exc
    raw_cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ModelOutputError("Model JSON did not contain a non-empty 'cases' list.")

    cases: list[EnquiryTestCase] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_cases, start=1):
        if not isinstance(item, dict):
            continue
        base_id = str(item.get("case_id") or "").strip() or f"syn-{idx:03d}"
        case_id = base_id
        suffix = 2
        while case_id in seen_ids:
            case_id = f"{base_id}-{suffix}"
            suffix += 1
        seen_ids.add(case_id)

        raw_name = item.get("name")
        raw_phone = item.get("phone")
        raw_err = item.get("expected_error")
        name = ("" if raw_name is None else str(raw_name)).replace("\r", "").replace("\n", "")
        phone = ("" if raw_phone is None else str(raw_phone)).replace("\r", "").replace("\n", "")
        expected_error = ("" if raw_err is None else str(raw_err)).strip()
        cases.append(
            EnquiryTestCase(
                case_id=case_id,
                name=name,
                phone=phone,
                expected_error=expected_error,
            )
        )
        if len(cases) >= row_count:
            break

    if not cases:
        raise ModelOutputError("No valid enquiry test rows could be parsed from model output.")
    return _postprocess_cases(cases, mismatches_out=mismatches_out)


def call_synthetic_model(
    *,
    prompt: str,
    model_name: str | None = None,
    temperature: float | None = DEFAULT_TEMPERATURE,
    timeout: float = DEFAULT_API_TIMEOUT_SECONDS,
) -> tuple[str, dict[str, int], str]:
    """Call Gemini Interactions API with structured JSON output and automatic model rotation/failover."""
    api_key = _get_gemini_api_key()
    model_order = _resolve_model_order(model_name)

    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is required for synthetic data generation. "
            "Install optional dependencies with `uv pip install -e '.[agentic]'`."
        ) from exc

    client = genai.Client(api_key=api_key)
    validated_temp = validate_temperature(temperature)
    base_kwargs: dict[str, Any] = {
        "input": prompt,
        "store": False,
        "timeout": timeout,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": SYNTHETIC_RESPONSE_SCHEMA,
        },
    }
    if validated_temp is not None:
        base_kwargs["generation_config"] = {"temperature": validated_temp}

    from agentic_qa.model_rotation import is_model_cooling_down

    interaction = None
    resolved_model = model_order[0]
    tried: set[str] = set()
    skipped_same_bucket: set[str] = set()
    last_exc: Exception | None = None

    # Try each candidate model once (skipping shared-bucket & cooling-down models while healthy ones remain),
    # with bounded transient retries only when a single model hits a short non-quota transient error.
    single_model_attempts = 3 if len(model_order) == 1 else 1
    if len(model_order) == 1:
        candidate_model = model_order[0]
        for attempt in range(single_model_attempts):
            request_kwargs = {**base_kwargs, "model": candidate_model}
            try:
                interaction = client.interactions.create(**request_kwargs)
                status_val = str(getattr(interaction, "status", "") or "").lower()
                if status_val == "failed":
                    errors_val = getattr(interaction, "errors", None) or "interaction status=failed"
                    raise RuntimeError(f"Gemini interaction failed: {errors_val}")
                resolved_model = candidate_model
                break
            except Exception as exc:
                last_exc = exc
                if is_failover_error(exc):
                    delay_sec, _affected = mark_model_rate_limited(candidate_model, exc)
                    if delay_sec <= 10.0 and attempt < single_model_attempts - 1:
                        time.sleep(2 * (attempt + 1))
                        continue
                raise
    else:
        for idx, candidate_model in enumerate(model_order):
            if candidate_model in tried or candidate_model in skipped_same_bucket:
                continue
            if idx > 0 and is_model_cooling_down(candidate_model):
                remaining = [
                    m for m in model_order[idx + 1 :] if m not in tried and m not in skipped_same_bucket
                ]
                if any(not is_model_cooling_down(m) for m in remaining):
                    continue
            tried.add(candidate_model)
            request_kwargs = {**base_kwargs, "model": candidate_model}
            try:
                interaction = client.interactions.create(**request_kwargs)
                status_val = str(getattr(interaction, "status", "") or "").lower()
                if status_val == "failed":
                    errors_val = getattr(interaction, "errors", None) or "interaction status=failed"
                    raise RuntimeError(f"Gemini interaction failed: {errors_val}")
                resolved_model = candidate_model
                break
            except Exception as exc:
                last_exc = exc
                if not is_failover_error(exc):
                    raise
                delay_sec, affected = mark_model_rate_limited(candidate_model, exc)
                skipped_same_bucket.update(affected)
                next_model_cand = next(
                    (
                        m
                        for m in model_order[idx + 1 :]
                        if m not in tried and m not in skipped_same_bucket and not is_model_cooling_down(m)
                    ),
                    None,
                )
                if next_model_cand is None:
                    next_model_cand = next(
                        (
                            m
                            for m in model_order[idx + 1 :]
                            if m not in tried and m not in skipped_same_bucket
                        ),
                        None,
                    )
                if next_model_cand is not None:
                    cooldown_note = f" (cooldown ~{int(delay_sec)}s)" if delay_sec > 0 else ""
                    logger.warning(
                        "[enquiry_synthetic] Model '%s' failed%s; failing over to '%s'.",
                        candidate_model,
                        cooldown_note,
                        next_model_cand,
                    )
                    continue
                raise

    if interaction is None:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Synthetic model call failed without returning an interaction response.")
    raw_text = str(getattr(interaction, "output_text", "") or "")
    usage = getattr(interaction, "usage", None)
    token_usage = {
        "input_tokens": int(getattr(usage, "total_input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "total_output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    if token_usage["total_tokens"] == 0:
        token_usage["total_tokens"] = token_usage["input_tokens"] + token_usage["output_tokens"]
    return raw_text, token_usage, resolved_model


def generate_synthetic_cases(
    *,
    row_count: int = DEFAULT_ROW_COUNT,
    indic_languages: Sequence[str] | str | None = None,
    edge_cases: Sequence[str] | str | None = None,
    extra_instructions: str = "",
    model_name: str | None = None,
    temperature: float | None = DEFAULT_TEMPERATURE,
    output_path: str | Path | None = None,
    history_dir: str | Path | None = None,
    dataset_label: str | None = None,
    diversity_seed: str | None = None,
) -> SyntheticGenerationResult:
    """Build the prompt first, invoke the model, serialize CSV, and optionally persist history."""
    count = validate_row_count(row_count)
    validated_temp = validate_temperature(temperature)
    languages = normalize_languages(indic_languages)
    categories = normalize_edge_cases(edge_cases)
    seed = diversity_seed or uuid.uuid4().hex[:8]
    prompt = build_synthetic_prompt(
        row_count=count,
        indic_languages=languages,
        edge_cases=categories,
        extra_instructions=extra_instructions,
        diversity_seed=seed,
    )

    t0 = time.monotonic()
    raw_text, token_usage, resolved_model = call_synthetic_model(
        prompt=prompt,
        model_name=model_name,
        temperature=validated_temp,
    )
    label_mismatches: list[dict[str, str]] = []
    cases = _parse_generated_cases(raw_text, row_count=count, mismatches_out=label_mismatches)
    csv_text = cases_to_csv_text(cases)
    duration = round(time.monotonic() - t0, 2)
    generated_at = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")

    written_path: str | None = None
    if output_path is not None:
        written = write_enquiry_csv(cases, output_path)
        written_path = str(written)

    if history_dir is not None:
        resolved_dataset = dataset_label or written_path or ""
        if not dataset_label and written_path:
            try:
                rel = Path(written_path).resolve().relative_to(Path(history_dir).resolve()).as_posix()
                if rel.startswith(("generated/", "uploads/")):
                    resolved_dataset = rel
            except ValueError:
                pass
        append_enquiry_history(
            history_dir,
            {
                "run_id": f"gen-{datetime.now(IST).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}",
                "kind": "generate",
                "timestamp": generated_at,
                "status": "generated",
                "parameters": {
                    "row_count": count,
                    "indic_languages": languages,
                    "edge_cases": categories,
                    "model": resolved_model,
                    "temperature": validated_temp,
                    "extra_instructions": str(extra_instructions or "").strip()[:500],
                    "dataset": resolved_dataset,
                },
                "results": {
                    "generated_rows": len(cases),
                    "dataset": resolved_dataset,
                    "duration_seconds": duration,
                    "input_tokens": token_usage["input_tokens"],
                    "output_tokens": token_usage["output_tokens"],
                    "total_tokens": token_usage["total_tokens"],
                    "label_mismatches_count": len(label_mismatches),
                    "label_mismatches": label_mismatches[:25],
                },
            },
        )

    return SyntheticGenerationResult(
        prompt=prompt,
        model=resolved_model,
        row_count_requested=count,
        row_count_generated=len(cases),
        indic_languages=languages,
        edge_cases=categories,
        cases=cases,
        csv_text=csv_text,
        output_path=written_path,
        duration_seconds=duration,
        token_usage=token_usage,
        generated_at=generated_at,
        label_mismatches=label_mismatches,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-enquiry-generate",
        description="Standalone Gemini synthetic enquiry CSV generator (Indic + edge cases).",
    )
    parser.add_argument(
        "--rows",
        "--count",
        dest="rows",
        type=int,
        default=DEFAULT_ROW_COUNT,
        help=f"Number of synthetic CSV rows to generate (1-{MAX_ROW_COUNT}, default: {DEFAULT_ROW_COUNT}).",
    )
    parser.add_argument(
        "--languages",
        action="append",
        default=None,
        help=(
            "Indic languages/scripts to cover (comma-separated or repeated). "
            f"Defaults to: {', '.join(DEFAULT_INDIC_LANGUAGES)}"
        ),
    )
    parser.add_argument(
        "--edge-cases",
        default="all",
        help=(
            "Comma-separated edge-case categories or 'all'. "
            f"Choices: {', '.join(EDGE_CASE_SPECS.keys())}"
        ),
    )
    parser.add_argument(
        "--extra",
        default="",
        help="Optional extra instructions appended to the model prompt.",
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
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--output",
        default="artifacts/enquiry_tests/synthetic.csv",
        help="Output CSV path (default: artifacts/enquiry_tests/synthetic.csv).",
    )
    parser.add_argument(
        "--history-dir",
        default="artifacts/enquiry_tests",
        help="Directory to store history.json (default: artifacts/enquiry_tests).",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Skip appending this generation run to history.json.",
    )
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="Generate and print the prompt without calling the model or writing a CSV.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the generated prompt before calling the model.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    seed: str | None = None if args.prompt_only else uuid.uuid4().hex[:8]
    try:
        prompt = build_synthetic_prompt(
            row_count=args.rows,
            indic_languages=args.languages,
            edge_cases=args.edge_cases,
            extra_instructions=args.extra,
            diversity_seed=seed,
        )
    except ValueError as exc:
        print(f"Invalid generator option: {exc}", file=sys.stderr)
        return 2

    if args.prompt_only or args.show_prompt:
        print(prompt)
    if args.prompt_only:
        return 0

    try:
        result = generate_synthetic_cases(
            row_count=args.rows,
            indic_languages=args.languages,
            edge_cases=args.edge_cases,
            extra_instructions=args.extra,
            model_name=args.model,
            temperature=args.temperature,
            output_path=args.output,
            history_dir=None if args.no_history else args.history_dir,
            diversity_seed=seed,
        )
    except Exception as exc:
        print(f"Synthetic generation failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Generated {result.row_count_generated}/{result.row_count_requested} rows "
        f"using {result.model} ({result.duration_seconds}s, "
        f"{result.token_usage.get('total_tokens', 0)} tokens) -> {result.output_path}"
    )
    if result.label_mismatches:
        print(
            f"Warning: {len(result.label_mismatches)} row(s) had model expected_error mismatches "
            "against the script.js validation mirror (corrected to mirror expectation):",
            file=sys.stderr,
        )
        for m in result.label_mismatches[:10]:
            print(
                f"  - {m['case_id']}: model={m['model_expected_error']!r} -> "
                f"mirror={m['mirror_expected_error']!r}",
                file=sys.stderr,
            )
        if len(result.label_mismatches) > 10:
            print(
                f"  ... (+{len(result.label_mismatches) - 10} more)",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
