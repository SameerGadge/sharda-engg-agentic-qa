from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Callable, Literal


ScenarioCategory = Literal["baseline", "bug", "selector_drift"]


@dataclass(frozen=True)
class MutationScenario:
    id: str
    category: ScenarioCategory
    description: str
    apply_fn: Callable[[Path], None]
    heal_source_test: str | None = None


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"Expected snippet {old!r} not found in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _replace_all(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"Expected snippet {old!r} not found in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def _mutate_baseline(_site_dir: Path) -> None:
    return


def _mutate_broken_anchor(site_dir: Path) -> None:
    _replace_once(
        site_dir / "index.html",
        '<a href="#services">Services</a>',
        '<a href="#services-broken">Services</a>',
    )


def _mutate_wrong_whatsapp_number(site_dir: Path) -> None:
    _replace_once(
        site_dir / "script.js",
        'var WHATSAPP_NUMBER = "918975590977";',
        'var WHATSAPP_NUMBER = "919999999999";',
    )


def _mutate_removed_required_check(site_dir: Path) -> None:
    _replace_once(
        site_dir / "script.js",
        "if (!name || !phone) { err.hidden = false; return; }",
        "if (false) { err.hidden = false; return; }",
    )


def _mutate_missing_alt_text(site_dir: Path) -> None:
    _replace_once(
        site_dir / "index.html",
        '<img src="images/lathe.jpg" alt="Lathe machine"',
        '<img src="images/lathe.jpg"',
    )


def _mutate_broken_image_path(site_dir: Path) -> None:
    _replace_once(
        site_dir / "index.html",
        'src="images/bench-grinder.jpg"',
        'src="images/missing-grinder.jpg"',
    )


def _mutate_selector_drift_form_id(site_dir: Path) -> None:
    _replace_all(site_dir / "index.html", 'id="enquiry-form"', 'id="quote-enquiry-form"')
    _replace_all(site_dir / "script.js", '"enquiry-form"', '"quote-enquiry-form"')


def _mutate_selector_drift_nav_toggle(site_dir: Path) -> None:
    _replace_all(site_dir / "index.html", 'class="nav-toggle"', 'class="mobile-menu-btn"')
    _replace_all(site_dir / "style.css", ".nav-toggle", ".mobile-menu-btn")
    _replace_all(site_dir / "script.js", '".nav-toggle"', '".mobile-menu-btn"')


BENCHMARK_SCENARIOS: list[MutationScenario] = [
    MutationScenario(
        id="baseline",
        category="baseline",
        description="Unmodified local snapshot of sharda-engg.in (zero-bug control).",
        apply_fn=_mutate_baseline,
    ),
    MutationScenario(
        id="broken_anchor",
        category="bug",
        description="Header nav link points to nonexistent #services-broken anchor.",
        apply_fn=_mutate_broken_anchor,
    ),
    MutationScenario(
        id="wrong_whatsapp_number",
        category="bug",
        description="script.js WHATSAPP_NUMBER changed from 918975590977 to 919999999999.",
        apply_fn=_mutate_wrong_whatsapp_number,
    ),
    MutationScenario(
        id="removed_required_check",
        category="bug",
        description="script.js required name/phone validation guard bypassed.",
        apply_fn=_mutate_removed_required_check,
    ),
    MutationScenario(
        id="missing_alt_text",
        category="bug",
        description="Removed alt attribute from gallery lathe image.",
        apply_fn=_mutate_missing_alt_text,
    ),
    MutationScenario(
        id="broken_image_path",
        category="bug",
        description="Changed bench-grinder.jpg path to nonexistent missing-grinder.jpg.",
        apply_fn=_mutate_broken_image_path,
    ),
    MutationScenario(
        id="selector_drift_form_id",
        category="selector_drift",
        description="Renamed #enquiry-form to #quote-enquiry-form across HTML and script.js.",
        apply_fn=_mutate_selector_drift_form_id,
        heal_source_test="tests/test_enquiry_form.py",
    ),
    MutationScenario(
        id="selector_drift_nav_toggle",
        category="selector_drift",
        description="Renamed .nav-toggle to .mobile-menu-btn across HTML, CSS, and script.js.",
        apply_fn=_mutate_selector_drift_nav_toggle,
        heal_source_test="tests/test_metadata_and_nav.py",
    ),
]


def prepare_mutated_site(
    fixtures_dir: Path,
    dest_dir: Path,
    scenario: MutationScenario,
) -> Path:
    """Copy *fixtures_dir* into *dest_dir* and apply *scenario* mutation non-destructively."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(fixtures_dir, dest_dir)
    scenario.apply_fn(dest_dir)
    return dest_dir
