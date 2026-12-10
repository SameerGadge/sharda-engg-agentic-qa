from __future__ import annotations

from typing import TYPE_CHECKING

from playwright.sync_api import Page, expect

if TYPE_CHECKING:
    from tests.conftest import FirstPartyDiagnostics


EXPECTED_TITLE = "Sharda Engineering Works, Nagpur | Machining and Auto Repair"
EXPECTED_CANONICAL = "https://sharda-engg.in/"
EXPECTED_NAV_ANCHORS = [
    ("Services", "#services"),
    ("Auto repair", "#auto"),
    ("How we work", "#work-types"),
    ("About", "#about"),
    ("Gallery", "#gallery"),
    ("Get a quote", "#contact"),
]


def _assert_no_horizontal_overflow(page: Page) -> None:
    metrics = page.evaluate(
        """() => ({
            scrollWidth: document.documentElement.scrollWidth,
            clientWidth: document.documentElement.clientWidth,
            innerWidth: window.innerWidth,
        })"""
    )
    assert metrics["scrollWidth"] <= metrics["clientWidth"], (
        f"Horizontal overflow detected: scrollWidth={metrics['scrollWidth']} > "
        f"clientWidth={metrics['clientWidth']} (innerWidth={metrics['innerWidth']})"
    )


def test_title_meta_description_and_canonical(
    home_page: Page,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    expect(home_page).to_have_title(EXPECTED_TITLE)

    meta_desc = home_page.locator('head meta[name="description"]')
    expect(meta_desc).to_have_count(1)
    description = meta_desc.get_attribute("content") or ""
    assert "Sharda Engineering Works" in description
    assert "Nagpur" in description
    assert len(description.strip()) > 50

    canonical = home_page.locator('head link[rel="canonical"]')
    expect(canonical).to_have_count(1)
    assert canonical.get_attribute("href") == EXPECTED_CANONICAL
    diagnostics.assert_clean()


def test_header_nav_and_all_hash_anchors_resolve(
    home_page: Page,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    nav_links = home_page.locator("#site-nav a")
    expect(nav_links).to_have_count(len(EXPECTED_NAV_ANCHORS))

    actual_nav = [
        (nav_links.nth(i).inner_text().strip(), nav_links.nth(i).get_attribute("href"))
        for i in range(len(EXPECTED_NAV_ANCHORS))
    ]
    assert actual_nav == EXPECTED_NAV_ANCHORS

    # Verify every internal #anchor on the page resolves to a unique DOM target
    hrefs: list[str] = home_page.eval_on_selector_all(
        'a[href^="#"]',
        "els => els.map(el => el.getAttribute('href'))",
    )
    assert hrefs, "Expected internal #anchor links on the page"
    for href in hrefs:
        assert href and len(href) > 1, f"Invalid hash anchor href: {href!r}"
        target_id = href[1:]
        target = home_page.locator(f"#{target_id}")
        expect(target).to_have_count(1)

    # Verify clicking each header nav link navigates to a visible target section
    for _, href in EXPECTED_NAV_ANCHORS:
        home_page.locator(f'#site-nav a[href="{href}"]').click()
        target = home_page.locator(href)
        expect(target).to_be_visible()
    diagnostics.assert_clean()


def test_mobile_menu_toggle_and_no_overflow_at_375px(
    page: Page,
    base_url: str,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    page.set_viewport_size({"width": 375, "height": 812})
    page.goto(base_url, wait_until="load")

    toggle = page.locator("button.nav-toggle")
    nav = page.locator("#site-nav")

    expect(toggle).to_be_visible()
    expect(toggle).to_have_attribute("aria-expanded", "false")
    expect(nav).to_be_hidden()
    diagnostics.assert_clean()
    _assert_no_horizontal_overflow(page)

    # Open mobile menu
    toggle.click()
    expect(toggle).to_have_attribute("aria-expanded", "true")
    expect(nav).to_be_visible()
    assert "open" in (nav.get_attribute("class") or "").split()
    _assert_no_horizontal_overflow(page)

    # Clicking a nav link closes the mobile menu
    nav.locator('a[href="#services"]').click()
    expect(toggle).to_have_attribute("aria-expanded", "false")
    expect(nav).to_be_hidden()
    diagnostics.assert_clean()

    # Clicking toggle opens and closes cleanly
    toggle.click()
    expect(toggle).to_have_attribute("aria-expanded", "true")
    expect(nav).to_be_visible()
    toggle.click()
    expect(toggle).to_have_attribute("aria-expanded", "false")
    expect(nav).to_be_hidden()
    diagnostics.assert_clean()
