from __future__ import annotations

from urllib.parse import parse_qs, quote, urlparse

import pytest
from playwright.sync_api import Page, expect


WHATSAPP_NUMBER = "918975590977"


def _stub_window_open(page: Page) -> None:
    page.add_init_script(
        """
        window.__openedWindows = [];
        window.open = function(url, target, features) {
            window.__openedWindows.push({ url, target, features });
            return null;
        };
        """
    )


def _get_opened_windows(page: Page) -> list[dict[str, str | None]]:
    windows = page.evaluate("() => window.__openedWindows")
    assert isinstance(windows, list), "window.open stub was not installed"
    return windows


@pytest.mark.parametrize(
    ("name", "phone"),
    [
        ("", ""),
        ("Ravi Kumar", ""),
        ("", "9876543210"),
        ("   ", "9876543210"),
        ("Ravi Kumar", " \t\n "),
        ("   ", "   "),
    ],
)
def test_enquiry_form_rejects_empty_and_whitespace_inputs(
    page: Page,
    base_url: str,
    name: str,
    phone: str,
) -> None:
    _stub_window_open(page)
    page.goto(base_url, wait_until="load")

    form = page.locator("#enquiry-form")
    err = page.locator("#form-error")
    expect(err).to_be_hidden()

    form.locator('input[name="name"]').fill(name)
    form.locator('input[name="phone"]').fill(phone)
    form.locator('button[type="submit"]').click()

    expect(err).to_be_visible()
    expect(err).to_have_attribute("role", "alert")
    expect(err).to_have_text("Please enter your name and phone number.")
    assert _get_opened_windows(page) == []


@pytest.mark.parametrize(
    ("raw_name", "raw_phone", "work_type", "service", "details", "expected_details"),
    [
        (
            "  Amit Sharma  ",
            " 9876543210 ",
            "Cash and carry job",
            "Lathe work",
            "20 MS shafts, 25mm dia",
            "20 MS shafts, 25mm dia",
        ),
        (
            "Priya Verma",
            "9823012345",
            "Project work",
            "Not sure",
            "",
            "-",
        ),
    ],
)
def test_enquiry_form_builds_exact_whatsapp_url_and_message(
    page: Page,
    base_url: str,
    raw_name: str,
    raw_phone: str,
    work_type: str,
    service: str,
    details: str,
    expected_details: str,
) -> None:
    _stub_window_open(page)
    page.goto(base_url, wait_until="load")

    form = page.locator("#enquiry-form")
    err = page.locator("#form-error")

    # Trigger validation error first to verify valid submit clears it
    form.locator('button[type="submit"]').click()
    expect(err).to_be_visible()

    form.locator('input[name="name"]').fill(raw_name)
    form.locator('input[name="phone"]').fill(raw_phone)
    form.locator('select[name="type"]').select_option(label=work_type)
    form.locator('select[name="service"]').select_option(label=service)
    form.locator('textarea[name="details"]').fill(details)
    form.locator('button[type="submit"]').click()

    expect(err).to_be_hidden()

    opened = _get_opened_windows(page)
    assert len(opened) == 1, f"Expected 1 window.open call, got {opened}"

    call = opened[0]
    assert call["target"] == "_blank"
    assert call["features"] == "noopener"

    expected_msg = (
        "Enquiry from website\n"
        f"Name: {raw_name.strip()}\n"
        f"Phone: {raw_phone.strip()}\n"
        f"Work type: {work_type}\n"
        f"Process: {service}\n"
        f"Details: {expected_details}"
    )
    expected_url = (
        f"https://wa.me/{WHATSAPP_NUMBER}?text="
        + quote(expected_msg, safe="-_.!~*'()")
    )
    assert call["url"] == expected_url

    parsed = urlparse(call["url"])
    assert parsed.scheme == "https"
    assert parsed.netloc == "wa.me"
    assert parsed.path == f"/{WHATSAPP_NUMBER}"
    assert parse_qs(parsed.query, strict_parsing=True) == {"text": [expected_msg]}
