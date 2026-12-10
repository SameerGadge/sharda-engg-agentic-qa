from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import parse_qs, quote, urlparse

import pytest
from playwright.sync_api import Page, expect

if TYPE_CHECKING:
    from tests.conftest import FirstPartyDiagnostics


WHATSAPP_NUMBER = "918975590977"
ERR_MISSING_NAME = "Please enter your name."
ERR_INVALID_NAME = "Please enter a valid name using letters only, for example Ramesh Patil."
ERR_MISSING_PHONE = "Please enter your phone number."
ERR_INVALID_PHONE = (
    "Please enter a valid 10-digit Indian mobile number, for example 98765 43210."
)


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
    ("name", "phone", "expected_error", "invalid_field"),
    [
        ("", "", ERR_MISSING_NAME, "name"),
        ("", "9876543210", ERR_MISSING_NAME, "name"),
        ("   ", "9876543210", ERR_MISSING_NAME, "name"),
        ("   ", "   ", ERR_MISSING_NAME, "name"),
        ("Ravi Kumar", "", ERR_MISSING_PHONE, "phone"),
        ("Ravi Kumar", " \t\n ", ERR_MISSING_PHONE, "phone"),
    ],
)
def test_enquiry_form_rejects_empty_and_whitespace_inputs(
    page: Page,
    base_url: str,
    diagnostics: FirstPartyDiagnostics,
    name: str,
    phone: str,
    expected_error: str,
    invalid_field: str,
) -> None:
    _stub_window_open(page)
    page.goto(base_url, wait_until="load")

    form = page.locator("#enquiry-form")
    err = page.locator("#form-error")
    name_input = form.locator('input[name="name"]')
    phone_input = form.locator('input[name="phone"]')
    expect(err).to_be_hidden()

    name_input.fill(name)
    phone_input.fill(phone)
    form.locator('button[type="submit"]').click()

    expect(err).to_be_visible()
    expect(err).to_have_attribute("role", "alert")
    expect(err).to_have_text(expected_error)

    if invalid_field == "name":
        expect(name_input).to_have_attribute("aria-invalid", "true")
        expect(phone_input).to_have_attribute("aria-invalid", "false")
        expect(name_input).to_be_focused()
    else:
        expect(name_input).to_have_attribute("aria-invalid", "false")
        expect(phone_input).to_have_attribute("aria-invalid", "true")
        expect(phone_input).to_be_focused()

    assert _get_opened_windows(page) == []
    diagnostics.assert_clean()


def test_enquiry_form_rejects_invalid_names_and_indian_phones(
    page: Page,
    base_url: str,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    _stub_window_open(page)
    page.goto(base_url, wait_until="load")

    form = page.locator("#enquiry-form")
    err = page.locator("#form-error")
    name_input = form.locator('input[name="name"]')
    phone_input = form.locator('input[name="phone"]')
    submit_btn = form.locator('button[type="submit"]')

    for bad_name in ("A", "Ramesh123", "Ramesh@Patil", "..Ramesh"):
        name_input.fill(bad_name)
        phone_input.fill("9876543210")
        submit_btn.click()

        expect(err).to_be_visible()
        expect(err).to_have_text(ERR_INVALID_NAME)
        expect(name_input).to_have_attribute("aria-invalid", "true")
        expect(phone_input).to_have_attribute("aria-invalid", "false")
        expect(name_input).to_be_focused()

    for bad_phone in ("987654321", "5876543210", "+1 9876543210", "98765abc10"):
        name_input.fill("Ramesh Patil")
        phone_input.fill(bad_phone)
        submit_btn.click()

        expect(err).to_be_visible()
        expect(err).to_have_text(ERR_INVALID_PHONE)
        expect(name_input).to_have_attribute("aria-invalid", "false")
        expect(phone_input).to_have_attribute("aria-invalid", "true")
        expect(phone_input).to_be_focused()

    assert _get_opened_windows(page) == []
    diagnostics.assert_clean()


def test_enquiry_form_accessibility_attributes_and_error_recovery(
    page: Page,
    base_url: str,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    _stub_window_open(page)
    page.goto(base_url, wait_until="load")

    form = page.locator("#enquiry-form")
    err = page.locator("#form-error")
    name_input = form.locator('input[name="name"]')
    phone_input = form.locator('input[name="phone"]')
    submit_btn = form.locator('button[type="submit"]')

    expect(name_input).to_have_attribute("maxlength", "60")
    expect(name_input).to_have_attribute("aria-describedby", "form-error")
    expect(phone_input).to_have_attribute("maxlength", "20")
    expect(phone_input).to_have_attribute("placeholder", "98765 43210")
    expect(phone_input).to_have_attribute("aria-describedby", "form-error")
    expect(form.get_by_label("Phone (mobile)")).to_have_attribute("name", "phone")

    # 1. Both empty -> name error takes precedence
    submit_btn.click()
    expect(err).to_have_text(ERR_MISSING_NAME)
    expect(name_input).to_have_attribute("aria-invalid", "true")
    expect(name_input).to_have_css("border-color", "rgb(180, 35, 24)")
    expect(phone_input).to_have_attribute("aria-invalid", "false")

    # 2. Fix name while phone is invalid -> phone becomes invalid
    name_input.fill("Ramesh Patil")
    phone_input.fill("12345")
    submit_btn.click()
    expect(err).to_have_text(ERR_INVALID_PHONE)
    expect(name_input).to_have_attribute("aria-invalid", "false")
    expect(phone_input).to_have_attribute("aria-invalid", "true")
    expect(phone_input).to_have_css("border-color", "rgb(180, 35, 24)")

    # 3. Fix phone -> error clears and WhatsApp opens once
    phone_input.fill("9876543210")
    submit_btn.click()
    expect(err).to_be_hidden()
    expect(name_input).to_have_attribute("aria-invalid", "false")
    expect(phone_input).to_have_attribute("aria-invalid", "false")
    assert len(_get_opened_windows(page)) == 1
    diagnostics.assert_clean()


@pytest.mark.parametrize(
    ("raw_name", "expected_name", "raw_phone", "expected_phone", "work_type", "service", "details", "expected_details"),
    [
        (
            "  Amit   Sharma  ",
            "Amit Sharma",
            " 9876543210 ",
            "+91 98765 43210",
            "Cash and carry job",
            "Lathe work",
            "20 MS shafts, 25mm dia",
            "20 MS shafts, 25mm dia",
        ),
        (
            "Priya Verma",
            "Priya Verma",
            "098230-12345",
            "+91 98230 12345",
            "Project work",
            "Not sure",
            "",
            "-",
        ),
        (
            "रमेश पाटील",
            "रमेश पाटील",
            "91(60000)00000",
            "+91 60000 00000",
            "Cash and carry job",
            "Milling",
            "Keyway slot",
            "Keyway slot",
        ),
    ],
)
def test_enquiry_form_builds_exact_whatsapp_url_and_message(
    page: Page,
    base_url: str,
    diagnostics: FirstPartyDiagnostics,
    raw_name: str,
    expected_name: str,
    raw_phone: str,
    expected_phone: str,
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
        f"Name: {expected_name}\n"
        f"Phone: {expected_phone}\n"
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
    diagnostics.assert_clean()
