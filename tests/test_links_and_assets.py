from __future__ import annotations

from urllib.parse import urljoin

from playwright.sync_api import Page, expect

from tests.conftest import FirstPartyDiagnostics, is_first_party_url


EXPECTED_TEL_HREF = "tel:+918975595466"
EXPECTED_WA_HREF = "https://wa.me/918975590977"


def test_tel_and_whatsapp_links_are_correct(
    home_page: Page,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    tel_links = home_page.locator('a[href^="tel:"]')
    tel_count = tel_links.count()
    assert tel_count >= 2, f"Expected at least 2 tel: links, found {tel_count}"
    for i in range(tel_count):
        assert tel_links.nth(i).get_attribute("href") == EXPECTED_TEL_HREF

    wa_links = home_page.locator('a[href*="wa.me"]')
    wa_count = wa_links.count()
    assert wa_count >= 2, f"Expected at least 2 wa.me links, found {wa_count}"
    for i in range(wa_count):
        link = wa_links.nth(i)
        assert link.get_attribute("href") == EXPECTED_WA_HREF
        assert link.get_attribute("target") == "_blank"
        rel_tokens = (link.get_attribute("rel") or "").split()
        assert "noopener" in rel_tokens
    diagnostics.assert_clean()


def test_first_party_assets_and_zero_first_party_errors(
    home_page: Page,
    base_url: str,
    diagnostics: FirstPartyDiagnostics,
) -> None:
    # Scroll each image into view to trigger loading="lazy" images, then verify naturalWidth
    images = home_page.locator("img")
    img_count = images.count()
    assert img_count >= 6, f"Expected at least 6 images, found {img_count}"

    for i in range(img_count):
        img = images.nth(i)
        img.scroll_into_view_if_needed()
        src = img.get_attribute("src")
        assert src, f"Image at index {i} is missing src"
        resolved = urljoin(home_page.url, src)
        assert is_first_party_url(resolved, base_url), f"Unexpected non-first-party image: {resolved}"

        expect(img).to_have_js_property("complete", True)
        natural_width = img.evaluate("el => el.naturalWidth")
        assert natural_width > 0, f"Image failed to load (naturalWidth=0): {resolved}"

    # Verify video src and poster attribute resolve to valid first-party resources
    videos = home_page.locator("video")
    video_count = videos.count()
    assert video_count >= 1, "Expected at least 1 gallery video"

    for i in range(video_count):
        video = videos.nth(i)
        video.scroll_into_view_if_needed()

        video_src = video.get_attribute("src")
        assert video_src, f"Video at index {i} is missing src"
        resolved_video = urljoin(home_page.url, video_src)
        assert is_first_party_url(resolved_video, base_url)
        video_resp = home_page.request.fetch(resolved_video, method="HEAD")
        assert video_resp.status == 200, f"Video HEAD failed ({video_resp.status}): {resolved_video}"
        assert "video/" in video_resp.headers.get("content-type", "")

        poster = video.get_attribute("poster")
        assert poster, f"Video at index {i} is missing poster"
        resolved_poster = urljoin(home_page.url, poster)
        assert is_first_party_url(resolved_poster, base_url)
        poster_resp = home_page.request.get(resolved_poster)
        assert poster_resp.status == 200, f"Poster GET failed ({poster_resp.status}): {resolved_poster}"
        assert "image/" in poster_resp.headers.get("content-type", "")

    diagnostics.assert_clean()
