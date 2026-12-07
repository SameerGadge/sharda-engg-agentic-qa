from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from agentic_qa.models import (
    FormFieldInfo,
    FormInfo,
    LinkInfo,
    MediaInfo,
    PageInventory,
    QAState,
    ViewportMetrics,
)
from agentic_qa.utils import is_first_party_url


def _record_console_error(msg, base_url: str, sink: list[str]) -> None:
    if msg.type != "error":
        return
    loc_url = (msg.location or {}).get("url", "")
    if loc_url and not is_first_party_url(loc_url, base_url):
        return
    if not loc_url and any(
        host in msg.text for host in ("google.com", "gstatic.com", "googleapis.com", "cloudflare")
    ):
        return
    sink.append(msg.text)


def _collect_viewport_metrics(page: Page, width: int, height: int) -> ViewportMetrics:
    page.set_viewport_size({"width": width, "height": height})
    metrics = page.evaluate(
        """() => ({
            scrollWidth: document.documentElement.scrollWidth,
            clientWidth: document.documentElement.clientWidth
        })"""
    )
    return ViewportMetrics(
        width=width,
        height=height,
        scroll_width=metrics["scrollWidth"],
        client_width=metrics["clientWidth"],
        has_horizontal_overflow=metrics["scrollWidth"] > metrics["clientWidth"],
    )


def explore_site(
    base_url: str,
    headed: bool = False,
    slow_mo: int = 0,
) -> PageInventory:
    """Deterministically inspect *base_url* with Playwright and return PageInventory."""
    console_errors: list[str] = []
    http_errors: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed, slow_mo=slow_mo)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on(
                "console",
                lambda msg: _record_console_error(msg, base_url, console_errors),
            )
            page.on(
                "response",
                lambda resp: (
                    http_errors.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400 and is_first_party_url(resp.url, base_url)
                    else None
                ),
            )

            page.goto(base_url, wait_until="load")

            # Scroll through page so lazy-loaded gallery images initialize
            page.evaluate(
                """() => {
                    for (const img of document.querySelectorAll('img')) {
                        img.scrollIntoView();
                    }
                    window.scrollTo(0, 0);
                }"""
            )
            page.wait_for_timeout(300)

            dom = page.evaluate(
                """() => {
                    const metaDesc = document.querySelector('head meta[name="description"]');
                    const canonical = document.querySelector('head link[rel="canonical"]');
                    const headings = Array.from(document.querySelectorAll('h1, h2, h3'))
                        .map(el => el.innerText.trim()).filter(Boolean);

                    const toLinkInfo = (el) => ({
                        text: (el.innerText || el.getAttribute('aria-label') || '').trim(),
                        href: el.getAttribute('href') || '',
                        target: el.getAttribute('target'),
                        rel: el.getAttribute('rel'),
                    });

                    const navLinks = Array.from(document.querySelectorAll('#site-nav a')).map(toLinkInfo);
                    const hashAnchors = Array.from(document.querySelectorAll('a[href^="#"]'))
                        .map(el => el.getAttribute('href') || '');
                    const unresolvedHashAnchors = hashAnchors.filter(href => {
                        const id = href.slice(1);
                        return !id || !document.getElementById(id);
                    });

                    const telLinks = Array.from(document.querySelectorAll('a[href^="tel:"]')).map(toLinkInfo);
                    const waLinks = Array.from(document.querySelectorAll('a[href*="wa.me"]')).map(toLinkInfo);

                    const forms = Array.from(document.querySelectorAll('form')).map(form => {
                        const fields = Array.from(form.querySelectorAll('input, select, textarea')).map(f => ({
                            tag: f.tagName.toLowerCase(),
                            name: f.getAttribute('name'),
                            field_type: f.getAttribute('type'),
                            required: f.hasAttribute('required'),
                            options: f.tagName.toLowerCase() === 'select'
                                ? Array.from(f.querySelectorAll('option')).map(o => o.textContent.trim())
                                : [],
                        }));
                        const errEl = form.querySelector('.form-error, [role="alert"]');
                        const btn = form.querySelector('button[type="submit"], input[type="submit"]');
                        return {
                            form_id: form.getAttribute('id'),
                            novalidate: form.hasAttribute('novalidate'),
                            fields,
                            error_element_id: errEl ? errEl.getAttribute('id') : null,
                            submit_text: btn ? (btn.innerText || btn.value || '').trim() : null,
                        };
                    });

                    const imgs = Array.from(document.querySelectorAll('img')).map(img => ({
                        kind: 'img',
                        src: img.getAttribute('src'),
                        poster: null,
                        alt: img.getAttribute('alt'),
                        loaded: img.complete && img.naturalWidth > 0,
                    }));
                    const videos = Array.from(document.querySelectorAll('video')).map(vid => ({
                        kind: 'video',
                        src: vid.getAttribute('src'),
                        poster: vid.getAttribute('poster'),
                        alt: null,
                        loaded: null,
                    }));

                    const iframeTitles = Array.from(document.querySelectorAll('iframe'))
                        .map(f => f.getAttribute('title') || f.getAttribute('src') || 'iframe');

                    return {
                        title: document.title,
                        meta_description: metaDesc ? metaDesc.getAttribute('content') : null,
                        canonical_url: canonical ? canonical.getAttribute('href') : null,
                        headings,
                        nav_links: navLinks,
                        hash_anchors: Array.from(new Set(hashAnchors)),
                        unresolved_hash_anchors: unresolvedHashAnchors,
                        tel_links: telLinks,
                        wa_links: waLinks,
                        forms,
                        media: imgs.concat(videos),
                        iframe_titles: iframeTitles,
                    };
                }"""
            )

            desktop_metrics = _collect_viewport_metrics(page, 1280, 800)
            mobile_metrics = _collect_viewport_metrics(page, 375, 812)
        finally:
            browser.close()

    return PageInventory(
        url=base_url,
        title=dom["title"],
        meta_description=dom["meta_description"],
        canonical_url=dom["canonical_url"],
        headings=dom["headings"],
        nav_links=[LinkInfo(**x) for x in dom["nav_links"]],
        hash_anchors=dom["hash_anchors"],
        unresolved_hash_anchors=dom["unresolved_hash_anchors"],
        tel_links=[LinkInfo(**x) for x in dom["tel_links"]],
        wa_links=[LinkInfo(**x) for x in dom["wa_links"]],
        forms=[
            FormInfo(
                form_id=f["form_id"],
                novalidate=f["novalidate"],
                fields=[FormFieldInfo(**fld) for fld in f["fields"]],
                error_element_id=f["error_element_id"],
                submit_text=f["submit_text"],
            )
            for f in dom["forms"]
        ],
        media=[MediaInfo(**m) for m in dom["media"]],
        iframe_titles=dom["iframe_titles"],
        desktop_metrics=desktop_metrics,
        mobile_metrics=mobile_metrics,
        first_party_console_errors=console_errors,
        first_party_http_errors=http_errors,
    )


def explorer_node(state: QAState) -> QAState:
    """LangGraph Explorer node: inspects target URL and writes inventory.json."""
    inventory = explore_site(
        state["base_url"],
        headed=bool(state.get("headed", False)),
        slow_mo=int(state.get("slow_mo") or 0),
    )
    out_dir = Path(state["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    inventory_dict = inventory.model_dump()
    (out_dir / "inventory.json").write_text(
        json.dumps(inventory_dict, indent=2), encoding="utf-8"
    )
    return {"inventory": inventory_dict}
