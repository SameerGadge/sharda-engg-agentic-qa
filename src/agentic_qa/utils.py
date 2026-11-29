from __future__ import annotations

from urllib.parse import urlparse


def is_first_party_url(url: str, base_url: str) -> bool:
    """Return True if *url* belongs to the same hostname as *base_url*."""
    if not url:
        return False
    parsed = urlparse(url)
    base_parsed = urlparse(base_url)
    if parsed.scheme in {"data", "blob", "about"}:
        return False
    return parsed.hostname == base_parsed.hostname
