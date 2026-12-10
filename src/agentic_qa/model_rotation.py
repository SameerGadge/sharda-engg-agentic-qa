from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Sequence

from agentic_qa.utils import atomic_write_text


ROTATION_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
DEFAULT_GEMINI_MODEL: str = ROTATION_MODELS[0]
ROTATION_SENTINELS = frozenset({"rotate", "auto"})

_FAILOVER_MARKERS = (
    "429",
    "503",
    "504",
    "resource_exhausted",
    "rate_limit",
    "ratelimit",
    "quota",
    "unavailable",
    "deadline_exceeded",
    "timed out",
    "overloaded",
)
_QUOTA_MARKERS = (
    "429",
    "resource_exhausted",
    "rate_limit",
    "ratelimit",
    "quota",
)
_RETRY_DELAY_FIELD_RE = re.compile(r"""['"]retryDelay['"]\s*:\s*['"](\d+(?:\.\d+)?)s['"]""")
_RETRY_IN_TEXT_RE = re.compile(
    r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s",
    flags=re.IGNORECASE,
)
_QUOTA_DIM_MODEL_RE = re.compile(r"""['"]model['"]\s*:\s*['"]([A-Za-z0-9._-]+)['"]""")

_rotation_lock = threading.Lock()
_rotation_cursor = 0
_cooldown_until: dict[str, float] = {}


def _cooldown_file_path() -> Path | None:
    """Return path to cross-process quota cooldown cache, or None when disabled."""
    explicit = os.environ.get("GEMINI_COOLDOWN_PATH")
    if explicit is not None:
        cleaned = explicit.strip()
        if not cleaned or cleaned.lower() in {"none", "off", "false", "0"}:
            return None
        return Path(cleaned)
    # Keep unit tests isolated from host cooldown state unless GEMINI_COOLDOWN_PATH is explicitly set.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return Path(tempfile.gettempdir()) / "sharda_qa_gemini_cooldown.json"


def _load_active_cooldowns_locked(now: float) -> dict[str, float]:
    merged: dict[str, float] = {m: ts for m, ts in _cooldown_until.items() if ts > now}
    path = _cooldown_file_path()
    if path is not None and path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if isinstance(raw, dict):
            for model, ts in raw.items():
                if isinstance(model, str) and isinstance(ts, (int, float)) and float(ts) > now:
                    merged[model] = max(merged.get(model, 0.0), float(ts))
    _cooldown_until.clear()
    _cooldown_until.update(merged)
    return dict(merged)


def _persist_cooldowns_locked(cooldowns: dict[str, float], now: float) -> None:
    path = _cooldown_file_path()
    if path is None:
        return
    active = {m: ts for m, ts in cooldowns.items() if ts > now}
    try:
        atomic_write_text(path, json.dumps(active, indent=2, sort_keys=True))
    except OSError:
        pass


def is_failover_error(exc: BaseException) -> bool:
    """Return True if *exc* is a rate-limit, quota, or transient backend error eligible for model failover."""
    combined = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in combined for marker in _FAILOVER_MARKERS)


def is_quota_rate_limit_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates a 429 / quota exhaustion error that should cool down the model."""
    combined = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in combined for marker in _QUOTA_MARKERS)


def parse_rate_limit_details(model_name: str, exc: BaseException) -> tuple[float, set[str]]:
    """Extract cooldown seconds and affected model names from a Gemini 429/quota error."""
    text = str(exc)
    delay_sec: float | None = None

    field_match = _RETRY_DELAY_FIELD_RE.search(text)
    if field_match:
        delay_sec = float(field_match.group(1))
    else:
        human_match = _RETRY_IN_TEXT_RE.search(text)
        if human_match:
            hours = int(human_match.group(1) or 0)
            minutes = int(human_match.group(2) or 0)
            seconds = float(human_match.group(3) or 0.0)
            delay_sec = hours * 3600.0 + minutes * 60.0 + seconds

    if delay_sec is None:
        lower = text.lower()
        if "perday" in lower or "per day" in lower:
            delay_sec = 3600.0
        else:
            delay_sec = 60.0

    # Clamp to [5s, 24h]
    delay_sec = max(5.0, min(delay_sec, 86400.0))

    affected: set[str] = {model_name}
    for dim_model in _QUOTA_DIM_MODEL_RE.findall(text):
        affected.add(dim_model)
    return delay_sec, affected


def mark_model_rate_limited(model_name: str, exc: BaseException) -> tuple[float, set[str]]:
    """Record a quota cooldown for *model_name* (and any shared quota-dimension model in *exc*)."""
    if not is_quota_rate_limit_error(exc):
        return 0.0, set()
    delay_sec, affected = parse_rate_limit_details(model_name, exc)
    now = time.time()
    until = now + delay_sec
    with _rotation_lock:
        active = _load_active_cooldowns_locked(now)
        for m in affected:
            active[m] = max(active.get(m, 0.0), until)
        _cooldown_until.clear()
        _cooldown_until.update(active)
        _persist_cooldowns_locked(active, now)
    return delay_sec, affected


def is_model_cooling_down(model_name: str) -> bool:
    """Return True if *model_name* is currently on quota cooldown."""
    now = time.time()
    with _rotation_lock:
        active = _load_active_cooldowns_locked(now)
        return active.get(model_name, 0.0) > now


def reset_model_rotation(*, clear_cooldowns: bool = True) -> None:
    """Reset the in-process round-robin rotation cursor (and optionally cooldown state)."""
    global _rotation_cursor
    with _rotation_lock:
        _rotation_cursor = 0
        if clear_cooldowns:
            _cooldown_until.clear()
            path = _cooldown_file_path()
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


def parse_model_pool(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse a model string or sequence into a deduplicated non-empty model pool.

    - ``None``, empty string, ``"rotate"``, or ``"auto"`` resolves to ``ROTATION_MODELS``.
    - A comma/newline/semicolon-separated string (e.g. ``"m1,m2,m3"``) resolves to that pool.
    - A single model name (e.g. ``"gemini-3.6-flash"``) resolves to a 1-element tuple ``(model,)``.
    """
    if spec is None:
        return ROTATION_MODELS

    if isinstance(spec, str):
        cleaned = spec.strip()
        if not cleaned or cleaned.lower() in ROTATION_SENTINELS:
            return ROTATION_MODELS
        raw_items = [part.strip() for part in re.split(r"[,;\n]+", cleaned) if part.strip()]
    else:
        raw_items = []
        for item in spec:
            for part in re.split(r"[,;\n]+", str(item)):
                part_clean = part.strip()
                if part_clean:
                    raw_items.append(part_clean)

    if not raw_items or any(item.lower() in ROTATION_SENTINELS for item in raw_items):
        return ROTATION_MODELS

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return tuple(deduped) or ROTATION_MODELS


def resolve_model_pool(model_name: str | Sequence[str] | None = None) -> tuple[str, ...]:
    """Resolve the active model pool from an explicit override, ``GEMINI_MODEL`` env var, or default rotation."""
    if model_name is not None:
        if isinstance(model_name, str):
            stripped = model_name.strip()
            if stripped:
                if stripped.lower() in ROTATION_SENTINELS:
                    env_spec = (os.environ.get("GEMINI_MODEL") or "").strip()
                    env_pool = parse_model_pool(env_spec) if env_spec else ()
                    # Explicit "rotate"/"auto" must never stay pinned to a single env model.
                    return env_pool if len(env_pool) > 1 else ROTATION_MODELS
                return parse_model_pool(stripped)
        else:
            pool = parse_model_pool(model_name)
            if pool:
                return pool

    env_spec = (os.environ.get("GEMINI_MODEL") or "").strip()
    if env_spec:
        return parse_model_pool(env_spec)
    return ROTATION_MODELS


def select_rotated_model(
    model_name: str | Sequence[str] | None = None,
    *,
    fallback_order: bool = False,
) -> str | tuple[str, ...]:
    """Select the next healthy model in round-robin order from the resolved pool.

    Models currently on quota cooldown are deprioritized behind healthy models.
    When ``fallback_order=True``, returns the full pool ordered so healthy models come first
    starting at the round-robin slot, followed by any cooling-down models ordered by soonest expiry.
    """
    global _rotation_cursor
    pool = resolve_model_pool(model_name)
    if len(pool) == 1:
        return pool if fallback_order else pool[0]

    now = time.time()
    with _rotation_lock:
        active_cooldowns = _load_active_cooldowns_locked(now)
        available = tuple(m for m in pool if active_cooldowns.get(m, 0.0) <= now)
        cooling = tuple(
            sorted(
                (m for m in pool if active_cooldowns.get(m, 0.0) > now),
                key=lambda m: active_cooldowns.get(m, 0.0),
            )
        )
        if available:
            idx = _rotation_cursor % len(available)
            _rotation_cursor += 1
            ordered = available[idx:] + available[:idx] + cooling
        else:
            idx = _rotation_cursor % len(cooling)
            _rotation_cursor += 1
            ordered = cooling[idx:] + cooling[:idx]

    if fallback_order:
        return ordered
    return ordered[0]


def next_model(model_name: str | Sequence[str] | None = None) -> str:
    """Return the next single model name from the resolved model pool."""
    chosen = select_rotated_model(model_name, fallback_order=False)
    if not isinstance(chosen, str):
        raise RuntimeError(f"Expected single model name, got {type(chosen).__name__}")
    return chosen


def next_model_order(model_name: str | Sequence[str] | None = None) -> tuple[str, ...]:
    """Return all models in the resolved pool starting from the next round-robin slot."""
    order = select_rotated_model(model_name, fallback_order=True)
    if not isinstance(order, tuple):
        raise RuntimeError(f"Expected model tuple, got {type(order).__name__}")
    return order
