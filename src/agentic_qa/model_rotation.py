from __future__ import annotations

import os
import re
import threading
from typing import Sequence


ROTATION_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
DEFAULT_GEMINI_MODEL: str = ROTATION_MODELS[0]
ROTATION_SENTINELS = frozenset({"rotate", "auto"})

_rotation_lock = threading.Lock()
_rotation_cursor = 0


def reset_model_rotation() -> None:
    """Reset the in-process round-robin rotation cursor (useful for deterministic tests)."""
    global _rotation_cursor
    with _rotation_lock:
        _rotation_cursor = 0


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
            if stripped and stripped.lower() not in ROTATION_SENTINELS:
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
    """Select the next model in round-robin order from the resolved pool.

    When ``fallback_order=True``, returns the full pool rotated so the selected model
    comes first (allowing callers to fail over sequentially to the remaining models).
    """
    global _rotation_cursor
    pool = resolve_model_pool(model_name)
    if len(pool) == 1:
        return pool if fallback_order else pool[0]

    with _rotation_lock:
        idx = _rotation_cursor % len(pool)
        _rotation_cursor += 1

    if fallback_order:
        return pool[idx:] + pool[:idx]
    return pool[idx]


def next_model(model_name: str | Sequence[str] | None = None) -> str:
    """Return the next single model name from the resolved model pool."""
    chosen = select_rotated_model(model_name, fallback_order=False)
    assert isinstance(chosen, str)
    return chosen


def next_model_order(model_name: str | Sequence[str] | None = None) -> tuple[str, ...]:
    """Return all models in the resolved pool starting from the next round-robin slot."""
    order = select_rotated_model(model_name, fallback_order=True)
    assert isinstance(order, tuple)
    return order
