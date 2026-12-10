from __future__ import annotations

import logging
import os
import threading
from typing import Any

from dotenv import load_dotenv
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI

from agentic_qa.model_rotation import (
    DEFAULT_GEMINI_MODEL,
    ROTATION_MODELS,
    get_model_cooldown_expiry,
    is_failover_error,
    is_model_cooling_down,
    mark_model_rate_limited,
    next_model_order,
)

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "ROTATION_MODELS",
    "build_gemini_llm",
    "get_gemini_api_key",
]

logger = logging.getLogger(__name__)


def get_gemini_api_key() -> str:
    """Load and return GEMINI_API_KEY (or GOOGLE_API_KEY) from env / .env."""
    load_dotenv()
    api_key = (
        (os.environ.get("GEMINI_API_KEY") or "").strip()
        or (os.environ.get("GOOGLE_API_KEY") or "").strip()
    )
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "Set it in your environment or .env file (see .env.example) using a free "
            "Google AI Studio key."
        )
    return api_key


def _create_chat_model(
    *,
    model: str,
    api_key: str,
    temperature: float | None,
    max_retries: int,
) -> ChatGoogleGenerativeAI:
    kwargs: dict[str, object] = {
        "model": model,
        "google_api_key": api_key,
        "timeout": 90,
        "max_retries": max_retries,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


class _RotatingFallbackLLM(Runnable[Any, Any]):
    """Runnable wrapper around ChatGoogleGenerativeAI with automatic 429/503 failover."""

    def __init__(
        self,
        *,
        primary_model: str,
        primary_runnable: Any,
        fallback_models: tuple[str, ...],
        api_key: str,
        temperature: float | None = None,
        structured_schema: Any = None,
        structured_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._active_model = primary_model
        self._active_runnable = primary_runnable
        self._model_pool: tuple[str, ...] = (
            primary_model,
            *(m for m in fallback_models if m != primary_model),
        )
        self._api_key = api_key
        self._temperature = temperature
        self._structured_schema = structured_schema
        self._structured_kwargs = dict(structured_kwargs or {})

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _RotatingFallbackLLM:
        with self._lock:
            active_model = self._active_model
            active_runnable = self._active_runnable
        return _RotatingFallbackLLM(
            primary_model=active_model,
            primary_runnable=active_runnable.with_structured_output(schema, **kwargs),
            fallback_models=tuple(m for m in self._model_pool if m != active_model),
            api_key=self._api_key,
            temperature=self._temperature,
            structured_schema=schema,
            structured_kwargs=kwargs,
        )

    def _build_runnable(self, model: str) -> Any:
        chat = _create_chat_model(
            model=model,
            api_key=self._api_key,
            temperature=self._temperature,
            max_retries=1,
        )
        if self._structured_schema is not None:
            return chat.with_structured_output(self._structured_schema, **self._structured_kwargs)
        return chat

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        with self._lock:
            active_model = self._active_model
            active_runnable = self._active_runnable
            pool = self._model_pool

        raw_candidates: list[tuple[str, Any | None]] = [(active_model, active_runnable)]
        for fb in pool:
            if fb != active_model:
                raw_candidates.append((fb, None))

        # Partition so healthy models run first and cooling models stay at the tail
        # sorted by soonest expiry as last-resort fallbacks if every healthy model fails.
        healthy_candidates: list[tuple[str, Any | None]] = []
        cooling_candidates: list[tuple[float, int, str, Any | None]] = []
        for pos, (m_name, prebuilt_runnable) in enumerate(raw_candidates):
            expiry = get_model_cooldown_expiry(m_name)
            if expiry > 0.0:
                cooling_candidates.append((expiry, pos, m_name, prebuilt_runnable))
            else:
                healthy_candidates.append((m_name, prebuilt_runnable))
        cooling_candidates.sort(key=lambda item: (item[0], item[1]))
        candidates: list[tuple[str, Any | None]] = healthy_candidates + [
            (m_name, prebuilt_runnable) for _, _, m_name, prebuilt_runnable in cooling_candidates
        ]

        tried: set[str] = set()
        skipped_same_bucket: set[str] = set()
        last_exc: Exception | None = None

        for idx, (model_name, prebuilt) in enumerate(candidates):
            if model_name in tried:
                continue
            if idx > 0 and model_name in skipped_same_bucket:
                continue
            if is_model_cooling_down(model_name):
                # Skip cooling-down models (including active model) whenever a healthy fallback exists ahead.
                remaining = [
                    m for m, _ in candidates[idx + 1 :] if m not in tried and m not in skipped_same_bucket
                ]
                if any(not is_model_cooling_down(m) for m in remaining):
                    continue

            tried.add(model_name)
            runnable = prebuilt if prebuilt is not None else self._build_runnable(model_name)
            try:
                if config is not None:
                    result = runnable.invoke(input, config=config, **kwargs)
                else:
                    result = runnable.invoke(input, **kwargs)
                with self._lock:
                    if model_name != self._active_model:
                        self._active_model = model_name
                        self._active_runnable = runnable
                return result
            except Exception as exc:
                last_exc = exc
                if not is_failover_error(exc):
                    raise
                delay_sec, affected = mark_model_rate_limited(model_name, exc)
                skipped_same_bucket.update(affected)
                next_healthy = next(
                    (
                        m
                        for m, _ in candidates[idx + 1 :]
                        if m not in tried and m not in skipped_same_bucket and not is_model_cooling_down(m)
                    ),
                    None,
                )
                if next_healthy is None:
                    next_healthy = next(
                        (
                            m
                            for m, _ in candidates[idx + 1 :]
                            if m not in tried and m not in skipped_same_bucket
                        ),
                        None,
                    )
                if next_healthy is not None:
                    cooldown_note = f" (cooldown ~{int(delay_sec)}s)" if delay_sec > 0 else ""
                    logger.warning(
                        "[llm] Model '%s' failed with rate-limit/transient error%s; failing over to '%s'.",
                        model_name,
                        cooldown_note,
                        next_healthy,
                    )
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini models available for invocation.")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._active_runnable, name)


def build_gemini_llm(
    model_name: str | None = None,
    temperature: float | None = None,
) -> Any:
    """Create a Gemini LLM configured with round-robin rotation and automatic 429/503 failover."""
    api_key = get_gemini_api_key()
    model_order = next_model_order(model_name)
    primary_model = model_order[0]
    has_fallbacks = len(model_order) > 1
    primary_llm = _create_chat_model(
        model=primary_model,
        api_key=api_key,
        temperature=temperature,
        max_retries=1 if has_fallbacks else 4,
    )
    if not has_fallbacks:
        return primary_llm
    return _RotatingFallbackLLM(
        primary_model=primary_model,
        primary_runnable=primary_llm,
        fallback_models=model_order[1:],
        api_key=api_key,
        temperature=temperature,
    )
