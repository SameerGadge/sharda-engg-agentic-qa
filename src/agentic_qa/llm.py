from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from agentic_qa.model_rotation import DEFAULT_GEMINI_MODEL, ROTATION_MODELS, next_model


def get_gemini_api_key() -> str:
    """Load and return GEMINI_API_KEY (or GOOGLE_API_KEY) from env / .env."""
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key.strip():
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "Set it in your environment or .env file (see .env.example) using a free "
            "Google AI Studio key."
        )
    return api_key.strip()


def build_gemini_llm(
    model_name: str | None = None,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a ChatGoogleGenerativeAI instance configured with model rotation support."""
    api_key = get_gemini_api_key()
    chosen_model = next_model(model_name)
    kwargs: dict[str, object] = {
        "model": chosen_model,
        "google_api_key": api_key,
        "timeout": 90,
        "max_retries": 4,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)
