from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from typing import Any, Iterator

from dotenv import load_dotenv
from langchain_core.callbacks import UsageMetadataCallbackHandler


# Reference pay-as-you-go Flash-Lite equivalent pricing ($/1M tokens) for reporting;
# actual spend on Google AI Studio free tier is $0.00.
INPUT_USD_PER_1M = 0.10
OUTPUT_USD_PER_1M = 0.40


@dataclass
class TokenSummary:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_paid_equivalent_usd: float = 0.0
    actual_free_tier_usd: float = 0.0
    by_model: dict[str, dict[str, int]] = field(default_factory=dict)


def summarize_usage(handler: UsageMetadataCallbackHandler) -> TokenSummary:
    """Aggregate token counts and estimated equivalent cost from a UsageMetadataCallbackHandler."""
    in_tok = out_tok = tot_tok = 0
    by_model: dict[str, dict[str, int]] = {}
    for model_name, counts in handler.usage_metadata.items():
        mi = int(counts.get("input_tokens", 0))
        mo = int(counts.get("output_tokens", 0))
        mt = int(counts.get("total_tokens", mi + mo))
        in_tok += mi
        out_tok += mo
        tot_tok += mt
        by_model[model_name] = {
            "input_tokens": mi,
            "output_tokens": mo,
            "total_tokens": mt,
        }
    est_usd = round(
        (in_tok / 1_000_000) * INPUT_USD_PER_1M + (out_tok / 1_000_000) * OUTPUT_USD_PER_1M,
        6,
    )
    return TokenSummary(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        estimated_paid_equivalent_usd=est_usd,
        actual_free_tier_usd=0.0,
        by_model=by_model,
    )


def langfuse_configured() -> bool:
    load_dotenv()
    return bool(
        os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    )


@contextmanager
def langfuse_trace_scope(name: str, metadata: dict[str, Any] | None = None) -> Iterator[tuple[Any, Any]]:
    """Open a Langfuse observation span and yield (client, CallbackHandler) when configured."""
    if not langfuse_configured():
        yield None, None
        return

    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    client = Langfuse()
    with client.start_as_current_observation(
        as_type="span",
        name=name,
        metadata=metadata or {},
    ):
        handler = CallbackHandler()
        try:
            yield client, handler
        finally:
            client.flush()
