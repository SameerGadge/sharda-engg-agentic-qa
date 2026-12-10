"""LangGraph nodes for Phase 2A and Phase 2B QA pipelines (lazy-loaded)."""

from __future__ import annotations

import importlib
from typing import Any

_NODE_EXPORTS: dict[str, tuple[str, str]] = {
    "a11y_node": ("agentic_qa.nodes.a11y", "a11y_node"),
    "executor_node": ("agentic_qa.nodes.executor", "executor_node"),
    "explorer_node": ("agentic_qa.nodes.explorer", "explorer_node"),
    "healer_node": ("agentic_qa.nodes.healer", "healer_node"),
    "personas_node": ("agentic_qa.nodes.personas", "personas_node"),
    "planner_node": ("agentic_qa.nodes.planner", "planner_node"),
    "reporter_node": ("agentic_qa.nodes.reporter", "reporter_node"),
    "triager_node": ("agentic_qa.nodes.triager", "triager_node"),
    "visual_reviewer_node": ("agentic_qa.nodes.visual_reviewer", "visual_reviewer_node"),
    "writer_node": ("agentic_qa.nodes.writer", "writer_node"),
}

__all__ = list(_NODE_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _NODE_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
