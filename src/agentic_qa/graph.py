from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agentic_qa.models import QAState
from agentic_qa.nodes import (
    executor_node,
    explorer_node,
    planner_node,
    reporter_node,
    triager_node,
    writer_node,
)


def build_phase2a_graph():
    """Compile the Phase 2A LangGraph workflow:
    Explorer -> Planner -> Writer -> Executor -> Triager -> Reporter.
    """
    graph = StateGraph(QAState)
    graph.add_node("explorer", explorer_node)
    graph.add_node("planner", planner_node)
    graph.add_node("writer", writer_node)
    graph.add_node("executor", executor_node)
    graph.add_node("triager", triager_node)
    graph.add_node("reporter", reporter_node)

    graph.add_edge(START, "explorer")
    graph.add_edge("explorer", "planner")
    graph.add_edge("planner", "writer")
    graph.add_edge("writer", "executor")
    graph.add_edge("executor", "triager")
    graph.add_edge("triager", "reporter")
    graph.add_edge("reporter", END)

    return graph.compile()
