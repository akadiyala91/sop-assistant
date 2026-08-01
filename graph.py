"""
LangGraph StateGraph wiring for the SOP Compliance Assistant.

Pipeline:
  router → (procedure/deviation path) retriever → drafter → guardrail → END
         → (general path) general_answer → guardrail → END

Conditional edges route based on classification intent and confidence score.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents import (
    drafting_agent,
    general_answer_agent,
    guardrail_agent,
    retriever_agent,
    router_agent,
)
from state import SOPAssistantState


def route_after_classifier(state: SOPAssistantState) -> str:
    """
    Conditional edge after router_agent.

    general_question → general_answer path (skip RAG)
    procedure_lookup / deviation_exception → retriever path
    """
    if state.get("skip_retrieval"):
        return "general_answer"
    return "retrieve"


def build_graph() -> StateGraph:
    """
    Construct and compile the SOP Compliance Assistant graph.

    Returns a compiled graph ready for .invoke() or .stream().
    """
    graph = StateGraph(SOPAssistantState)

    # Register nodes
    graph.add_node("router", router_agent)
    graph.add_node("retrieve", retriever_agent)
    graph.add_node("draft", drafting_agent)
    graph.add_node("general_answer", general_answer_agent)
    graph.add_node("guardrail", guardrail_agent)

    # Entry point
    graph.set_entry_point("router")

    # Router → retrieve OR general_answer
    graph.add_conditional_edges(
        "router",
        route_after_classifier,
        {
            "retrieve": "retrieve",
            "general_answer": "general_answer",
        },
    )

    # RAG path: retrieve → draft → guardrail
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "guardrail")

    # General path: general_answer → guardrail
    graph.add_edge("general_answer", "guardrail")

    # Terminal node
    graph.add_edge("guardrail", END)

    return graph.compile()


# Module-level compiled graph for import by main.py
sop_graph = build_graph()
