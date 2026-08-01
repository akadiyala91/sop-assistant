"""Shared pipeline service used by CLI and web UI."""

from __future__ import annotations

from agents import audit_logger
from config import utc_now_iso
from graph import sop_graph
from state import SOPAssistantState


def initial_state(question: str) -> SOPAssistantState:
    return {
        "user_question": question,
        "classification": None,
        "retrieved_chunks": [],
        "draft_answer": None,
        "confidence_score": None,
        "review_status": "pending",
        "audit_log": [],
        "skip_retrieval": False,
        "human_decision": None,
    }


def run_pipeline(question: str) -> SOPAssistantState:
    return sop_graph.invoke(initial_state(question.strip()))


def submit_human_review(
    result: SOPAssistantState,
    decision: str,
) -> SOPAssistantState:
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")

    new_status = "human_approved" if decision == "approve" else "human_rejected"
    updated: SOPAssistantState = {
        **result,
        "review_status": new_status,
        "human_decision": decision,  # type: ignore[typeddict-item]
    }
    entries = audit_logger(
        "human_reviewer",
        (result.get("draft_answer") or "")[:200],
        f"decision={decision} at {utc_now_iso()}",
        updated,
        routing_decision=new_status,
    )
    updated["audit_log"] = result.get("audit_log", []) + entries
    return updated


def state_to_response(state: SOPAssistantState) -> dict:
    """Serialize graph state for JSON API responses."""
    path = (
        ["router", "general_answer", "guardrail"]
        if state.get("skip_retrieval")
        else ["router", "retrieve", "draft", "guardrail"]
    )
    return {
        "user_question": state.get("user_question"),
        "classification": state.get("classification"),
        "path": path,
        "skip_retrieval": state.get("skip_retrieval", False),
        "retrieved_chunks": state.get("retrieved_chunks") or [],
        "draft_answer": state.get("draft_answer"),
        "confidence_score": state.get("confidence_score"),
        "review_status": state.get("review_status"),
        "audit_log": state.get("audit_log") or [],
    }
