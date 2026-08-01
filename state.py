"""
Shared LangGraph state schema for the SOP Compliance Assistant.

Every node reads from and writes to this state, enabling the audit logger
to capture a full trace of the pipeline execution.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

ClassificationIntent = Literal[
    "procedure_lookup",
    "deviation_exception",
    "general_question",
]

ReviewStatus = Literal[
    "auto_approved",
    "requires_human_review",
    "human_approved",
    "human_rejected",
    "pending",  # initial state before guardrail runs
]


class RetrievedChunk(TypedDict):
    """A single chunk returned by the retriever with source metadata."""

    content: str
    document_title: str
    version: str
    effective_date: str
    department: str
    section: str
    relevance_score: float


class AuditLogEntry(TypedDict):
    """One audit-trail record written after each agent transition."""

    timestamp: str
    agent: str
    input_summary: str
    output_summary: str
    confidence_score: float | None
    routing_decision: str | None
    review_status: ReviewStatus | None


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class SOPAssistantState(TypedDict):
    """
    Shared state carried through the LangGraph pipeline.

    Fields:
        user_question:      Raw question from the user.
        classification:     Intent label from the router agent.
        retrieved_chunks:   Top-k RAG results with metadata.
        draft_answer:       Grounded answer from the drafting agent.
        confidence_score:   0.0–1.0 score from the guardrail agent.
        review_status:      Final disposition of the response.
        audit_log:          Append-only list of audit entries (reducer).
        skip_retrieval:     Set by router for general_question path.
        human_decision:     Optional human-in-the-loop override.
    """

    user_question: str
    classification: ClassificationIntent | None
    retrieved_chunks: list[RetrievedChunk]
    draft_answer: str | None
    confidence_score: float | None
    review_status: ReviewStatus
    audit_log: Annotated[list[AuditLogEntry], operator.add]
    skip_retrieval: bool
    human_decision: Literal["approve", "reject"] | None
