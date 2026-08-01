"""
LangGraph agent nodes for the SOP Compliance Assistant.

Each function is a graph node that receives the shared state and returns
a partial state update. An audit_logger node runs after every transition.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config import CONFIDENCE_THRESHOLD, append_audit_file, utc_now_iso
from llm import get_llm
from retriever import retrieve_sop_chunks
from state import (
    AuditLogEntry,
    ClassificationIntent,
    SOPAssistantState,
)

# ---------------------------------------------------------------------------
# Audit Logger – runs after every agent transition
# ---------------------------------------------------------------------------

def audit_logger(
    agent_name: str,
    input_summary: str,
    output_summary: str,
    state: SOPAssistantState,
    *,
    routing_decision: str | None = None,
) -> list[AuditLogEntry]:
    """
    Build an audit log entry and persist it to the JSONL trail.

    Called by each agent node before returning its state update.
    """
    entry: AuditLogEntry = {
        "timestamp": utc_now_iso(),
        "agent": agent_name,
        "input_summary": input_summary[:500],
        "output_summary": output_summary[:500],
        "confidence_score": state.get("confidence_score"),
        "routing_decision": routing_decision,
        "review_status": state.get("review_status"),
    }
    append_audit_file(dict(entry))
    return [entry]


# ---------------------------------------------------------------------------
# 1. Router / Classifier Agent
# ---------------------------------------------------------------------------

CLASSIFIER_SYSTEM = """You are an intent classifier for a pharmaceutical SOP compliance assistant.
Classify the user question into exactly ONE of these intents:

- procedure_lookup: User wants to know how to perform a documented procedure, find steps, requirements, or specifications from SOPs.
- deviation_exception: User describes a deviation, exception, out-of-spec result, failure, or asks what to do when something went wrong.
- general_question: General questions about quality systems, definitions, or topics not requiring a specific SOP lookup.

Respond with ONLY valid JSON: {"intent": "<one of the three values>", "reasoning": "<brief explanation>"}
"""


def router_agent(state: SOPAssistantState) -> dict[str, Any]:
    """
    Classify user intent and set routing flags.

    Sets `classification` and `skip_retrieval` (True for general_question).
    """
    question = state["user_question"]
    llm = get_llm(temperature=0.0)

    response = llm.invoke(
        [
            SystemMessage(content=CLASSIFIER_SYSTEM),
            HumanMessage(content=question),
        ]
    )
    raw = response.content.strip()

    # Parse JSON response; fall back to general_question on parse failure
    try:
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw.strip())
        intent: ClassificationIntent = parsed.get("intent", "general_question")
        reasoning = parsed.get("reasoning", "")
    except (json.JSONDecodeError, KeyError):
        intent = "general_question"
        reasoning = "Failed to parse classifier output; defaulting to general_question."

    if intent not in ("procedure_lookup", "deviation_exception", "general_question"):
        intent = "general_question"

    skip_retrieval = intent == "general_question"

    partial: dict[str, Any] = {
        "classification": intent,
        "skip_retrieval": skip_retrieval,
    }

    log_entries = audit_logger(
        "router_agent",
        question,
        f"intent={intent}; {reasoning}",
        {**state, **partial},
        routing_decision=intent,
    )
    partial["audit_log"] = log_entries
    return partial


# ---------------------------------------------------------------------------
# 2. Retriever Agent
# ---------------------------------------------------------------------------

def retriever_agent(state: SOPAssistantState) -> dict[str, Any]:
    """
    Perform RAG retrieval over local SOP documents via ChromaDB.

    Returns top-k chunks with source metadata and relevance scores.
    """
    question = state["user_question"]
    chunks = retrieve_sop_chunks(question, top_k=5)

    partial: dict[str, Any] = {"retrieved_chunks": chunks}

    summary = (
        f"Retrieved {len(chunks)} chunks; "
        f"top score={chunks[0]['relevance_score'] if chunks else 'N/A'}"
    )
    log_entries = audit_logger(
        "retriever_agent",
        question,
        summary,
        {**state, **partial},
    )
    partial["audit_log"] = log_entries
    return partial


# ---------------------------------------------------------------------------
# 3. Drafting Agent
# ---------------------------------------------------------------------------

DRAFTER_SYSTEM = """You are a pharmaceutical SOP compliance assistant.
Answer the user's question STRICTLY based on the provided SOP context.

Rules:
1. Cite the specific SOP document title, version, and section for every claim.
   Format citations as: [SOP Title, vX.X, Section Y]
2. If the context does not contain enough information for a confident answer,
   respond with exactly: "INSUFFICIENT_CONTEXT: I cannot provide a confident answer based on the available SOP documents."
3. Do not invent procedures, limits, or timelines not present in the context.
4. Be concise and use numbered steps when describing procedures.
"""


def _format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "(No SOP documents retrieved.)"
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"--- Source {i} ---\n"
            f"Document: {c['document_title']} (v{c['version']}, effective {c['effective_date']})\n"
            f"Department: {c['department']} | Section: {c['section']}\n"
            f"Relevance: {c['relevance_score']}\n"
            f"{c['content']}"
        )
    return "\n\n".join(parts)


def drafting_agent(state: SOPAssistantState) -> dict[str, Any]:
    """
    Generate a grounded answer with explicit SOP citations.

    Refuses to answer when retrieved context is insufficient.
    """
    question = state["user_question"]
    chunks = state.get("retrieved_chunks", [])
    classification = state.get("classification", "procedure_lookup")
    llm = get_llm(temperature=0.1)

    context = _format_context(chunks)
    user_prompt = (
        f"User question: {question}\n\n"
        f"Intent classification: {classification}\n\n"
        f"SOP Context:\n{context}"
    )

    response = llm.invoke(
        [
            SystemMessage(content=DRAFTER_SYSTEM),
            HumanMessage(content=user_prompt),
        ]
    )
    draft = response.content.strip()

    partial: dict[str, Any] = {"draft_answer": draft}
    log_entries = audit_logger(
        "drafting_agent",
        question,
        draft[:500],
        {**state, **partial},
    )
    partial["audit_log"] = log_entries
    return partial


# ---------------------------------------------------------------------------
# 4. Confidence / Guardrail Agent
# ---------------------------------------------------------------------------

GUARDRAIL_SYSTEM = """You score the confidence of an SOP compliance answer on a 0.0–1.0 scale.

Consider:
- Retrieval relevance scores (higher = better)
- Whether the answer cites specific SOP sections
- Whether the answer refused due to insufficient context (score ≤ 0.2)
- Whether the question involves deviations/exceptions (lower confidence acceptable but flag for review)

Respond with ONLY valid JSON:
{"confidence_score": <float 0.0-1.0>, "rationale": "<brief explanation>"}
"""


def guardrail_agent(state: SOPAssistantState) -> dict[str, Any]:
    """
    Score draft confidence and set review_status.

    Flags `requires_human_review` when confidence is low OR the question
    is a deviation/exception case. Otherwise marks `auto_approved`.
    """
    question = state["user_question"]
    draft = state.get("draft_answer") or ""
    chunks = state.get("retrieved_chunks", [])
    classification = state.get("classification", "general_question")
    llm = get_llm(temperature=0.0)

    top_score = chunks[0]["relevance_score"] if chunks else 0.0
    guardrail_input = (
        f"Question: {question}\n"
        f"Classification: {classification}\n"
        f"Top retrieval score: {top_score}\n"
        f"Draft answer:\n{draft}"
    )

    response = llm.invoke(
        [
            SystemMessage(content=GUARDRAIL_SYSTEM),
            HumanMessage(content=guardrail_input),
        ]
    )
    raw = response.content.strip()

    try:
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw.strip())
        confidence = float(parsed.get("confidence_score", 0.5))
        rationale = parsed.get("rationale", "")
    except (json.JSONDecodeError, ValueError):
        confidence = 0.3
        rationale = "Failed to parse guardrail score."

    confidence = max(0.0, min(1.0, confidence))

    # Rule-based overrides for production-grade guardrails
    if draft.startswith("INSUFFICIENT_CONTEXT"):
        confidence = min(confidence, 0.2)

    is_deviation = classification == "deviation_exception"
    low_confidence = confidence < CONFIDENCE_THRESHOLD

    if is_deviation or low_confidence:
        review_status = "requires_human_review"
    else:
        review_status = "auto_approved"

    partial: dict[str, Any] = {
        "confidence_score": round(confidence, 3),
        "review_status": review_status,
    }

    log_entries = audit_logger(
        "guardrail_agent",
        guardrail_input[:300],
        f"confidence={confidence}; status={review_status}; {rationale}",
        {**state, **partial},
        routing_decision=review_status,
    )
    partial["audit_log"] = log_entries
    return partial


# ---------------------------------------------------------------------------
# General-question path (no RAG – direct LLM response)
# ---------------------------------------------------------------------------

GENERAL_SYSTEM = """You are a pharmaceutical quality systems assistant.
Answer general questions about GMP, quality systems, and compliance concepts.
Keep answers educational and note when the user should consult site-specific SOPs.
Do not invent site-specific procedures or limits.
"""


def general_answer_agent(state: SOPAssistantState) -> dict[str, Any]:
    """
    Handle general_question intent without RAG retrieval.

    Still passes through the guardrail for consistent review workflow.
    """
    question = state["user_question"]
    llm = get_llm(temperature=0.2)

    response = llm.invoke(
        [
            SystemMessage(content=GENERAL_SYSTEM),
            HumanMessage(content=question),
        ]
    )
    draft = response.content.strip()

    partial: dict[str, Any] = {
        "draft_answer": draft,
        "retrieved_chunks": [],
    }
    log_entries = audit_logger(
        "general_answer_agent",
        question,
        draft[:500],
        {**state, **partial},
    )
    partial["audit_log"] = log_entries
    return partial
