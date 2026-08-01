"""
Optional Streamlit UI for the SOP Compliance Assistant.

Launch with: python main.py --streamlit
           or: streamlit run streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from config import AUDIT_LOG_PATH, load_env
from graph import sop_graph
from service import initial_state, run_pipeline, submit_human_review
from state import SOPAssistantState


def run_app() -> None:
    load_env()

    st.set_page_config(
        page_title="SOP Compliance Assistant",
        page_icon="📋",
        layout="wide",
    )
    st.title("SOP Compliance Document Assistant")
    st.caption("LangGraph multi-agent pipeline · Grok LLM · ChromaDB RAG")

    question = st.text_area(
        "Ask a question about SOPs, deviations, or GMP compliance",
        placeholder="e.g., What are the steps for equipment cleaning after a batch run?",
        height=100,
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        submit = st.button("Submit", type="primary", use_container_width=True)

    if submit and question.strip():
        with st.spinner("Running agent pipeline..."):
            result: SOPAssistantState = run_pipeline(question.strip())
        _render_result(result, question.strip())


def _render_result(result: SOPAssistantState, question: str) -> None:
    st.divider()

    # Routing
    st.subheader("Routing")
    c1, c2 = st.columns(2)
    c1.metric("Classification", result.get("classification", "N/A"))
    path = (
        "general_answer → guardrail"
        if result.get("skip_retrieval")
        else "retrieve → draft → guardrail"
    )
    c2.metric("Path", path)

    # Sources
    chunks = result.get("retrieved_chunks") or []
    if chunks:
        st.subheader("Retrieved Sources")
        for i, c in enumerate(chunks, 1):
            with st.expander(
                f"[{i}] {c['document_title']} — {c['section']} (score: {c['relevance_score']})"
            ):
                st.markdown(
                    f"**Version:** {c['version']} | **Effective:** {c['effective_date']} | "
                    f"**Dept:** {c['department']}"
                )
                st.text(c["content"])

    # Answer
    st.subheader("Draft Answer")
    st.markdown(result.get("draft_answer") or "_No answer generated_")

    # Review status
    st.subheader("Review Status")
    status = result.get("review_status", "pending")
    confidence = result.get("confidence_score")

    sc1, sc2 = st.columns(2)
    sc1.metric("Confidence", f"{confidence:.2f}" if confidence is not None else "N/A")

    if status == "auto_approved":
        sc2.success("AUTO APPROVED")
    elif status == "requires_human_review":
        sc2.warning("REQUIRES HUMAN REVIEW")
        _human_review_ui(result)
    else:
        sc2.info(status.upper())

    st.caption(f"Audit trail: `{AUDIT_LOG_PATH}`")


def _human_review_ui(result: SOPAssistantState) -> None:
    st.warning("This response was flagged for human review.")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Approve", type="primary"):
            _log_human_decision(result, "approve")
            st.success("Response approved and logged.")
    with col_b:
        if st.button("Reject"):
            _log_human_decision(result, "reject")
            st.error("Response rejected and logged.")


def _log_human_decision(result: SOPAssistantState, decision: str) -> None:
    submit_human_review(result, decision)


if __name__ == "__main__":
    run_app()
