"""
CLI entry point for the SOP Compliance Document Assistant.

Usage:
  python main.py                     # interactive REPL
  python main.py "your question"     # single-shot query
  python main.py --rebuild-index     # rebuild ChromaDB from SOP files
  python main.py --web               # launch web UI (recommended)
  python main.py --streamlit         # launch Streamlit UI (optional)
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from web.server import app as app
from config import AUDIT_LOG_PATH, load_env
from retriever import get_vectorstore
from service import run_pipeline, submit_human_review
from state import SOPAssistantState


def _print_separator(title: str = "") -> None:
    width = 72
    if title:
        print(f"\n{'─' * 3} {title} {'─' * (width - len(title) - 5)}")
    else:
        print("─" * width)


def _print_result(state: SOPAssistantState) -> None:
    """Pretty-print the pipeline result."""
    _print_separator("ROUTING")
    print(f"  Classification : {state.get('classification', 'N/A')}")
    path = "general_answer → guardrail" if state.get("skip_retrieval") else "retrieve → draft → guardrail"
    print(f"  Path taken     : {path}")

    chunks = state.get("retrieved_chunks") or []
    if chunks:
        _print_separator("RETRIEVED SOURCES")
        for i, c in enumerate(chunks, 1):
            print(
                f"  [{i}] {c['document_title']} (v{c['version']}) "
                f"| {c['section']} | score={c['relevance_score']}"
            )

    _print_separator("DRAFT ANSWER")
    draft = state.get("draft_answer") or "(no answer generated)"
    print(textwrap.fill(draft, width=72, subsequent_indent="  "))

    _print_separator("REVIEW STATUS")
    confidence = state.get("confidence_score")
    status = state.get("review_status", "pending")
    print(f"  Confidence     : {confidence if confidence is not None else 'N/A'}")
    print(f"  Status         : {status.upper()}")

    if status == "requires_human_review":
        _print_separator("HUMAN REVIEW REQUIRED")
        print("  This response was flagged for human review.")
        print("  Type 'approve' or 'reject' to record your decision.\n")


def _human_review_gate(state: SOPAssistantState) -> SOPAssistantState:
    """
    Simulate human-in-the-loop approval when guardrail flags a response.
    """
    while True:
        try:
            decision = input("  Human decision [approve/reject/skip]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n  Skipping human review.")
            return state

        if decision in ("", "skip"):
            print("  Human review skipped.")
            return state
        if decision in ("approve", "reject"):
            state = submit_human_review(state, decision)
            print(f"\n  Recorded: {state.get('review_status', '').upper()}")
            return state

        print("  Invalid input. Enter 'approve', 'reject', or 'skip'.")


def run_query(question: str) -> SOPAssistantState:
    """Execute the full graph for a single question."""
    result = run_pipeline(question)
    _print_result(result)

    if result.get("review_status") == "requires_human_review":
        result = _human_review_gate(result)
        _print_separator("FINAL STATUS")
        print(f"  {result.get('review_status', 'pending').upper()}")

    print(f"\n  Audit trail → {AUDIT_LOG_PATH}")
    return result


def interactive_repl() -> None:
    """Run an interactive question loop."""
    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print("║       SOP Compliance Document Assistant  (LangGraph + Grok)     ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print("  Ask questions about SOPs, deviations, or GMP topics.")
    print("  Type 'quit' or Ctrl+C to exit.\n")

    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        run_query(question)
        print()


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(
        description="SOP Compliance Document Assistant – LangGraph demo"
    )
    parser.add_argument("question", nargs="?", help="Question to ask (omit for REPL)")
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild ChromaDB vector index from SOP documents",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch web UI (FastAPI) on http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--streamlit",
        action="store_true",
        help="Launch Streamlit UI instead of CLI",
    )
    args = parser.parse_args()

    if args.rebuild_index:
        print("Rebuilding ChromaDB index from SOP documents...")
        get_vectorstore(force_rebuild=True)
        print("Done.")
        return

    if args.web:
        _launch_web()
        return

    if args.streamlit:
        _launch_streamlit()
        return

    if args.question:
        run_query(args.question)
    else:
        interactive_repl()


def _launch_web() -> None:
    """Launch the FastAPI web UI."""
    try:
        import uvicorn
    except ImportError:
        print("FastAPI/uvicorn not installed. Run: pip install fastapi uvicorn")
        sys.exit(1)

    print("Starting web UI at http://127.0.0.1:8000")
    uvicorn.run("web.server:app", host="127.0.0.1", port=8000, reload=False)


def _launch_streamlit() -> None:
    """Launch the optional Streamlit UI."""
    try:
        import streamlit.web.cli as stcli
    except ImportError:
        print("Streamlit not installed. Run: pip install streamlit")
        sys.exit(1)

    sys.argv = ["streamlit", "run", str(__import__("pathlib").Path(__file__).parent / "streamlit_app.py")]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
