"""
RAG retriever over local SOP documents using ChromaDB.

Indexes markdown SOP files with metadata (title, version, effective date,
department) and supports optional metadata filtering at query time.
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_DIR, SOP_DOCS_DIR

# xAI does not expose a dedicated embeddings endpoint via the same pattern,
# so we use a lightweight open-source embedding model locally.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Singleton vector store instance (lazy-loaded)
_vectorstore: Chroma | None = None


def _parse_sop_metadata(path: Path, text: str) -> dict:
    """Extract structured metadata from the SOP markdown header."""
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    version_match = re.search(r"\*\*Version:\*\*\s*(.+)", text)
    date_match = re.search(r"\*\*Effective Date:\*\*\s*(.+)", text)
    dept_match = re.search(r"\*\*Department:\*\*\s*(.+)", text)

    return {
        "document_title": title_match.group(1).strip() if title_match else path.stem,
        "version": version_match.group(1).strip() if version_match else "unknown",
        "effective_date": date_match.group(1).strip() if date_match else "unknown",
        "department": dept_match.group(1).strip() if dept_match else "unknown",
        "source_file": path.name,
    }


def _load_sop_documents() -> list[Document]:
    """Read all markdown SOP files and split into chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n## ", "\n### ", "\n", " "],
    )
    docs: list[Document] = []

    for path in sorted(SOP_DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta = _parse_sop_metadata(path, text)

        # Track section headings for citation
        sections = re.split(r"(?=^## )", text, flags=re.MULTILINE)
        for section in sections:
            if not section.strip():
                continue
            section_match = re.match(r"^##\s+(.+)", section)
            section_name = section_match.group(1).strip() if section_match else "Introduction"
            chunk_meta = {**meta, "section": section_name}
            for chunk in splitter.split_text(section):
                docs.append(Document(page_content=chunk, metadata=chunk_meta))

    return docs


def get_vectorstore(*, force_rebuild: bool = False) -> Chroma:
    """
    Return (or create) the ChromaDB vector store backed by local embeddings.
    """
    global _vectorstore

    if _vectorstore is not None and not force_rebuild:
        return _vectorstore

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if force_rebuild and CHROMA_DIR.exists():
        import shutil

        shutil.rmtree(CHROMA_DIR)

    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        _vectorstore = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )
    else:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        raw_docs = _load_sop_documents()
        _vectorstore = Chroma.from_documents(
            documents=raw_docs,
            embedding=embeddings,
            persist_directory=str(CHROMA_DIR),
        )

    return _vectorstore


def retrieve_sop_chunks(
    query: str,
    *,
    top_k: int = 5,
    department_filter: str | None = None,
) -> list[dict]:
    """
    Retrieve top-k relevant SOP chunks with metadata and relevance scores.

    Returns list of dicts compatible with RetrievedChunk in state.py.
    """
    store = get_vectorstore()
    search_kwargs: dict = {"k": top_k}

    if department_filter:
        search_kwargs["filter"] = {"department": department_filter}

    results = store.similarity_search_with_relevance_scores(
        query,
        **search_kwargs,
    )

    chunks: list[dict] = []
    for doc, score in results:
        chunks.append(
            {
                "content": doc.page_content,
                "document_title": doc.metadata.get("document_title", "Unknown"),
                "version": doc.metadata.get("version", "unknown"),
                "effective_date": doc.metadata.get("effective_date", "unknown"),
                "department": doc.metadata.get("department", "unknown"),
                "section": doc.metadata.get("section", "Unknown"),
                "relevance_score": round(float(score), 4),
            }
        )
    return chunks
