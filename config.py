"""Utility helpers shared across the SOP Compliance Assistant."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

# Project root (one level above this file)
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
SOP_DOCS_DIR = DATA_DIR / "sops"
CHROMA_DIR = DATA_DIR / "chroma_db"
AUDIT_LOG_PATH = DATA_DIR / "audit_trail.jsonl"

# Confidence threshold below which responses are flagged for human review
CONFIDENCE_THRESHOLD = 0.65


def load_env() -> None:
    """Load environment variables from .env in the project root."""
    load_dotenv(PROJECT_ROOT / ".env")


def get_xai_api_key() -> str:
    """Return the xAI API key or raise a clear error."""
    load_env()
    key = os.getenv("XAI_API_KEY")
    if not key:
        raise EnvironmentError(
            "XAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return key


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_audit_file(entry: dict) -> None:
    """Persist a single audit entry to the JSONL audit trail."""
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
