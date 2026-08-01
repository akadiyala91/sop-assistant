"""LLM factory – configures ChatOpenAI to call xAI's Grok API."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from config import get_xai_api_key

# Default Grok model; override via GROK_MODEL env var if needed.
DEFAULT_MODEL = "grok-3"
XAI_BASE_URL = "https://api.x.ai/v1"


def get_llm(*, temperature: float = 0.0) -> ChatOpenAI:
    """
    Return a LangChain ChatOpenAI client pointed at xAI's OpenAI-compatible API.
    """
    import os

    model = os.getenv("GROK_MODEL", DEFAULT_MODEL)
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=get_xai_api_key(),
        base_url=XAI_BASE_URL,
    )
