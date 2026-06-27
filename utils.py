"""Utility helpers for file handling, formatting, and Ollama checks."""

import os
import tempfile
from pathlib import Path
from typing import Any

import requests
import streamlit as st


def get_env(key: str, default: str) -> str:
    """Read config from environment with a safe default."""
    return os.getenv(key, default)


def save_uploaded_pdf(uploaded_file) -> Path:
    """
    Persist uploaded PDF to a temp file and return its path.
    Caller should delete the file when done.
    """
    suffix = Path(uploaded_file.name).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return Path(tmp.name)


def cleanup_file(path: Path | str | None) -> None:
    """Remove temporary file if it exists."""
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def check_ollama_running(base_url: str) -> bool:
    """Return True if Ollama server responds."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def format_sources(source_docs: list[Any]) -> list[dict[str, str]]:
    """Convert retrieved LangChain documents into UI-friendly dicts."""
    formatted = []
    for idx, doc in enumerate(source_docs, start=1):
        page = doc.metadata.get("page", "N/A")
        formatted.append(
            {
                "index": idx,
                "page": str(page),
                "content": doc.page_content.strip(),
            }
        )
    return formatted


def init_session_state() -> None:
    """Initialize Streamlit session keys once."""
    defaults = {
        "messages": [],          # [{role, content, sources?}]
        "vector_store": None,    # FAISS store
        "processed_pdf": None,   # filename already indexed
        "processing_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_chat() -> None:
    """Clear chat history only (keep indexed PDF)."""
    st.session_state.messages = []
    st.session_state.processing_error = None