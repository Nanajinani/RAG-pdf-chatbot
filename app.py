"""Streamlit UI for PDF Question Answering with local RAG."""

import streamlit as st

from rag_pipeline import OLLAMA_BASE_URL, answer_question, process_pdf
from utils import (
    check_ollama_running,
    cleanup_file,
    clear_chat,
    format_sources,
    init_session_state,
    save_uploaded_pdf,
)


st.set_page_config(
    page_title="PDF Q&A (Local RAG)",
    page_icon="📄",
    layout="wide",
)

init_session_state()


def render_sidebar() -> None:
    st.sidebar.title("Settings")
    st.sidebar.markdown(
        f"- Ollama: `{OLLAMA_BASE_URL}`\n"
        "- LLM: `llama3.1:8b`\n"
        "- Embeddings: `nomic-embed-text`\n"
        "- Vector DB: FAISS"
    )

    if st.sidebar.button("Clear chat", use_container_width=True):
        clear_chat()
        st.rerun()

    if st.session_state.processed_pdf:
        st.sidebar.success(f"Indexed: {st.session_state.processed_pdf}")
    else:
        st.sidebar.info("Upload a PDF to begin.")


def render_chat() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Source chunks"):
                    for src in msg["sources"]:
                        st.markdown(f"**Source {src['index']} (Page {src['page']})**")
                        st.write(src["content"])


def main() -> None:
    st.title("📄 PDF Question Answering")
    st.caption("Ask questions based only on your uploaded PDF — fully local with Ollama + FAISS.")

    render_sidebar()

    if not check_ollama_running(OLLAMA_BASE_URL):
        st.error(
            "Ollama is not running. Start it with `ollama serve`, then pull models:\n\n"
            "```bash\nollama pull llama3.1:8b\nollama pull nomic-embed-text\n```"
        )
        return

    uploaded = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded is not None and uploaded.name != st.session_state.processed_pdf:
        temp_path = None
        try:
            with st.spinner("Processing PDF: loading, chunking, embedding..."):
                temp_path = save_uploaded_pdf(uploaded)
                st.session_state.vector_store = process_pdf(temp_path)
                st.session_state.processed_pdf = uploaded.name
                st.session_state.messages = []
                st.session_state.processing_error = None
            st.success("PDF indexed successfully. You can ask questions now.")
        except Exception as exc:
            st.session_state.processing_error = str(exc)
            st.session_state.vector_store = None
            st.session_state.processed_pdf = None
            st.error(f"Failed to process PDF: {exc}")
        finally:
            cleanup_file(temp_path)

    if st.session_state.processing_error:
        st.warning(st.session_state.processing_error)

    render_chat()

    user_question = st.chat_input("Ask a question about the PDF...")
    if user_question:
        if st.session_state.vector_store is None:
            st.warning("Please upload and index a PDF first.")
            return

        st.session_state.messages.append({"role": "user", "content": user_question})

        try:
            with st.spinner("Retrieving context and generating answer..."):
                prior = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                result = answer_question(
                    question=user_question,
                    vector_store=st.session_state.vector_store,
                    chat_history=prior,
                )

            assistant_msg = {
                "role": "assistant",
                "content": result["answer"],
                "sources": format_sources(result["sources"]),
            }
            st.session_state.messages.append(assistant_msg)
            st.rerun()

        except Exception as exc:
            st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()