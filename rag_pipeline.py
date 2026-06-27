"""Core RAG pipeline: load PDF, chunk, embed, retrieve, generate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from utils import get_env


# ---- Config (environment-safe defaults) ----
OLLAMA_BASE_URL = get_env("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = get_env("OLLAMA_LLM_MODEL", "llama3.1:8b")
EMBED_MODEL = get_env("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(get_env("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(get_env("CHUNK_OVERLAP", "200"))
TOP_K = int(get_env("TOP_K", "4"))


def get_embeddings() -> OllamaEmbeddings:
    """Create Ollama embedding model."""
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def get_llm() -> ChatOllama:
    """Create local Ollama chat model."""
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
    )


def load_pdf_documents(pdf_path: Path) -> list[Document]:
    """Load PDF pages using PyPDFLoader."""
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    if not docs:
        raise ValueError("PDF loaded but contains no text.")
    return docs


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No chunks created from PDF text.")
    return chunks


def build_faiss_store(chunks: list[Document]) -> FAISS:
    """Embed chunks and store in FAISS."""
    embeddings = get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def get_retriever(vector_store: FAISS):
    """Return retriever that fetches top-k relevant chunks."""
    return vector_store.as_retriever(search_kwargs={"k": TOP_K})


def format_chat_history(chat_history: list[dict[str, str]]) -> str:
    """Turn prior turns into plain text for the prompt."""
    if not chat_history:
        return "No previous conversation."
    lines = []
    for msg in chat_history[-6:]:  # keep prompt size reasonable
        role = msg["role"].capitalize()
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def format_context(docs: list[Document]) -> str:
    """Join retrieved chunks with page metadata."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "N/A")
        blocks.append(f"[Source {i} | Page {page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer ONLY using the provided context "
            "from the uploaded PDF. If the answer is not in the context, say "
            "'I could not find that information in the PDF.' "
            "Be concise and accurate.",
        ),
        (
            "human",
            "Conversation history:\n{chat_history}\n\n"
            "Context from PDF:\n{context}\n\n"
            "Question:\n{question}\n\n"
            "Answer:",
        ),
    ]
)


def answer_question(
    question: str,
    vector_store: FAISS,
    chat_history: list[dict[str, str]],
) -> dict[str, Any]:
    """
    Retrieve relevant chunks, generate answer with Ollama,
    and return answer + source documents.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if vector_store is None:
        raise ValueError("No PDF has been indexed yet.")

    retriever = get_retriever(vector_store)
    source_docs = retriever.invoke(question)

    llm = get_llm()
    chain = QA_PROMPT | llm

    response = chain.invoke(
        {
            "question": question,
            "context": format_context(source_docs),
            "chat_history": format_chat_history(chat_history),
        }
    )

    answer = response.content if hasattr(response, "content") else str(response)
    return {"answer": answer.strip(), "sources": source_docs}


def process_pdf(pdf_path: Path) -> FAISS:
    """End-to-end PDF indexing pipeline."""
    documents = load_pdf_documents(pdf_path)
    chunks = split_documents(documents)
    return build_faiss_store(chunks)