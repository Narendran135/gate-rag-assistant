"""Streamlit UI: upload PDFs, ingest them, ask questions, inspect the cited sources."""

import os

import streamlit as st

import config
from src.ingest import ingest_documents
from src.query import answer_question
from src.vector_store import VectorStore


@st.cache_resource
def get_store():
    return VectorStore()


def safe_target_path(filename, documents_dir):
    """Resolve an uploaded filename inside documents_dir, rejecting path traversal."""
    basename = os.path.basename(filename.replace("\\", "/"))
    if not basename or basename.startswith("."):
        raise ValueError(f"unsafe upload filename: {filename!r}")
    target = (documents_dir / basename).resolve()
    if target.parent != documents_dir.resolve():
        raise ValueError(f"unsafe upload filename: {filename!r}")
    return target


def save_uploads(uploaded_files):
    """Write uploaded PDFs into the documents folder and return how many were saved."""
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    for uploaded in uploaded_files:
        safe_target_path(uploaded.name, config.DOCUMENTS_DIR).write_bytes(uploaded.getbuffer())
    return len(uploaded_files)


def render_sidebar(store):
    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
        if uploaded_files and st.button("Ingest", use_container_width=True):
            saved = save_uploads(uploaded_files)
            with st.spinner(f"Ingesting {saved} file(s)..."):
                summary = ingest_documents(store=store)
            st.success(f"Indexed {summary['chunks']} chunks from {summary['files']} file(s).")
        st.caption(f"Chunks in store: {store.count()}")
        st.caption(f"LLM: {config.LLM_MODEL} | Embeddings: {config.EMBEDDING_MODEL}")


def render_sources(sources):
    with st.expander(f"Sources ({len(sources)})", expanded=True):
        for number, source in enumerate(sources, start=1):
            st.markdown(
                f"**[{number}] {source['source']}** - page {source['page']}, "
                f"chunk {source['chunk_index']}"
            )
            st.caption(source["snippet"])


def main():
    st.set_page_config(page_title="GATE RAG Study Assistant", page_icon="📘")
    st.title("GATE RAG Study Assistant")
    st.caption("Answers grounded in your own notes, with citations. Fully local.")

    store = get_store()
    render_sidebar(store)

    question = st.text_input("Ask a question about your notes")
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Retrieving and generating..."):
            result = answer_question(question, store=store)
        st.subheader("Answer")
        st.write(result["answer"])
        if result["sources"]:
            render_sources(result["sources"])


if __name__ == "__main__":
    main()
