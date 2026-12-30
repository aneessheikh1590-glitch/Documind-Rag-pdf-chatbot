"""Streamlit UI for the PDF Question-Answering RAG app."""
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings

import rag_pipeline as rag

st.set_page_config(page_title="PDF Chatbot (RAG)", page_icon="📄")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=rag.EMBEDDING_MODEL, model_kwargs={"device": "cpu"})


def get_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:  # no secrets.toml on this machine
        return default


def show_sources(docs):
    if docs:
        with st.expander("Sources / Page References"):
            for d in docs:
                st.markdown(f"**{d.metadata['source']}**, page {d.metadata['page']}")
                st.text(d.page_content[:300])


state = st.session_state
state.setdefault("store", None)
state.setdefault("messages", [])
state.setdefault("upload_key", 0)

with st.sidebar:
    st.header("📄 Documents")
    api_key = get_secret("GROQ_API_KEY") or st.text_input("Groq API key", type="password")
    files = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True, key=f"up{state.upload_key}"
    )
    # If the uploaded set changes, drop the old index so removed files are never searched
    signature = [f.file_id for f in files]
    if signature != state.get("signature", []):
        state.signature, state.store, state.messages = signature, None, []

    if st.button("Process Documents", disabled=not files):
        with st.spinner("Extracting, chunking and embedding..."):
            try:
                pages, warnings = rag.load_pdfs([(f.name, f.getvalue()) for f in files])
                for warning in warnings:
                    st.warning(warning)
                if pages:
                    chunks = rag.split_pages(pages)
                    state.store = rag.build_vector_store(chunks, get_embeddings())
                    state.stats = (len(pages), len(chunks))
                    state.messages = []
                else:
                    st.error("No text found in the uploaded files.")
            except Exception as error:
                st.error(f"Processing failed: {error}")

    if st.button("Clear Documents"):
        state.upload_key += 1  # a new key empties the uploader
        state.store, state.messages = None, []
        st.rerun()

st.title("PDF Chatbot: Ask Questions from Your Documents")
st.caption("Upload PDFs and get answers using Retrieval-Augmented Generation.")

if state.store is None:
    st.info("Upload PDFs in the sidebar, then click Process Documents.")
else:
    st.success(f"Ready: {state.stats[0]} pages with text, {state.stats[1]} chunks.")

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"].replace("$", "\\$"))
        show_sources(message.get("sources"))

question = st.chat_input("Ask about your documents", disabled=state.store is None)
if question:
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
        st.stop()
    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and answering..."):
                reply, docs = rag.answer_question(
                    state.store, question, api_key, get_secret("GROQ_MODEL", rag.DEFAULT_LLM)
                )
            st.markdown(reply.replace("$", "\\$"))
            show_sources(docs)
            state.messages.append({"role": "assistant", "content": reply, "sources": docs})
        except Exception as error:
            st.error(f"Groq request failed: {error}")
