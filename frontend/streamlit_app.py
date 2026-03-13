"""
Streamlit frontend for DocChat AI.

Streamlit is a Python framework for building web UIs quickly.
It's perfect for ML demos - you write Python code and get a web app.

This frontend provides:
1. Document upload interface
2. Document selection
3. Chat interface for asking questions
4. Source chunk display
5. Model provider selection

Run with: streamlit run frontend/streamlit_app.py
Or: make frontend
"""

import requests
import streamlit as st

# API base URL (FastAPI backend)
API_URL = "http://localhost:8000"


def init_session_state():
    """Initialize Streamlit session state variables."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "selected_doc" not in st.session_state:
        st.session_state.selected_doc = None


def fetch_documents() -> list[dict]:
    """Fetch list of documents from the API."""
    try:
        response = requests.get(f"{API_URL}/api/documents", timeout=10)
        if response.status_code == 200:
            return response.json()["documents"]
        return []
    except requests.ConnectionError:
        st.error("Cannot connect to API. Make sure the FastAPI server is running (make run)")
        return []


def upload_document(file) -> dict | None:
    """Upload a document to the API."""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(f"{API_URL}/api/documents/upload", files=files, timeout=120)
        if response.status_code == 201:
            return response.json()
        else:
            st.error(f"Upload failed: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.ConnectionError:
        st.error("Cannot connect to API server.")
        return None


def ask_question(question: str, document_id: int, model: str) -> dict | None:
    """Send a question to the API and get an answer."""
    try:
        payload = {
            "question": question,
            "document_id": document_id,
            "model_provider": model,
            "top_k": 5,
        }
        response = requests.post(f"{API_URL}/api/chat", json=payload, timeout=120)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.ConnectionError:
        st.error("Cannot connect to API server.")
        return None


def delete_document(document_id: int) -> bool:
    """Delete a document from the API."""
    try:
        response = requests.delete(f"{API_URL}/api/documents/{document_id}", timeout=10)
        return response.status_code == 204
    except requests.ConnectionError:
        return False


def main():
    """Main Streamlit application."""
    init_session_state()

    # Page config
    st.set_page_config(
        page_title="DocChat AI",
        page_icon="📄",
        layout="wide",
    )

    # Header
    st.title("📄 DocChat AI")
    st.markdown(
        "Upload a document and ask questions about it. "
        "Powered by **RAG** (Retrieval-Augmented Generation)."
    )

    # Sidebar
    with st.sidebar:
        st.header("📁 Documents")

        # File upload
        st.subheader("Upload New Document")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "docx", "txt"],
            help="Supported formats: PDF, DOCX, TXT (max 10MB)",
        )

        if uploaded_file and st.button("📤 Process Document", type="primary"):
            with st.spinner("Processing document... This may take a minute."):
                result = upload_document(uploaded_file)
                if result:
                    st.success(
                        f"Document processed! "
                        f"{result['chunk_count']} chunks created."
                    )
                    st.rerun()

        # Document list
        st.divider()
        st.subheader("Your Documents")
        documents = fetch_documents()

        if not documents:
            st.info("No documents uploaded yet.")
        else:
            for doc in documents:
                col1, col2 = st.columns([4, 1])
                with col1:
                    status_icon = "✅" if doc["status"] == "ready" else "⏳"
                    if st.button(
                        f"{status_icon} {doc['filename']}",
                        key=f"doc_{doc['id']}",
                        use_container_width=True,
                    ):
                        st.session_state.selected_doc = doc
                        st.session_state.chat_history = []
                        st.rerun()
                with col2:
                    if st.button("🗑️", key=f"del_{doc['id']}"):
                        if delete_document(doc["id"]):
                            if (
                                st.session_state.selected_doc
                                and st.session_state.selected_doc["id"] == doc["id"]
                            ):
                                st.session_state.selected_doc = None
                                st.session_state.chat_history = []
                            st.rerun()

        # Model selection
        st.divider()
        st.subheader("⚙️ Settings")
        model_provider = st.selectbox(
            "LLM Provider",
            options=["ollama", "openai"],
            index=0,
            help="Ollama is free (local). OpenAI costs ~$0.002/query.",
        )

    # Main content area
    if st.session_state.selected_doc is None:
        # No document selected
        st.markdown("---")
        st.markdown("### 👈 Select a document from the sidebar to start asking questions")
        st.markdown("")
        st.markdown("**How it works:**")
        st.markdown("1. 📤 **Upload** a document (PDF, DOCX, or TXT)")
        st.markdown("2. 📄 **Select** the document from the sidebar")
        st.markdown("3. 💬 **Ask** questions about the document")
        st.markdown("4. 🤖 **AI** answers based on document content")

        st.markdown("---")
        st.markdown("**Architecture:**")
        st.code(
            """
User Question
     │
     ▼
┌──────────┐     ┌──────────┐     ┌──────────┐
│ Embed    │────▶│ Retrieve │────▶│ Generate │
│ Question │     │ Chunks   │     │ Answer   │
└──────────┘     └──────────┘     └──────────┘
 (HuggingFace)    (ChromaDB)     (Ollama/OpenAI)
            """,
            language=None,
        )
    else:
        # Document selected - show chat interface
        doc = st.session_state.selected_doc
        st.markdown(f"### 📄 {doc['filename']}")
        st.markdown(
            f"*{doc['file_type'].upper()} · "
            f"{doc['chunk_count']} chunks · "
            f"Status: {doc['status']}*"
        )
        st.markdown("---")

        # Chat history
        for msg in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(msg["question"])
            with st.chat_message("assistant"):
                st.write(msg["answer"])

                # Show sources in an expander
                if msg.get("sources"):
                    with st.expander(
                        f"📚 Sources ({len(msg['sources'])} chunks) · "
                        f"Model: {msg['model_used']} · "
                        f"Time: {msg['response_time']}s"
                    ):
                        for source in msg["sources"]:
                            st.markdown(
                                f"**Chunk {source['chunk_index']}** "
                                f"(relevance: {source['relevance_score']:.2f})"
                            )
                            st.text(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])
                            st.markdown("---")

        # Chat input
        question = st.chat_input("Ask a question about the document...")

        if question:
            # Show user message immediately
            with st.chat_message("user"):
                st.write(question)

            # Get answer from API
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = ask_question(
                        question=question,
                        document_id=doc["id"],
                        model=model_provider,
                    )

                if result:
                    st.write(result["answer"])

                    # Show sources
                    if result.get("sources"):
                        with st.expander(
                            f"📚 Sources ({len(result['sources'])} chunks) · "
                            f"Model: {result['model_used']} · "
                            f"Time: {result['response_time']}s"
                        ):
                            for source in result["sources"]:
                                st.markdown(
                                    f"**Chunk {source['chunk_index']}** "
                                    f"(relevance: {source['relevance_score']:.2f})"
                                )
                                st.text(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])
                                st.markdown("---")

                    # Save to session history
                    st.session_state.chat_history.append(
                        {
                            "question": question,
                            "answer": result["answer"],
                            "sources": result.get("sources", []),
                            "model_used": result.get("model_used", "unknown"),
                            "response_time": result.get("response_time", 0),
                        }
                    )
                else:
                    st.error("Failed to get an answer. Check if the API is running.")


if __name__ == "__main__":
    main()
