
import streamlit as st
import hashlib

from rag import get_rag_response, total_vectors
from pdf_processor import process_uploaded_pdf
from uploaded_vectorstore import (
    create_uploaded_vectorstore,
    add_uploaded_documents
)


# ==========================================
# STEP 1: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# STEP 2: PROFESSIONAL CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    color: #aab2c0;
    font-size: 16px;
    margin-bottom: 20px;
}

[data-testid="stChatMessage"] {
    border: 1px solid #303642;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stSidebar"] {
    background-color: #151922;
}

.stButton > button {
    border-radius: 10px;
    width: 100%;
}

[data-testid="stExpander"] {
    border: 1px solid #303642;
    border-radius: 10px;
}

[data-testid="stChatInput"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# STEP 3: INITIALIZE SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_vectorstore" not in st.session_state:
    st.session_state.uploaded_vectorstore = None

if "processed_pdfs" not in st.session_state:
    st.session_state.processed_pdfs = {}


# ==========================================
# STEP 4: PDF UPLOAD PROCESSING FUNCTION
# ==========================================

def process_pdfs(uploaded_files):

    new_chunks = []
    new_files = []

    for uploaded_file in uploaded_files:

        pdf_bytes = uploaded_file.getvalue()

        # Generate unique file hash
        file_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        # Skip already processed PDFs
        if file_hash in st.session_state.processed_pdfs:

            st.info(
                f"{uploaded_file.name} is already processed."
            )

            continue

        try:

            chunks, pages = process_uploaded_pdf(
                pdf_bytes,
                uploaded_file.name
            )

            new_chunks.extend(chunks)

            new_files.append({
                "hash": file_hash,
                "name": uploaded_file.name,
                "pages": pages,
                "chunks": len(chunks)
            })

        except Exception as error:

            st.error(
                f"Could not process {uploaded_file.name}: {error}"
            )

    if not new_chunks:
        return

    # Create first uploaded database
    if st.session_state.uploaded_vectorstore is None:

        st.session_state.uploaded_vectorstore = (
            create_uploaded_vectorstore(new_chunks)
        )

    # Add documents to existing uploaded database
    else:

        add_uploaded_documents(
            st.session_state.uploaded_vectorstore,
            new_chunks
        )

    # Save processed PDF information
    for file_info in new_files:

        st.session_state.processed_pdfs[
            file_info["hash"]
        ] = file_info

        st.success(
            f"Processed: {file_info['name']} "
            f"({file_info['pages']} pages, "
            f"{file_info['chunks']} chunks)"
        )


# ==========================================
# STEP 5: SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 PDF AI Assistant")

    st.caption("Your personal AI document assistant")

    st.divider()

    if st.button("➕ New Chat"):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.subheader("Knowledge Base")

    st.write("🧠 AI Model: Gemini")

    st.write("🔍 Vector Database: FAISS")

    uploaded_count = (
        st.session_state.uploaded_vectorstore.index.ntotal
        if st.session_state.uploaded_vectorstore is not None
        else 0
    )

    st.metric(
        label="Original Vectors",
        value=total_vectors
    )

    st.metric(
        label="Uploaded PDF Vectors",
        value=uploaded_count
    )

    st.metric(
        label="Total Vectors",
        value=total_vectors + uploaded_count
    )

    st.divider()

    st.subheader("📄 Upload PDF Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("🚀 Process Uploaded PDFs"):

        if uploaded_files:

            with st.spinner(
                "Processing PDFs and creating embeddings..."
            ):

                process_pdfs(uploaded_files)

            st.rerun()

        else:

            st.warning("Please select at least one PDF.")

    # Display uploaded PDF information
    if st.session_state.processed_pdfs:

        st.divider()

        st.subheader("Uploaded Documents")

        for file_info in st.session_state.processed_pdfs.values():

            st.write(
                f"📄 **{file_info['name']}**"
            )

            st.caption(
                f"{file_info['pages']} pages | "
                f"{file_info['chunks']} chunks"
            )

    st.divider()

    st.subheader("Project Information")

    st.caption(
        "Retrieval-Augmented Generation (RAG) "
        "retrieves relevant information from your "
        "original and uploaded PDF documents."
    )

    st.divider()

    if st.button("🗑️ Clear Chat History"):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# STEP 6: MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">PDF AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Chat with your PDF documents using Gemini + FAISS.'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    f"🟢 RAG Engine Active | "
    f"Original Knowledge Base: {total_vectors} vectors"
)

st.divider()


# ==========================================
# STEP 7: WELCOME MESSAGE
# ==========================================

if not st.session_state.messages:

    st.markdown("### 👋 Welcome to PDF AI Assistant")

    st.write(
        "Ask questions about your PDF documents. "
        "Your AI assistant retrieves relevant information "
        "and provides answers with sources."
    )

    st.info(
        "Example: What is Python? Explain RAG architecture."
    )


# ==========================================
# STEP 8: DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    avatar = (
        "🧑" if message["role"] == "user"
        else "🤖"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View PDF Sources"):

                    for number, source in enumerate(
                        sources,
                        start=1
                    ):

                        st.write(
                            f"**Source {number}** — "
                            f"{source['filename']} | "
                            f"Page {source['page']}"
                        )

                        st.caption(source["content"])


# ==========================================
# STEP 9: USER QUESTION INPUT
# ==========================================

question = st.chat_input(
    "💬 Ask anything about your PDFs..."
)


# ==========================================
# STEP 10: PROCESS USER QUESTION
# ==========================================

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user", avatar="🧑"):

        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):

        with st.spinner(
            "🔍 Searching documents and generating answer..."
        ):

            try:

                answer, sources = get_rag_response(
                    question,
                    uploaded_vectorstore=(
                        st.session_state.uploaded_vectorstore
                    )
                )

            except Exception as error:

                answer = (
                    "Sorry, something went wrong "
                    "while processing your question."
                )

                sources = []

                st.error(str(error))

        st.markdown(answer)

        if sources:

            with st.expander("📚 View PDF Sources"):

                for number, source in enumerate(
                    sources,
                    start=1
                ):

                    st.write(
                        f"**Source {number}** — "
                        f"{source['filename']} | "
                        f"Page {source['page']}"
                    )

                    st.caption(source["content"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
