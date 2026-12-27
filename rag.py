
import os
import re
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.vectorstores import FAISS


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

# First, check local .env file or environment variables
api_key = os.getenv("GOOGLE_API_KEY")

# If the key is not found, check Streamlit Cloud Secrets
if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        api_key = None

# Validate API key
if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY not found. "
        "Please configure it in your .env file "
        "or Streamlit Cloud Secrets."
    )


# ==========================================
# STEP 2: INITIALIZE GEMINI CHAT MODEL
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
)


# ==========================================
# STEP 3: INITIALIZE GEMINI EMBEDDINGS
# ==========================================

document_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
    google_api_key=api_key,
)

query_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_QUERY",
    google_api_key=api_key,
)


# ==========================================
# STEP 4: CREATE GEMINI EMBEDDINGS WRAPPER
# ==========================================

class GeminiEmbeddings(Embeddings):

    def embed_documents(self, texts):
        return document_model.embed_documents(texts)

    def embed_query(self, text):
        return query_model.embed_query(text)


embeddings = GeminiEmbeddings()


# ==========================================
# STEP 5: LOAD EXISTING FAISS DATABASE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
index_path = str(BASE_DIR / "faiss_index")

if not os.path.exists(index_path):
    raise FileNotFoundError(
        f"FAISS database not found at: {index_path}"
    )

db = FAISS.load_local(
    index_path,
    embeddings,
    allow_dangerous_deserialization=True,
)

total_vectors = db.index.ntotal

print("FAISS database loaded successfully!")
print("Total vectors:", total_vectors)


# ==========================================
# STEP 6: CREATE RETRIEVAL FUNCTION
# ==========================================

def remove_duplicate_documents(documents):

    unique_documents = []
    seen_content = set()

    for doc in documents:

        normalized_content = re.sub(
            r"\s+",
            " ",
            doc.page_content.lower()
        ).strip()

        if normalized_content not in seen_content:
            seen_content.add(normalized_content)
            unique_documents.append(doc)

    return unique_documents


def retrieve_documents(question, vectorstore):

    documents = vectorstore.max_marginal_relevance_search(
        question,
        k=10,
        fetch_k=100,
        lambda_mult=0.5
    )

    # Remove duplicate chunks
    documents = remove_duplicate_documents(documents)

    # Keep only the top 3 unique chunks
    return documents[:3]


# ==========================================
# STEP 7: CREATE PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful PDF assistant.

    Answer the user's question using ONLY the information
    available in the provided PDF context.

    Instructions:
    1. Give a clear and accurate answer.
    2. Do not make up information.
    3. If the answer is not available in the context,
       clearly say that the information is not available
       in the uploaded PDFs.
    4. Use simple language.
    5. Organize the answer with bullet points when useful.

    PDF CONTEXT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:
    """
)


# ==========================================
# STEP 8: FORMAT PDF SOURCES
# ==========================================

def format_sources(documents):

    sources = []

    for doc in documents:

        metadata = doc.metadata

        source_path = metadata.get("source", "Unknown PDF")
        filename = os.path.basename(str(source_path))

        page = metadata.get("page_label")

        if page is None:
            page_number = metadata.get("page")

            if page_number is not None:
                page = int(page_number) + 1
            else:
                page = "Unknown"

        sources.append({
            "filename": filename,
            "page": str(page),
            "content": doc.page_content[:250]
        })

    return sources


# ==========================================
# STEP 9: GET RAG RESPONSE
# ==========================================

def get_rag_response(question, uploaded_vectorstore=None):

    # Search the original FAISS database
    original_documents = retrieve_documents(
        question,
        db
    )

    # Search the uploaded PDF database, if provided
    uploaded_documents = []

    if uploaded_vectorstore is not None:

        uploaded_documents = retrieve_documents(
            question,
            uploaded_vectorstore
        )

    # Combine documents from both databases
    all_documents = (
        original_documents + uploaded_documents
    )

    # Remove duplicate chunks across both databases
    all_documents = remove_duplicate_documents(
        all_documents
    )

    # Keep the best 3 unique chunks
    all_documents = all_documents[:3]

    if not all_documents:
        return (
            "No relevant information found in the PDFs.",
            []
        )

    # Prepare context for Gemini
    context_parts = []

    for number, doc in enumerate(all_documents, start=1):

        metadata = doc.metadata

        source_path = metadata.get("source", "Unknown PDF")
        filename = os.path.basename(str(source_path))

        page = metadata.get("page_label")

        if page is None:
            page_number = metadata.get("page")

            if page_number is not None:
                page = int(page_number) + 1
            else:
                page = "Unknown"

        context_parts.append(
            f"""
            Source {number}
            Filename: {filename}
            Page: {page}
            Content: {doc.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    # Create the final prompt
    final_prompt = prompt.format(
        context=context,
        question=question
    )

    # Generate answer using Gemini
    response = llm.invoke(final_prompt)

    answer = response.content

    # Format source information
    sources = format_sources(all_documents)

    return answer, sources


# ==========================================
# STEP 10: TERMINAL QUESTION FUNCTION
# ==========================================

def ask_question(question):

    answer, sources = get_rag_response(question)

    print("\nANSWER:")
    print(answer)

    print("\nPDF SOURCES:")

    for source in sources:

        print(
            f"{source['filename']} - Page {source['page']}"
        )

    return answer


# ==========================================
# STEP 11: TERMINAL CHATBOT
# ==========================================

def main():

    print("\n================================")
    print("     PDF RAG CHATBOT")
    print("================================")

    print("Total FAISS vectors:", total_vectors)
    print("\nType 'exit' to stop the chatbot.")

    while True:

        question = input("\nAsk your question: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("\nThank you for using the PDF RAG Chatbot!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            ask_question(question)

        except Exception as error:
            print("\nError:", error)


# ==========================================
# STEP 12: RUN CHATBOT
# ==========================================

if __name__ == "__main__":
    main()
