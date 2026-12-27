
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# STEP 1: LOAD GOOGLE API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file.")


# ==========================================
# STEP 2: CREATE GEMINI EMBEDDINGS
# ==========================================

document_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key,
    task_type="RETRIEVAL_DOCUMENT"
)

query_embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key,
    task_type="RETRIEVAL_QUERY"
)


# ==========================================
# STEP 3: EMBEDDINGS WRAPPER
# ==========================================

from langchain_core.embeddings import Embeddings


class GeminiEmbeddings(Embeddings):

    def embed_documents(self, texts):
        return document_embeddings.embed_documents(texts)

    def embed_query(self, text):
        return query_embeddings.embed_query(text)


embeddings = GeminiEmbeddings()


# ==========================================
# STEP 4: CREATE UPLOADED PDF DATABASE
# ==========================================

def create_uploaded_vectorstore(chunks):

    if not chunks:
        raise ValueError("No PDF chunks provided.")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore


# ==========================================
# STEP 5: ADD MORE PDF DOCUMENTS
# ==========================================

def add_uploaded_documents(vectorstore, chunks):

    if not chunks:
        raise ValueError("No PDF chunks provided.")

    vectorstore.add_documents(chunks)

    return vectorstore

