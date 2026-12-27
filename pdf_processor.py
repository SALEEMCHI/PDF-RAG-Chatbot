
import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# STEP 1: CREATE TEXT SPLITTER
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)


# ==========================================
# STEP 2: PROCESS AN UPLOADED PDF
# ==========================================

def process_uploaded_pdf(pdf_bytes, filename):

    # Validate filename
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are allowed.")

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    # Create a temporary PDF file
    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as temp_file:

            temp_file.write(pdf_bytes)

            temp_path = temp_file.name

        # Extract PDF pages
        loader = PyPDFLoader(temp_path)

        documents = loader.load()

        if not documents:
            raise ValueError("No readable pages found in PDF.")

        # Preserve original PDF filename
        for document in documents:

            document.metadata["source"] = filename

        # Split pages into chunks
        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No readable text found in PDF.")

        return chunks, len(documents)

    finally:

        # Remove temporary PDF file
        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)
