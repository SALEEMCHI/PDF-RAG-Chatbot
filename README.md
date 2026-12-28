# PDF RAG Chatbot

Chat with PDF documents using retrieval-augmented generation (RAG). This Streamlit application extracts and chunks PDF text, embeds it with Google Gemini, retrieves relevant passages from FAISS, and asks Gemini to answer using that document context.

[![Python](https://img.shields.io/badge/Python-project-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)](https://www.langchain.com/)
[![Open repository](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/SALEEMCHI/PDF-RAG-Chatbot)

## Project Overview

PDF RAG Chatbot lets a user ask natural-language questions about an indexed PDF collection and additional PDFs uploaded in the Streamlit interface. Rather than relying only on the language model's general knowledge, the application searches document passages and supplies the most relevant context to the model for its answer.

The app loads a prebuilt FAISS index from `faiss_index/`. Newly uploaded PDFs are extracted, split into overlapping chunks, embedded, and added to an in-memory FAISS store for the current Streamlit session. Answers show the source filename and page number for the retrieved passages.

## Live Demo

Try the deployed application: [PDF RAG Chatbot on Streamlit Community Cloud](https://pdf-rag-chatbot-hpt5fncwmf96eys6bhkwcv.streamlit.app/).

## Key Features

- Upload one or more PDF files in the Streamlit interface.
- Extract page text from PDFs with PyPDF via LangChain's `PyPDFLoader`.
- Split text into 1,000-character chunks with 200-character overlap.
- Generate document and query embeddings with Google's `gemini-embedding-001`.
- Search the supplied FAISS index and uploaded-document index independently.
- Retrieve passages with Maximum Marginal Relevance (MMR).
- Remove exact duplicate passages after case and whitespace normalization.
- Generate context-grounded answers with `gemini-3.5-flash-lite`.
- Display source filenames, page numbers, and retrieved text excerpts.
- Keep uploaded-document vectors in session state rather than writing them as a persistent index.
- Load the Google API key from a local `.env` file or Streamlit Secrets.

## Technology Stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Web application | Streamlit |
| RAG orchestration and PDF loading | LangChain |
| Answer generation | Google Gemini `gemini-3.5-flash-lite` |
| Text embeddings | Google Gemini `gemini-embedding-001` |
| Vector search | FAISS (`faiss-cpu`) |
| PDF processing | PyPDF / LangChain `PyPDFLoader` |
| Local environment configuration | `python-dotenv` |

## RAG Architecture

The app uses the prebuilt document index alongside a separate index created from PDFs uploaded during the current session. Retrieved passages are combined, deduplicated, limited to three unique chunks, and passed to Gemini as context.

```mermaid
flowchart TD
    U[User question] --> Q[Create query embedding]
    Q --> B[Search prebuilt FAISS index with MMR]
    Q --> UP{Uploaded PDF index available?}
    UP -- Yes --> A[Search uploaded PDF FAISS index with MMR]
    UP -- No --> D[Combine retrieved passages]
    B --> D
    A --> D
    D --> X[Normalize and remove duplicate chunks]
    X --> T[Keep up to 3 unique chunks]
    T --> P[Build prompt with PDF context and question]
    P --> L[Gemini gemini-3.5-flash-lite]
    L --> R[Grounded answer]
    T --> S[Source filename and page metadata]
    R --> O[Display answer and sources in Streamlit]
    S --> O

    F[PDF upload] --> E[Extract page text with PyPDF]
    E --> C[Split into overlapping chunks]
    C --> V[Embed with Gemini gemini-embedding-001]
    V --> I[Session-scoped uploaded PDF FAISS index]
    I --> UP
```

## How the Project Works

1. **Load the base index.** On startup, `rag.py` loads the FAISS index in `faiss_index/` and initializes the Gemini chat and embedding models.
2. **Accept PDFs.** The sidebar file uploader accepts multiple PDF files. The app hashes each file and skips files already processed in the current Streamlit session.
3. **Extract page content.** LangChain's `PyPDFLoader` reads each uploaded PDF and retains page metadata.
4. **Create chunks.** A recursive character splitter creates chunks of up to 1,000 characters with 200 characters of overlap.
5. **Build the uploaded-document index.** Gemini embeds the chunks and FAISS stores them in an index held in Streamlit session state.
6. **Retrieve evidence.** For a question, MMR searches the base index and, when available, the uploaded-document index.
7. **Filter and prepare context.** The app removes exact content duplicates using lowercase, whitespace-normalized text, combines the results, and keeps up to three unique passages.
8. **Generate and cite.** Gemini receives the question and retrieved PDF context. The app displays the answer and source filenames/page numbers.

The prompt directs the model to answer only from the provided context and to say when the answer is not present in the PDFs. As with any generative system, review important answers against the cited source text.

## Project Folder Structure

The following is the application and runtime data tracked by the repository:

```text
PDF-RAG-Chatbot/
├── app.py                   # Streamlit interface and upload/session handling
├── rag.py                   # Gemini setup, retrieval, prompt, and answer generation
├── pdf_processor.py         # Uploaded PDF extraction and chunking
├── uploaded_vectorstore.py  # FAISS store creation for uploaded PDFs
├── requirements.txt         # Pinned Python dependencies
├── .env.example             # Safe environment-variable template
├── .gitignore               # Excludes local secrets and development data
├── faiss_index/
│   ├── index.faiss          # Prebuilt FAISS vectors
│   └── index.pkl            # FAISS document metadata
└── README.md
```

The repository does not declare a minimum or recommended Python version in project metadata. Use a Python interpreter compatible with the pinned dependencies in `requirements.txt`.

## Installation and Setup

### Prerequisites

- Python and the Windows Python Launcher (`py`) installed.
- A Google API key with access to the configured Gemini models.
- Git, if cloning the repository.

### Clone and install

Run these commands in Windows PowerShell:

```powershell
git clone https://github.com/SALEEMCHI/PDF-RAG-Chatbot.git
Set-Location PDF-RAG-Chatbot

py -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents virtual-environment activation, use the activation policy permitted by your organization or invoke the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The application expects the checked-in `faiss_index/` directory to be present when it starts.

## Environment Variables Configuration

The app reads `GOOGLE_API_KEY` from the process environment or a root-level `.env` file. The same key can be configured through Streamlit Secrets for deployment.

Create a local `.env` from the template:

```powershell
Copy-Item .env.example .env
```

Then open `.env` and replace the placeholder with your own key:

```dotenv
GOOGLE_API_KEY=your-google-api-key
```

Do not commit `.env` or paste API keys into source code, screenshots, issue reports, or public logs. The repository's `.gitignore` excludes `.env` and `.streamlit/secrets.toml`.

For Streamlit Community Cloud, add the key in the app's **Settings → Secrets** using TOML syntax:

```toml
GOOGLE_API_KEY = "your-google-api-key"
```

## How to Run the Project Locally

From the repository root, with the virtual environment activated and `.env` configured:

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL in the terminal and usually opens the app in a browser. Stop the local server with `Ctrl+C`.

## How to Use the Application

1. Open the app and use the sidebar's PDF uploader to select one or more PDFs.
2. Select **Process Uploaded PDFs** and wait for extraction and embedding to finish.
3. Enter a question in the chat input.
4. Read the response and expand **View PDF Sources** to inspect retrieved filenames, page numbers, and text excerpts.
5. Use **New Chat** or **Clear Chat History** to clear the conversation. These controls clear chat messages; uploaded files remain available in the current session.

Use text-based PDFs for best results. Scanned pages without an embedded text layer may not produce extractable text because OCR is not configured in this project.

## Multiple PDF Upload Functionality

The uploader accepts multiple PDFs in a single selection. Each file is processed and its chunks are added to the uploaded-document FAISS store. The app computes a SHA-256 hash per file and skips a file with the same content if it has already been processed in the current session.

Uploaded file metadata, vectors, and chat state are session-scoped. The uploaded-document index is not persisted as a reusable on-disk database; it is not guaranteed to remain available after the Streamlit session ends or resets.

## Retrieval Strategy: MMR and Duplicate Filtering

The retriever calls FAISS `max_marginal_relevance_search` with `k=10`, `fetch_k=100`, and `lambda_mult=0.5`. It considers up to 100 candidates and selects a set that balances query relevance with diversity. The app then:

1. Normalizes each passage by lowercasing it and collapsing whitespace.
2. Removes passages whose normalized text exactly matches a previously seen passage.
3. Combines base-index results with uploaded-index results, applies duplicate filtering again, and keeps up to three unique chunks for the final context.

This is exact normalized-text deduplication, not semantic or fuzzy duplicate detection. Source metadata from the retrieved chunks is used to show the PDF filename and page number.

## Deployment on Streamlit Community Cloud

The live demo is deployed at [pdf-rag-chatbot-hpt5fncwmf96eys6bhkwcv.streamlit.app](https://pdf-rag-chatbot-hpt5fncwmf96eys6bhkwcv.streamlit.app/). To deploy a repository version:

1. Push the application files, `requirements.txt`, and required `faiss_index/` files to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app and select the repository, branch, and `app.py` as the entry point.
3. In the app settings, add `GOOGLE_API_KEY` under **Secrets** using the TOML format shown above.
4. Deploy and check the app logs if startup or model access fails.

Keep the API key in Streamlit Secrets; do not put it in the repository or deployment code. The running app needs access to its FAISS index files as well as the configured Gemini API.

## Screenshots

> **Screenshot placeholder — Application:** Add a screenshot of the PDF upload and chat interface here.
>
> **Screenshot placeholder — Sources:** Add a screenshot showing an answer with its expanded PDF source references here.

## Future Improvements

- Add OCR support for scanned PDFs.
- Add configurable chunking and retrieval settings.
- Provide controls to remove individual uploaded documents from the session index.
- Add automated tests for PDF processing, retrieval, and source metadata.
- Add persistent storage or a configurable vector database for uploaded documents.
- Add richer evaluation for answer faithfulness and retrieval quality.

## Learning Outcomes

This project demonstrates practical experience with:

- Designing a document question-answering workflow using RAG.
- Loading and splitting PDF documents while retaining source metadata.
- Creating task-specific Gemini embeddings for documents and queries.
- Building vector indexes and performing MMR-based retrieval with FAISS.
- Grounding LLM prompts in retrieved evidence and returning document references.
- Building a Streamlit interface with file uploads, chat history, and session state.
- Managing local and hosted API credentials outside application source code.

## Author Information

**GitHub:** [@SALEEMCHI](https://github.com/SALEEMCHI)

## License

No `LICENSE` file or license designation is currently included in the repository. No reuse or redistribution license is asserted by this README; contact the repository owner for permission or add a license before publishing reuse terms.
