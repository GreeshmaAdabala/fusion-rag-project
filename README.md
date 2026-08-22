# Fusion RAG Chatbot

A document-centric conversational chatbot designed to reduce hallucinations in Large Language Model (LLM) responses by combining **multi-query retrieval, lexical search, semantic search, and Reciprocal Rank Fusion (RRF)**.

The application retrieves relevant information from uploaded documents and generates answers grounded only in the retrieved context. When sufficient evidence is not available, the system avoids guessing and provides a grounded response indicating that the information could not be found.

## Project Overview

Traditional Retrieval-Augmented Generation (RAG) systems often rely on a single user query and a single retrieval strategy. This can result in missing relevant information, incomplete context, or hallucinated answers.

This project improves the retrieval pipeline using **Fusion RAG**, where the original question is expanded into multiple retrieval queries. These queries are processed through both lexical and semantic retrieval methods, and the results are combined using **Reciprocal Rank Fusion (RRF)**.

The final context is then passed to the language model with a grounded-answer prompt, ensuring that responses remain within the retrieved evidence.

## Key Features

* Multi-query Fusion RAG retrieval
* Lexical/sparse retrieval using **TF-IDF**
* Semantic/dense retrieval using **Sentence Transformers**
* Reciprocal Rank Fusion (RRF) for combining retrieval results
* Grounded answer generation
* Hallucination-resistant response generation
* Explicit fallback when retrieved evidence is insufficient
* Source citations for retrieved chunks
* Document upload and processing
* Conversational chat interface
* Chat history and context-aware responses
* Export conversations to PDF and CSV

## Supported Documents

The application supports multiple document formats:

* PDF
* DOCX
* DOC
* PPTX
* XLSX
* XLS
* CSV
* TSV
* TXT
* Markdown (`.md`)
* JSON
* HTML
* XML

## How Fusion RAG Works

The system follows a multi-stage retrieval pipeline:

```text
                    User Question
                          |
                          v
                Query Expansion
                          |
             +------------+------------+
             |                         |
             v                         v
       Lexical Retrieval        Semantic Retrieval
          (TF-IDF)            (Sentence Transformers)
             |                         |
             +------------+------------+
                          |
                          v
                Reciprocal Rank
                   Fusion (RRF)
                          |
                          v
                 Top Relevant Chunks
                          |
                          v
                 Grounded LLM Prompt
                          |
                          v
                  Final Answer
                          |
                          v
              Citations / Evidence
```

## Hallucination Reduction

The project focuses on reducing hallucinations through multiple layers of grounding.

### 1. Multi-Query Retrieval

Instead of searching only with the original user question, the system generates multiple related queries.

This improves retrieval recall by allowing the system to search for the same information from different perspectives.

### 2. Hybrid Retrieval

The system combines two retrieval approaches:

**Lexical Retrieval**

TF-IDF is used to identify documents or chunks containing important keywords from the query.

**Semantic Retrieval**

Sentence Transformers generate dense vector representations to identify chunks that are semantically similar to the user's question, even when the exact keywords are different.

### 3. Reciprocal Rank Fusion

Results from lexical and semantic retrieval are combined using **Reciprocal Rank Fusion (RRF)**.

RRF helps produce a stronger final ranking by considering the ranking position of documents across multiple retrieval methods.

Conceptually:

```text
RRF Score = Σ 1 / (k + rank)
```

This allows documents that consistently appear near the top across different retrieval methods to receive higher combined scores.

### 4. Grounded Answer Generation

The language model receives the retrieved chunks as evidence and is instructed to answer using only the provided context.

If the retrieved information does not contain enough evidence to answer the question, the system is designed to avoid inventing information.

```text
Retrieved Evidence
        |
        v
Grounded Prompt
        |
        v
      LLM
        |
        +-------> Sufficient Evidence ---> Answer
        |
        +-------> Insufficient Evidence -> Grounded Fallback
```

## Document Processing Pipeline

Uploaded documents go through a preprocessing and indexing pipeline:

```text
Document Upload
      |
      v
Document Parsing
      |
      v
Text Extraction
      |
      v
Text Chunking
      |
      v
Chunk Overlap
      |
      +------------------+
      |                  |
      v                  v
 TF-IDF Index       Dense Embeddings
                         |
                         v
                  Vector Representation
```

The project uses chunking to divide large documents into smaller sections that can be efficiently retrieved during conversations.

## Technology Stack

### Backend

* Python
* FastAPI
* Uvicorn

### Retrieval & NLP

* LangChain
* TF-IDF
* Sentence Transformers
* Reciprocal Rank Fusion (RRF)

### LLM

* Groq API
* LangChain Groq integration

### Document Processing

* PDF processing
* DOCX processing
* PPTX processing
* XLSX/XLS processing
* CSV/TSV processing
* TXT/Markdown processing
* JSON/HTML/XML processing

### Frontend

* HTML
* CSS
* JavaScript

### Export

* PDF
* CSV

## Project Structure

```text
fusion-rag-project/
│
├── app/
│   ├── main.py
│   ├── ...
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/GreeshmaAdabala/fusion-rag-project.git
cd fusion-rag-project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private and never commit the `.env` file to GitHub.

### 5. Start the Application

```bash
uvicorn app.main:app --reload
```

Alternatively:

```bash
python app/main.py
```

### 6. Open the Application

Open the following address in your browser:

```text
http://127.0.0.1:8000
```

## Example Workflow

```text
1. Upload a document
        ↓
2. Extract and preprocess text
        ↓
3. Split document into chunks
        ↓
4. Generate lexical and semantic indexes
        ↓
5. Enter a question
        ↓
6. Generate multiple search queries
        ↓
7. Retrieve relevant chunks
        ↓
8. Apply Reciprocal Rank Fusion
        ↓
9. Generate grounded response
        ↓
10. Display answer with citations
```

## Fallback Behaviour

The application can operate even when a Groq API key is not configured.

When `GROQ_API_KEY` is available:

* Groq is used for query expansion.
* Groq is used for grounded answer generation.

When the Groq key is unavailable:

* Dense retrieval continues to work locally through `sentence-transformers`.
* The application can fall back to extractive, grounded excerpts instead of generating unsupported answers.

This ensures that the retrieval component remains useful even without an external LLM API.

## Important Notes

* Modern `.docx` documents work normally.
* `.doc` parsing may require optional `textract` support and compatible system binaries.
* The quality of the final response depends on the quality and relevance of the uploaded documents.
* The system is designed to reduce hallucinations, but no LLM-based system can guarantee zero hallucinations in every situation.
* API keys should be stored in environment variables and should never be uploaded to GitHub.

## Advantages

* Stronger retrieval than single-query RAG
* Combines keyword-based and semantic retrieval
* Better retrieval recall through query expansion
* More robust ranking using RRF
* Evidence-grounded responses
* Citation support
* Supports multiple document formats
* Local semantic retrieval
* Graceful fallback without an LLM API key

## Future Enhancements

* Cross-encoder reranking
* Advanced citation verification
* Conversation memory optimization
* Streaming responses
* Persistent vector database
* User authentication
* Document-level access control
* Improved multilingual document support
* Evaluation using RAG-specific benchmarks
* Automated hallucination and faithfulness evaluation
* Deployment using Docker and cloud infrastructure

## Project Goal

The primary goal of this project is to build a **document-centric conversational chatbot that prioritizes retrieval quality and factual grounding over unsupported generation**.

By combining multi-query retrieval, hybrid search, Reciprocal Rank Fusion, and grounded answer generation, the system provides a more reliable approach to document-based question answering.

---

