# Local RAG Application – Document Question Answering with Python & Ollama

A locally running **Retrieval-Augmented Generation (RAG)** application built with Python and Ollama. It allows users to upload documents, generate embeddings, store them locally, and ask questions using a locally running Large Language Model (LLM).

The application retrieves relevant information from your documents and uses an LLM to generate answers based on the retrieved content.

The goal of this project is to build a simple, extensible RAG solution without depending on paid AI APIs or cloud-based LLM services.

---

## 1. Project Overview

This project allows you to:

- Load multiple documents from a local folder.
- Extract text from CSV, TXT, PDF and DOCX files.
- Split large documents into smaller chunks.
- Generate embeddings using Ollama.
- Store document content and embeddings locally.
- Search for relevant document content using semantic similarity.
- Ask questions in natural language.
- Get answers based on your own documents.
- Perform exact lookups and counts for structured CSV review data.

### Example use cases

You can add documents such as:

- Employee handbooks
- Company policies
- Technical documentation
- Project documentation
- PDF reports
- Word documents
- Customer reviews in CSV format
- Text files

Then ask questions such as:

- What is the company's annual leave policy?
- Explain the employee benefits.
- What are the main responsibilities mentioned in the document?
- Show me the review dated 2024-02-14.
- How many reviews are available?
- Which reviews have a rating of 5?
- What do customers think about the pizza?

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Ollama | Runs AI models locally |
| nomic-embed-text | Generates document and question embeddings |
| Qwen 2.5 3B | Generates answers using retrieved context |
| pypdf | Extracts text from PDF files |
| python-docx | Extracts text and tables from Word documents |
| JSON | Stores document chunks and embeddings |
| Cosine Similarity | Finds semantically relevant content |

### AI Models

This project uses the following Ollama models:

**Embedding model**

`nomic-embed-text`

Used to convert document text and user questions into numerical vectors (embeddings).

**Chat model**

`qwen2.5:3b`

Used to generate answers based on the retrieved document content.

Both models run locally through Ollama.

---

## 3. Architecture

The application follows a simple RAG architecture.

```text
                  DOCUMENTS
                      |
                      |
          +-----------+-----------+
          |           |           |
         CSV         PDF        DOCX
          |           |           |
          +-----------+-----------+
                      |
                      v
              DOCUMENT LOADER
                      |
                      v
                TEXT EXTRACTION
                      |
                      v
                 TEXT CHUNKING
                      |
                      v
              OLLAMA EMBEDDINGS
               nomic-embed-text
                      |
                      v
              EMBEDDINGS STORAGE
                embeddings.txt
                      |
                      |
                 USER QUESTION
                      |
                      v
              QUESTION EMBEDDING
                      |
                      v
              HYBRID RETRIEVAL
             /                \
       Exact lookup       Semantic search
             \                /
                      |
                      v
                TOP RELEVANT
                   CHUNKS
                      |
                      v
                 QWEN 2.5 3B
                      |
                      v
                 FINAL ANSWER
```

---

## 4. Project Folder Structure

```text
rag-local/
│
├── documents/
│   ├── reviews.csv
│   ├── company-policy.txt
│   ├── employee-handbook.pdf
│   └── employee-guidelines.docx
│
├── storage/
│   └── embeddings.txt
│
├── venv/
│
├── config.py
├── ingest.py
├── ask.py
├── requirements.txt
└── README.md
```

### Folder explanation

| File / Folder | Description |
|---|---|
| `documents/` | Contains all source documents |
| `storage/` | Stores generated embeddings and document chunks |
| `config.py` | Contains application configuration |
| `ingest.py` | Reads documents, creates chunks and generates embeddings |
| `ask.py` | Handles questions, retrieval and answer generation |
| `requirements.txt` | Lists Python dependencies |
| `README.md` | Project documentation |

The application searches the documents folder recursively, so documents can also be organised into subfolders.

---

## 5. Supported Document Formats

| Format | Extension | Extraction |
|---|---|---|
| CSV | `.csv` | Reads structured rows and columns |
| Text | `.txt` | Extracts plain text |
| PDF | `.pdf` | Extracts text from PDF pages |
| Word | `.docx` | Extracts paragraphs and tables |

**Current limitations:**

- Scanned PDFs require OCR, which is not yet implemented.
- PDF images, diagrams and charts are not yet interpreted.
- DOCX image content, SmartArt and diagrams are not yet interpreted.
- Older Word `.doc` files are not supported.
- DOCX headers, footers and footnotes are not currently extracted.

---

## 6. Installation and Setup

### Prerequisites

Install the following:

1. Python 3.14 (or another compatible Python version).
2. Ollama.
3. Git.

Download Ollama:

https://ollama.com/download

### Step 1 – Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git

cd YOUR_REPOSITORY
```

Replace the repository URL with your own GitHub repository URL.

### Step 2 – Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### Step 3 – Install Python dependencies

```bash
pip install -r requirements.txt
```

If you do not have a requirements file yet, create `requirements.txt` with:

```text
ollama
pypdf
python-docx
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Step 4 – Download Ollama models

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Pull the chat model:

```bash
ollama pull qwen2.5:3b
```

Check installed models:

```bash
ollama list
```

Make sure Ollama is running before executing the application.

---

## 7. Configuration

The `config.py` file contains the main application settings.

Example configuration:

```python
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"

STORAGE_DIR = BASE_DIR / "storage"
EMBEDDINGS_FILE = STORAGE_DIR / "embeddings.txt"

# Ollama models
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"

# Retrieval configuration
TOP_K = 5

# Text chunking configuration
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30

# Create directories automatically
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
```

### Configuration explanation

| Setting | Description |
|---|---|
| `EMBED_MODEL` | Model used to generate embeddings |
| `CHAT_MODEL` | Model used to generate answers |
| `TOP_K` | Number of relevant chunks retrieved |
| `CHUNK_SIZE` | Maximum number of words in each chunk |
| `CHUNK_OVERLAP` | Number of overlapping words between chunks |

For example, if the chunk size is 200 words and overlap is 30 words, the next chunk starts 170 words after the previous chunk's starting position.

This overlap helps preserve context between chunks.

---

## 8. How to Ingest Documents

Document ingestion is the process of converting your documents into searchable embeddings.

### Step 1 – Add documents

Place your documents inside:

```text
documents/
```

You can add multiple files and organise them into subfolders.

### Step 2 – Run ingestion

```bash
python3 ingest.py
```

### What happens during ingestion?

1. The application searches the documents folder.
2. It identifies supported file formats.
3. It extracts the document text.
4. It splits the text into smaller chunks.
5. It sends each chunk to Ollama.
6. Ollama generates an embedding for each chunk.
7. The application stores the text, metadata and embedding in JSON format.

The generated data is saved in:

```text
storage/embeddings.txt
```

**Important:** Every ingestion run rebuilds the embeddings storage file. Existing embeddings are overwritten rather than incrementally updated.

Run ingestion again whenever you add or modify documents.

---

## 9. How to Ask Questions

Once ingestion is complete, run:

```bash
python3 ask.py
```

You will see:

```text
Ask a question (type 'exit' to quit):
```

Enter your question.

Example:

```text
Ask a question: What is the annual leave policy?
```

The application will:

1. Convert your question into an embedding.
2. Search the stored embeddings.
3. Retrieve the most relevant chunks.
4. Send the retrieved context and question to Qwen.
5. Display the generated answer.

To exit:

```text
exit
```

---

## 10. Hybrid RAG – Exact Search and Semantic Search

One important improvement in this project is the introduction of hybrid retrieval.

During testing, we identified that semantic search alone was not reliable for questions requiring exact dates and counts.

For example:

- Show me the review dated February 7.
- How many reviews are there in total?
- Show me all 5-star reviews.

Semantic search may retrieve only the top five relevant chunks. It does not automatically calculate the total number of records or guarantee an exact date match.

To address this, the application uses two retrieval approaches.

### A. Exact / Structured Search

Used for structured CSV data.

Examples:

- Search reviews by date.
- Count the total number of reviews.
- Filter reviews by rating.

The application uses the CSV metadata to identify matching records directly.

### B. Semantic Search

Used for natural-language questions.

Examples:

- How is the pizza at the restaurant?
- What are the common customer complaints?
- Summarise the customer feedback.
- What do employees think about the company benefits?

The application generates embeddings and uses cosine similarity to find relevant content.

### Hybrid retrieval flow

```text
             USER QUESTION
                   |
                   v
             QUESTION ANALYSIS
                   |
          +--------+--------+
          |        |        |
          v        v        v
         Date    Count    Rating
          |        |        |
          +--------+--------+
                   |
            Exact matching
                   |
          If not a structured
              query type
                   |
                   v
            SEMANTIC SEARCH
                   |
                   v
           RELEVANT DOCUMENTS
                   |
                   v
              LLM ANSWER
```

This approach makes the application more reliable for structured data while retaining the flexibility of semantic search.

**Note:** The structured date, count and rating filters currently apply to the CSV review data, not every document format.

---

## 11. How Semantic Search Works

Semantic search uses embeddings to understand the meaning of text.

For example, these questions have similar meanings:

- How is the food?
- Is the pizza good?
- What do customers say about the restaurant's food?

A traditional keyword search might not identify all relevant results.

An embedding model converts text into numerical vectors. The application compares the question vector with document vectors using cosine similarity.

The cosine similarity formula is:

```text
Similarity = (A . B) / (||A|| * ||B||)
```

Where:

- `A` is the question embedding.
- `B` is the document embedding.
- `A . B` is the dot product.
- `||A||` and `||B||` are vector magnitudes.

A higher similarity score generally means the vectors are more closely aligned.

The application sorts retrieved chunks by similarity and selects the top `TOP_K` results.

---

## 12. Storage Format

The application currently stores embeddings in:

```text
storage/embeddings.txt
```

Although the extension is `.txt`, the contents are JSON.

Each record contains information similar to:

```json
{
  "id": 1,
  "source": "documents/reviews.csv",
  "page": null,
  "record": 2,
  "title": "Excellent wine pairings",
  "date": "2024-02-07",
  "rating": "5",
  "chunk_number": 1,
  "text": "Title: Excellent wine pairings...",
  "embedding": [0.12, -0.34, 0.56]
}
```

The embedding array contains the numerical representation generated by Ollama.

This simple JSON storage approach is useful for learning and experimenting with RAG.

For larger datasets, a dedicated vector database may be more appropriate.

---

## 13. Privacy and Local Execution

This project is designed to run locally.

- Documents are read from your local machine.
- Embeddings are generated using local Ollama models.
- Embeddings are stored locally.
- Questions are processed by your local chat model.
- No paid external AI API is required.

**Privacy consideration:** Local execution reduces the need to send document content to external AI providers. However, the privacy of the overall environment also depends on your operating system, Ollama configuration and other installed software.

---

## 14. Troubleshooting

### Problem 1 – Embeddings file not found

Error:

```text
FileNotFoundError: Embeddings not found.
```

Solution:

Run ingestion first:

```bash
python3 ingest.py
```

### Problem 2 – Ollama connection error

Make sure Ollama is running.

Check installed models:

```bash
ollama list
```

If a model is missing, download it:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

### Problem 3 – New documents are not appearing in answers

Run ingestion again:

```bash
python3 ingest.py
```

### Problem 4 – Answers are incomplete

Possible reasons:

- Relevant information was not retrieved.
- The document was not extracted correctly.
- The chunk size is too small or too large.
- The question needs an exact lookup rather than semantic search.
- The `TOP_K` setting is too low.

For exact counts and date searches, use the structured CSV search functionality.

---

## 15. Current Project Status

### Implemented

- [x] Local Python RAG application.
- [x] Ollama integration.
- [x] Local embedding generation.
- [x] Local LLM answer generation.
- [x] CSV document ingestion.
- [x] TXT document ingestion.
- [x] PDF text extraction.
- [x] DOCX paragraph and table extraction.
- [x] Text chunking with overlap.
- [x] JSON embedding storage.
- [x] Cosine similarity retrieval.
- [x] Top-K relevant chunk retrieval.
- [x] Question answering using retrieved context.
- [x] Structured CSV date search.
- [x] Structured CSV review counting.
- [x] Structured CSV rating search.

### Future Enhancements

- [ ] OCR support for scanned PDFs.
- [ ] Extract text from images and diagrams.
- [ ] Vision model integration for image understanding.
- [ ] Better PDF table extraction.
- [ ] Improved DOCX extraction, including headers and footers.
- [ ] Incremental ingestion instead of rebuilding all embeddings.
- [ ] Vector database integration.
- [ ] Better metadata filtering across all document formats.
- [ ] Source citations and page-level answer references.
- [ ] Web-based user interface.
- [ ] Chat history and conversation memory.
- [ ] REST API using FastAPI.
- [ ] Docker support.

---

## 16. GitHub Repository

This project is intended as a learning and development project for understanding how Retrieval-Augmented Generation works using open-source tools and locally hosted AI models.

### Upload the project to GitHub

Initialise Git:

```bash
git init
```

Create a `.gitignore` file:

```gitignore
# Python
__pycache__/
*.py[cod]

# Virtual environment
venv/
.venv/

# IDE
.vscode/
.idea/

# Generated embeddings and document data
storage/

# Local source documents
documents/

# Environment variables
.env
```

**Important:** The `.gitignore` entries for `documents/` and `storage/` prevent private documents and generated embeddings from being uploaded. Remove those exclusions only if you intentionally want to publish those files.

Add and commit your project:

```bash
git add .
git commit -m "Initial commit - Local RAG application"
```

Create an empty repository on GitHub, then connect it:

```bash
git branch -M main

git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git

git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY` with your GitHub details.

---

## 17. Learning Objectives

This project helps demonstrate practical knowledge of:

- Retrieval-Augmented Generation (RAG).
- Large Language Models (LLMs).
- Text embeddings.
- Vector similarity.
- Document parsing and text extraction.
- Text chunking and overlap.
- Semantic search.
- Hybrid search.
- Prompt engineering.
- Local AI model deployment.
- Python application development.

---

## License

This project is intended for personal learning and experimentation.

Add a formal licence file if you want to specify how other people may use, modify or distribute the code.