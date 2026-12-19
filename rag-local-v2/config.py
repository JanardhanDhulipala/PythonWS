"""Central configuration. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = Path(os.getenv("RAG_DOCS_DIR", BASE_DIR / "documents"))
STORAGE_DIR = Path(os.getenv("RAG_STORAGE_DIR", BASE_DIR / "storage"))
TRACE_FILE = STORAGE_DIR / "traces.jsonl"

EMBEDDER = os.getenv("RAG_EMBEDDER", "ollama")  # "ollama", or "hash" for offline tests
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "qwen2.5:3b")
# nomic-embed-text is trained with task prefixes; leaving them out hurts retrieval quality.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
KEEP_ALIVE = os.getenv("RAG_KEEP_ALIVE", "30m")  # avoid reloading models between questions
NUM_CTX = int(os.getenv("RAG_NUM_CTX", "4096"))  # set explicitly rather than trusting the default
TEMPERATURE = 0.0

CHUNK_WORDS = 200
CHUNK_OVERLAP = 30

DENSE_CANDIDATES = 20
LEXICAL_CANDIDATES = 20
FINAL_K = 5
RRF_K = 60
# Minimum best dense cosine similarity needed to attempt an answer. Calibrate it with
# `python -m evals.calibrate_threshold` rather than guessing.
MIN_DENSE_SCORE = float(os.getenv("RAG_MIN_DENSE_SCORE", "0.0"))

MAX_QUESTION_CHARS = 1000
STRICT_GROUNDING = True  # abstain if a number in the answer is not in the sources
REDACT_PII_IN_TRACES = True
REDACT_PII_IN_ANSWERS = False
LIST_RESULT_CAP = 25  # most rows a deterministic list answer will print
