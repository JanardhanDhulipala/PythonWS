
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent

print("BASE DIR --> ", BASE_DIR)

# Documents folder
DOCUMENTS_DIR = BASE_DIR / "documents"

# Embedding storage
STORAGE_DIR = BASE_DIR / "storage"
EMBEDDINGS_FILE = STORAGE_DIR / "embeddings.txt"

# Ollama models
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"

# Number of relevant chunks to retrieve
TOP_K = 5

# Chunking configuration
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30

# Create storage folder automatically
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
