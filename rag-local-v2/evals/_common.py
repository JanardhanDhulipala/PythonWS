import json
from pathlib import Path

from rag.embedder import get_embedder
from rag.retriever import HybridRetriever
from rag.store import VectorStore

GOLDEN = Path(__file__).resolve().parent / "golden_v1.jsonl"


def load_golden(path=GOLDEN):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def build_retriever():
    return HybridRetriever(VectorStore.load(), get_embedder())
