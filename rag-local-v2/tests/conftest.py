import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from rag.embedder import HashEmbedder
from rag.pipeline import RAGPipeline
from rag.retriever import HybridRetriever
from rag.store import VectorStore, ingest

GOOD_REPLY = {
    "answerable": True,
    "citations": [1],
    "answer": "Customers complained about a long wait for delivery [S1].",
}


class FakeLLM:
    name = "fake"

    def __init__(self, payload):
        self.payload = payload

    def generate(self, messages):
        return self.payload


def scripted_pipeline(retriever, reply, tmp_path):
    """A pipeline whose model always answers with `reply` (a dict, sent as JSON)."""
    return RAGPipeline(retriever, FakeLLM(json.dumps(reply)), trace_file=tmp_path / "t.jsonl")


@pytest.fixture(scope="session")
def retriever(tmp_path_factory):
    store_dir = tmp_path_factory.mktemp("store")
    embedder = HashEmbedder()
    ingest(embedder, config.DOCUMENTS_DIR, store_dir)
    return HybridRetriever(VectorStore.load(store_dir), embedder)


@pytest.fixture()
def mixed_retriever(tmp_path):
    """Reviews plus a resume-like text file, to check the two sources don't leak into each other."""
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(config.DOCUMENTS_DIR / "reviews.csv", docs)
    (docs / "Jana_Resume.txt").write_text(
        "Led delivery of data platforms. Delivery pipelines. Delivery excellence."
    )
    embedder = HashEmbedder()
    ingest(embedder, docs, tmp_path / "store")
    return HybridRetriever(VectorStore.load(tmp_path / "store"), embedder)
