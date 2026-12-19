import pytest

import config
from rag.chunking import split_words
from rag.embedder import HashEmbedder
from rag.query_parser import parse_query
from rag.retriever import Filters
from rag.store import ingest


def test_filters_applied_before_ranking(retriever):
    hits = retriever.search("delivery", filters=Filters(ratings={"1"}))
    assert hits and all(h.chunk.meta["rating"] == "1" for h in hits)


def test_bm25_finds_exact_keyword(retriever):
    hits = retriever.search("cauliflower crust", k=3, mode="bm25")
    assert hits[0].chunk.id == "reviews.csv#r6"


def test_bm25_mode_returns_nothing_when_no_keyword_matches(retriever):
    assert retriever.search("zzzxqv", mode="bm25") == []


def test_resume_scope_filter(mixed_retriever):
    filters = parse_query("what is the summary in the resume").filters
    sources = {h.chunk.source for h in mixed_retriever.search("delivery", filters=filters)}
    assert sources == {"Jana_Resume.txt"}


def test_chunk_ids_stable_and_incremental(tmp_path):
    first = ingest(HashEmbedder(), config.DOCUMENTS_DIR, tmp_path)
    second = ingest(HashEmbedder(), config.DOCUMENTS_DIR, tmp_path)
    assert first["embedded"] > 0
    assert second["embedded"] == 0 and second["reused"] == first["embedded"]


def test_split_words_overlap():
    parts = split_words(" ".join(map(str, range(500))), size=200, overlap=30)
    assert parts[1].split()[0] == "170" and len(parts) == 3
    with pytest.raises(ValueError):
        split_words("a b c", size=10, overlap=10)
