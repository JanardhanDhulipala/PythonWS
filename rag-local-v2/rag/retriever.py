"""Hybrid retrieval: dense cosine and BM25, fused by reciprocal rank fusion, with filters."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import config
from rag.chunking import Chunk
from rag.lexical import BM25
from rag.store import VectorStore


@dataclass
class Filters:
    ratings: set[str] = field(default_factory=set)
    year: int | None = None
    month: int | None = None
    day: int | None = None
    reviews_only: bool = False  # only chunks that carry review metadata
    source_contains: str | None = None  # e.g. "resume" matches 157019_Resume.pdf

    def has_selectors(self) -> bool:
        """True when the user asked for a rating/date slice, as opposed to just a scope."""
        return bool(self.ratings or self.year or self.month or self.day)

    def active(self) -> bool:
        return bool(self.has_selectors() or self.reviews_only or self.source_contains)

    def match(self, chunk: Chunk) -> bool:
        if self.source_contains and self.source_contains not in chunk.source.lower():
            return False
        if self.reviews_only and not chunk.meta.get("rating"):
            return False
        if self.ratings and chunk.meta.get("rating") not in self.ratings:
            return False
        if self.year or self.month or self.day:
            return self._date_matches(chunk.meta.get("date") or "")
        return True

    def _date_matches(self, date: str) -> bool:
        parts = date.split("-")  # ISO yyyy-mm-dd
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            return False
        year, month, day = map(int, parts)
        return not (
            (self.year and year != self.year)
            or (self.month and month != self.month)
            or (self.day and day != self.day)
        )


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused score, used for ordering
    dense: float = 0.0  # raw cosine similarity
    bm25: float = 0.0


def _reciprocal_rank_fusion(rankings) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            fused[position] = fused.get(position, 0.0) + 1.0 / (config.RRF_K + rank)
    return fused


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder):
        self.store, self.embedder = store, embedder
        self.bm25 = BM25([chunk.text for chunk in store.chunks])

    def filter_chunks(self, filters: Filters | None) -> list[int]:
        if not filters or not filters.active():
            return list(range(len(self.store)))
        return [i for i, chunk in enumerate(self.store.chunks) if filters.match(chunk)]

    def search(
        self,
        query: str,
        k: int = config.FINAL_K,
        filters: Filters | None = None,
        mode: str = "hybrid",
    ) -> list[Hit]:
        candidates = self.filter_chunks(filters)
        if not candidates:
            return []
        dense = self.store.vectors[candidates] @ self.embedder.embed_query(query)
        bm25 = np.array([self.bm25.score(query, i) for i in candidates])

        rankings = []
        if mode in ("hybrid", "dense"):
            rankings.append(np.argsort(-dense)[: config.DENSE_CANDIDATES])
        if mode in ("hybrid", "bm25"):
            by_score = np.argsort(-bm25)[: config.LEXICAL_CANDIDATES]
            rankings.append([j for j in by_score if bm25[j] > 0])
        fused = _reciprocal_rank_fusion(rankings)

        best_first = sorted(fused, key=lambda j: -fused[j])[:k]
        return [
            Hit(self.store.chunks[candidates[j]], fused[j], float(dense[j]), float(bm25[j]))
            for j in best_first
        ]

    def best_dense_score(self, query: str, filters: Filters | None = None) -> float:
        candidates = self.filter_chunks(filters)
        if not candidates:
            return 0.0
        return float((self.store.vectors[candidates] @ self.embedder.embed_query(query)).max())
