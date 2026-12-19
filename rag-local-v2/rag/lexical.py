"""Small dependency-free BM25 (Okapi). Good enough up to ~100k short chunks."""

from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i in is it its of on or that the
their this to was were what when where which who why will with you your do does did can
could would should about there they them we our us not no""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(doc)) for doc in docs]
        self.doc_lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = (sum(self.doc_lengths) / len(self.doc_lengths)) if docs else 0.0
        docs_with_term: Counter = Counter()
        for counts in self.term_counts:
            docs_with_term.update(counts.keys())
        total = len(docs)
        self.idf = {
            term: math.log(1 + (total - n + 0.5) / (n + 0.5)) for term, n in docs_with_term.items()
        }

    def score(self, query: str, doc_index: int) -> float:
        total = 0.0
        for term in set(tokenize(query)):
            count = self.term_counts[doc_index].get(term, 0)
            if count:
                length_norm = (
                    1 - self.b + self.b * self.doc_lengths[doc_index] / (self.avg_length or 1)
                )
                denominator = count + self.k1 * length_norm
                total += self.idf[term] * count * (self.k1 + 1) / denominator
        return total
