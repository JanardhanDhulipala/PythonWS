"""Citation handling: the model tags claims with [S1], [S2]...; we check and renumber the tags."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.chunking import Chunk
from rag.lexical import tokenize
from rag.retriever import Hit

CITE = re.compile(r"\[S(\d+)\]")
NUM = re.compile(r"\d+(?:[.,]\d+)?")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


@dataclass
class Report:
    valid: set[int] = field(default_factory=set)  # 1-based indices of sources actually cited
    invalid: set[int] = field(default_factory=set)
    uncited_sentences: list[str] = field(default_factory=list)
    # (sentence, number) pairs: in no retrieved source / in the context but not the cited chunk
    ungrounded_numbers: list[tuple[str, str]] = field(default_factory=list)
    outside_cited: list[tuple[str, str]] = field(default_factory=list)

    @property
    def flags(self) -> list[str]:
        flags = []
        if self.invalid:
            flags.append("invalid_citation")
        if self.uncited_sentences:
            flags.append("uncited_sentence")
        if self.ungrounded_numbers:
            flags.append("ungrounded_number")
        if self.outside_cited:
            flags.append("number_outside_cited")
        return flags


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BREAK.split(text) if s.strip()]


def source_text(hit: Hit) -> str:
    """Chunk text plus metadata values, so ratings and dates count as grounded."""
    return hit.chunk.text + " " + " ".join(str(v) for v in hit.chunk.meta.values())


def validate(answer: str, hits: list[Hit]) -> Report:
    """A number is only ungrounded if it appears in no retrieved source and is not simply the
    number of sources cited ("3 reviews [S1][S2][S3]"). A number found elsewhere in the context is
    a soft flag."""
    report = Report()
    sentence_sources = []
    for sentence in sentences(answer):
        tags = {int(n) for n in CITE.findall(sentence)}
        in_range = {t for t in tags if 1 <= t <= len(hits)}
        report.invalid |= tags - in_range
        report.valid |= in_range
        plain = CITE.sub("", sentence).strip()
        if not tags and len(tokenize(plain)) >= 4:  # short connective sentences need no citation
            report.uncited_sentences.append(plain)
        sentence_sources.append((plain, in_range))

    context = " ".join(source_text(h) for h in hits).replace(",", "")
    for plain, sources in sentence_sources:
        cited = " ".join(source_text(hits[t - 1]) for t in sources).replace(",", "")
        for found in NUM.findall(plain):
            number = found.replace(",", "")
            if number in cited:
                continue
            if number in context:
                report.outside_cited.append((plain, number))
            elif not (number.isdigit() and int(number) == len(report.valid)):
                report.ungrounded_numbers.append((plain, number))
    return report


def best_quote(chunk_text: str, answer: str, max_chars: int = 220) -> str:
    """The chunk sentence sharing the most words with the answer, verbatim."""
    answer_words = set(tokenize(CITE.sub("", answer)))
    candidates = sentences(chunk_text) or [chunk_text]
    best = max(candidates, key=lambda s: len(answer_words & set(tokenize(s))))
    return best if len(best) <= max_chars else best[: max_chars - 1].rstrip() + "…"


def citation_record(chunk: Chunk, marker: int, quote: str) -> dict:
    return {
        "marker": marker,
        "chunk_id": chunk.id,
        "source": chunk.source,
        "page": chunk.page,
        "row": chunk.row,
        "meta": chunk.meta,
        "quote": quote,
    }


def build_citations(answer: str, hits: list[Hit], used: set[int]) -> tuple[str, list[dict]]:
    """Renumber [S#] markers by first appearance and drop unused ones.

    Returns the rewritten text and one citation record per marker."""
    order: list[int] = []
    for match in CITE.finditer(answer):
        index = int(match.group(1))
        if index in used and index not in order:
            order.append(index)
    new_number = {old: new for new, old in enumerate(order, start=1)}
    text = CITE.sub(
        lambda m: f"[{new_number[int(m.group(1))]}]" if int(m.group(1)) in new_number else "",
        answer,
    )
    text = re.sub(r"\s+([.,;!?])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    records = [
        citation_record(
            hits[old - 1].chunk, new_number[old], best_quote(hits[old - 1].chunk.text, answer)
        )
        for old in order
    ]
    return text, records


def format_source(citation: dict) -> str:
    location = (
        f"row {citation['row']}"
        if citation.get("row")
        else f"page {citation['page']}"
        if citation.get("page")
        else ""
    )
    meta = ", ".join(
        f"{k}={v}" for k, v in (citation.get("meta") or {}).items() if v and k != "title"
    )
    return (
        f"[{citation['marker']}] {citation['source']}"
        + (f" · {location}" if location else "")
        + (f" · {meta}" if meta else "")
    )
