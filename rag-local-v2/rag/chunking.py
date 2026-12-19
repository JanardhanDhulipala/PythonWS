"""Document loading and chunking. Chunk ids are stable across re-ingestion (``reviews.csv#r42``,
``handbook.pdf#p3c1``), so eval labels and citations keep pointing at the same text."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import config

SUPPORTED = {".txt", ".pdf", ".csv"}


@dataclass
class Chunk:
    id: str
    source: str  # path relative to the documents dir
    text: str  # text that is embedded AND shown to the LLM
    page: int | None = None
    row: int | None = None  # CSV line number (header is line 1)
    meta: dict = field(default_factory=dict)  # e.g. title/date/rating for reviews


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_words(
    text: str, size: int = config.CHUNK_WORDS, overlap: int = config.CHUNK_OVERLAP
) -> list[str]:
    """Overlapping word windows. Requires size > overlap."""
    if size <= overlap:
        raise ValueError("chunk size must be larger than overlap")
    words = text.split()
    windows, start = [], 0
    while start < len(words):
        end = start + size
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return windows


def _read_csv(path: Path, source: str) -> list[Chunk]:
    chunks = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row_no, row in enumerate(csv.DictReader(fh), start=2):
            row = {key.strip(): (value or "").strip() for key, value in row.items() if key}
            title, review = row.get("Title", ""), row.get("Review", "")
            if title or review:  # review-style schema
                text = f"{title}. {review}".strip(". ")
                meta = {
                    "title": title,
                    "date": row.get("Date", ""),
                    "rating": row.get("Rating", ""),
                }
            else:  # generic CSV: join all columns
                text = " | ".join(f"{key}: {value}" for key, value in row.items() if value)
                meta = {}
            if text:
                chunks.append(
                    Chunk(id=f"{source}#r{row_no}", source=source, text=text, row=row_no, meta=meta)
                )
    return chunks


def _read_pdf(path: Path, source: str) -> list[Chunk]:
    from pypdf import PdfReader

    chunks = []
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        for n, piece in enumerate(split_words(page.extract_text() or ""), start=1):
            chunks.append(
                Chunk(id=f"{source}#p{page_no}c{n}", source=source, text=piece, page=page_no)
            )
    return chunks


def _read_txt(path: Path, source: str) -> list[Chunk]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return [
        Chunk(id=f"{source}#c{n}", source=source, text=piece)
        for n, piece in enumerate(split_words(text), start=1)
    ]


_READERS = {".csv": _read_csv, ".pdf": _read_pdf, ".txt": _read_txt}


def load_chunks(path: Path, docs_dir: Path) -> list[Chunk]:
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        return []
    return reader(path, path.relative_to(docs_dir).as_posix())


def discover_files(docs_dir: Path) -> list[Path]:
    files = (p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    return sorted(files)
