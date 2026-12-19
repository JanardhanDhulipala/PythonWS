"""On-disk vector store: chunks.jsonl + vectors.npy + manifest.json, with incremental ingest."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import config
from rag.chunking import Chunk, discover_files, file_hash, load_chunks


@dataclass
class VectorStore:
    chunks: list[Chunk]
    vectors: np.ndarray  # (n, dims), L2-normalised

    def __len__(self):
        return len(self.chunks)

    @staticmethod
    def load(storage_dir: Path = config.STORAGE_DIR) -> "VectorStore":
        chunks_file, vectors_file = storage_dir / "chunks.jsonl", storage_dir / "vectors.npy"
        if not chunks_file.exists() or not vectors_file.exists():
            raise FileNotFoundError("No index found. Run: python ingest.py")
        lines = chunks_file.read_text(encoding="utf-8").splitlines()
        chunks = [Chunk(**json.loads(line)) for line in lines if line.strip()]
        vectors = np.load(vectors_file)
        if len(chunks) != len(vectors):
            raise RuntimeError(
                "Index is corrupt (chunk/vector count mismatch). Re-run ingest with --rebuild."
            )
        return VectorStore(chunks, vectors)

    def save(self, storage_dir: Path = config.STORAGE_DIR) -> None:
        storage_dir.mkdir(parents=True, exist_ok=True)
        (storage_dir / "chunks.jsonl").write_text(
            "\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in self.chunks),
            encoding="utf-8",
        )
        np.save(storage_dir / "vectors.npy", self.vectors)


def _previous_index(storage_dir: Path, settings: dict, rebuild: bool):
    """File hashes and (chunk, vector) pairs per source from the last ingest, if reusable."""
    manifest_path = storage_dir / "manifest.json"
    if rebuild or not manifest_path.exists():
        return {}, {}
    previous = json.loads(manifest_path.read_text())
    # different embedder or chunking settings: the old vectors are unusable
    if previous.get("settings") != settings:
        return {}, {}
    store = VectorStore.load(storage_dir)
    by_source: dict[str, list[tuple[Chunk, np.ndarray]]] = {}
    for chunk, vector in zip(store.chunks, store.vectors):
        by_source.setdefault(chunk.source, []).append((chunk, vector))
    return previous["files"], by_source


def _embed_file(path: Path, docs_dir: Path, embedder) -> tuple[list[Chunk], list[np.ndarray]]:
    chunks = load_chunks(path, docs_dir)
    if not chunks:
        return [], []
    return chunks, list(embedder.embed_documents([chunk.text for chunk in chunks]))


def _write_index(storage_dir: Path, chunks, vectors, manifest: dict) -> None:
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), np.float32)
    VectorStore(chunks, matrix).save(storage_dir)
    (storage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def ingest(
    embedder,
    docs_dir: Path = config.DOCUMENTS_DIR,
    storage_dir: Path = config.STORAGE_DIR,
    rebuild: bool = False,
) -> dict:
    """Incremental ingest: only new or changed files are re-embedded.

    `embedder` is either backend from rag.embedder.
    """
    storage_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "embedder": embedder.fingerprint,
        "chunk_words": config.CHUNK_WORDS,
        "overlap": config.CHUNK_OVERLAP,
    }
    hashes, previous = _previous_index(storage_dir, settings, rebuild)

    chunks: list[Chunk] = []
    vectors: list[np.ndarray] = []
    stats = {"reused": 0, "embedded": 0, "removed": 0, "files": 0}
    seen = set()
    for path in discover_files(docs_dir):
        source = path.relative_to(docs_dir).as_posix()
        seen.add(source)
        stats["files"] += 1
        digest = file_hash(path)
        if hashes.get(source) == digest and source in previous:
            kept = previous[source]
            chunks.extend(chunk for chunk, _ in kept)
            vectors.extend(vector for _, vector in kept)
            stats["reused"] += len(kept)
            continue
        new_chunks, new_vectors = _embed_file(path, docs_dir, embedder)
        chunks.extend(new_chunks)
        vectors.extend(new_vectors)
        stats["embedded"] += len(new_chunks)
        hashes[source] = digest
    for gone in set(hashes) - seen:
        del hashes[gone]
        stats["removed"] += 1

    _write_index(storage_dir, chunks, vectors, {"settings": settings, "files": hashes})
    stats["total_chunks"] = len(chunks)
    return stats
