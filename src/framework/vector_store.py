"""
framework/vector_store.py - 向量数据库的一层薄接口 + ChromaDB 实现

为什么要一层接口: 团队组长倾向 MongoDB Vector Search, 学习阶段先用最容易跑通的 Chroma;
上层(第 8 周的 RAG)只依赖 VectorStore 的几个方法, 以后换库只需要再写一个实现。
第 7 周 07a 讲解。
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

from framework.chunking import Chunk
from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
)
from framework.embeddings import embed_many

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / ".cache" / "chroma"


@dataclass
class SearchResult:
    score: float  # cosine similarity (1 = same direction)
    chunk: Chunk


def file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def _clean_metadata(metadata: dict) -> dict:
    """Chroma metadata values must be str / int / float / bool; drop None and stringify the rest."""
    return {
        k: (v if isinstance(v, (str, int, float, bool)) else str(v))
        for k, v in metadata.items()
        if v is not None
    }


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    text = re.sub(r"\s+", "", text)
    return {text[i : i + n] for i in range(max(len(text) - n + 1, 1))}


def dedup_results(
    results: list[SearchResult], max_similarity: float = 0.5
) -> list[SearchResult]:
    """Drop a result if its text overlaps a higher-ranked result by more than max_similarity (3-gram Jaccard).

    Overlapping chunks (chunk overlap) and near-duplicate documents otherwise fill the top-k with the same content.
    """
    kept: list[tuple[SearchResult, set[str]]] = []
    for result in results:
        grams = _char_ngrams(result.chunk.text)
        if all(len(grams & g) / len(grams | g) <= max_similarity for _, g in kept):
            kept.append((result, grams))
    return [r for r, _ in kept]


class VectorStore:
    """Minimal interface the RAG pipeline depends on."""

    def add_chunks(self, chunks: list[Chunk]) -> None:
        raise NotImplementedError

    def search(
        self,
        query: str,
        k: int = 5,
        where: dict | None = None,
        threshold: float | None = None,
    ) -> list[SearchResult]:
        raise NotImplementedError

    def delete_source(self, source: str) -> None:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def sync_files(
        self, chunks_by_file: dict[Path, list[Chunk]]
    ) -> dict[str, list[str]]:
        raise NotImplementedError


class ChromaVectorStore(VectorStore):
    """Chroma collection with embeddings computed by our own embed_many (Chroma's built-in embedder is disabled).

    The embedding model and dimensions are stored in the collection metadata and checked on open, because
    vectors from different models are meaningless to compare (05c e5). By default the model name is also part of
    the collection name, so switching DEFAULT_EMBEDDING_MODEL builds a separate index instead of failing.
    """

    def __init__(
        self,
        collection: str = "sample_docs",
        path: Path = DEFAULT_DB_PATH,
        model: str = DEFAULT_EMBEDDING_MODEL,
        url: str = beijing_openai_embedding_http_api_url,
        dimensions: int | None = None,
        suffix_model: bool = True,
    ):
        self.model, self.url, self.dimensions = model, url, dimensions
        if suffix_model:
            collection = (
                f"{collection}__{re.sub(r'[^A-Za-z0-9]+', '-', model).strip('-')}"
            )
        self.client = chromadb.PersistentClient(path=str(path))
        expected = {"embedding_model": model, "embedding_dimensions": dimensions or 0}
        self.collection = self.client.get_or_create_collection(
            collection,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata=expected,
        )
        stored = {k: (self.collection.metadata or {}).get(k) for k in expected}
        if stored != expected:
            raise ValueError(
                f"collection '{collection}' was built with {stored}, but this store uses {expected}; rebuild the index"
            )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return embed_many(
            texts, model=self.model, url=self.url, dimensions=self.dimensions
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=self._embed([c.text for c in chunks]),
            documents=[c.text for c in chunks],
            metadatas=[_clean_metadata(c.metadata) for c in chunks],
        )

    def search(
        self,
        query: str,
        k: int = 5,
        where: dict | None = None,
        threshold: float | None = None,
    ) -> list[SearchResult]:
        if self.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=self._embed([query]),
            n_results=min(k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = [
            SearchResult(1.0 - distance, Chunk(chunk_id, text, metadata or {}))
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]
        return [h for h in hits if threshold is None or h.score >= threshold]

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def count(self) -> int:
        return self.collection.count()

    def source_hashes(self) -> dict[str, str]:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return {
            m["source"]: m.get("source_hash", "")
            for m in metadatas
            if m and "source" in m
        }

    def sync_files(
        self, chunks_by_file: dict[Path, list[Chunk]]
    ) -> dict[str, list[str]]:
        """Incremental update: re-index only files whose content hash changed; remove files that disappeared.

        Returns {"added": [...], "updated": [...], "unchanged": [...], "removed": [...]} by source name.
        """
        report = {"added": [], "updated": [], "unchanged": [], "removed": []}
        stored = self.source_hashes()
        current = {path.name: path for path in chunks_by_file}
        for name, path in current.items():
            digest = file_hash(path)
            if stored.get(name) == digest:
                report["unchanged"].append(name)
                continue
            report["updated" if name in stored else "added"].append(name)
            self.delete_source(name)
            chunks = chunks_by_file[path]
            for c in chunks:
                c.metadata["source_hash"] = digest
            self.add_chunks(chunks)
        for name in set(stored) - set(current):
            self.delete_source(name)
            report["removed"].append(name)
        return report

    def drop(self) -> None:
        self.client.delete_collection(self.collection.name)
