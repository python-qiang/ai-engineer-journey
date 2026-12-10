"""
framework/indexing.py - 文件 -> Section -> Chunk -> 向量库 的入库流水线(ingestion pipeline)

默认切分配置来自 06c: 按章节递归切分, 240 字, overlap 20%, 带 contextual header(方便 LLM 看到出处)。
"""

import re
from pathlib import Path

from framework.chunking import Chunk, chunk_sections
from framework.parsing import PARSERS, parse_file
from framework.vector_store import VectorStore

CHUNK_SIZE = 240
CHUNK_OVERLAP = 48


def infer_year(source: str) -> int | None:
    """Documents named like 'travel_policy_2024.docx' get year=2024, used to filter or rank by recency."""
    match = re.search(r"(19|20)\d{2}", source)
    return int(match.group(0)) if match else None


def chunks_for_file(
    path: Path, ocr: bool = True, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    chunks = chunk_sections(parse_file(path, ocr=ocr), "recursive", size, overlap)
    year = infer_year(path.name)
    for c in chunks:
        if year:
            c.metadata["year"] = year
    return chunks


def index_directory(
    store: VectorStore, directory: Path, ocr: bool = True
) -> dict[str, list[str]]:
    """Incrementally sync every supported file in a directory into the store."""
    files = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in PARSERS]
    return store.sync_files({p: chunks_for_file(p, ocr=ocr) for p in files})
