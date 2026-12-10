"""
framework/chunking.py - 把 Section 切成适合 embedding 和检索的 Chunk

三种切法: fixed(固定长度) / paragraph(按段落) / recursive(递归: 先按大分隔符切, 太长再按小分隔符切)。
长度单位是字符(中文 1 字 ≈ 0.6~1 个 Qwen token, 06b 里实测), 并提供父子分块(parent-child)。
第 6 周 06b/06c 讲解; 第 7、8 周复用。
"""

import hashlib
from dataclasses import dataclass, field

from framework.parsing import Section

RECURSIVE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ". ", "，", ", ", " ", ""]


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def fixed_size_split(text: str, size: int, overlap: int = 0) -> list[str]:
    """Cut every `size` chars; each chunk starts `size - overlap` chars after the previous one."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    return [text[i : i + size] for i in range(0, max(len(text) - overlap, 1), step)]


def paragraph_split(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n") if p.strip()]


def _split_keep_separator(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    parts = text.split(separator)
    return [p + separator for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def recursive_split(
    text: str, size: int, overlap: int = 0, separators: list[str] = RECURSIVE_SEPARATORS
) -> list[str]:
    """Split on the coarsest separator that exists, merge small pieces up to `size`, recurse on pieces still too long.

    Overlap is built from whole pieces (sentences / clauses) at the end of the previous chunk, so the
    overlapping part is never a half sentence.
    """
    if len(text) <= size:
        return [text] if text.strip() else []
    separator = next((s for s in separators if s and s in text), "")
    finer = (
        separators[separators.index(separator) + 1 :]
        if separator in separators
        else [""]
    )
    pieces: list[str] = []
    for piece in _split_keep_separator(text, separator):
        pieces.extend(
            recursive_split(piece, size, 0, finer) if len(piece) > size else [piece]
        )

    chunks, current = [], []
    for piece in pieces:
        if current and sum(map(len, current)) + len(piece) > size:
            chunks.append("".join(current))
            tail, tail_len = [], 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev)
            current = tail if tail_len + len(piece) <= size else []
        current.append(piece)
    if current:
        chunks.append("".join(current))
    return [c.strip() for c in chunks if c.strip()]


def split_table(text: str, size: int) -> list[str]:
    """Keep a table whole when it fits; otherwise split by rows and repeat the header in every piece."""
    if len(text) <= size:
        return [text]
    lines = text.split("\n")
    is_markdown = len(lines) > 1 and lines[1].startswith("|---")
    header = lines[:2] if is_markdown else []
    rows = lines[2:] if is_markdown else lines
    pieces, current = [], []
    for row in rows:
        if current and len("\n".join(header + current + [row])) > size:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        pieces.append("\n".join(header + current))
    return pieces


def _chunk_id(metadata: dict, index: int, text: str) -> str:
    key = f"{metadata.get('source')}|{metadata.get('section')}|{metadata.get('page')}|{index}|{text}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def chunk_sections(
    sections: list[Section],
    method: str = "recursive",
    size: int = 300,
    overlap: int = 50,
    with_header: bool = True,
) -> list[Chunk]:
    """Turn sections into chunks, carrying source / page / section metadata into every chunk.

    with_header=True prefixes each chunk with "[source | section]" so a chunk cut out of context still says
    what it is about (a cheap form of contextual chunk header).
    Sections flagged needs_ocr (scanned pages) produce no chunks; callers should report them.
    """
    chunks = []
    for section in sections:
        if section.metadata.get("needs_ocr") or not section.text.strip():
            continue
        if section.metadata.get("kind") == "table":
            pieces = split_table(section.text, size)
        elif method == "fixed":
            pieces = fixed_size_split(section.text, size, overlap)
        elif method == "paragraph":
            pieces = paragraph_split(section.text)
        elif method == "recursive":
            pieces = recursive_split(section.text, size, overlap)
        else:
            raise ValueError(f"unknown method: {method}")
        for index, piece in enumerate(pieces):
            header = (
                f"[{section.metadata.get('source')} | {section.metadata.get('section')}]\n"
                if with_header
                else ""
            )
            metadata = {
                **section.metadata,
                "chunk_index": index,
                "method": method,
                "size": size,
                "overlap": overlap,
            }
            chunks.append(
                Chunk(_chunk_id(metadata, index, piece), header + piece, metadata)
            )
    return chunks


def parent_child_chunks(
    sections: list[Section], child_size: int = 120, parent_size: int = 800
) -> tuple[list[Chunk], dict[str, str]]:
    """Small child chunks for retrieval, each pointing to a larger parent chunk that is returned to the LLM.

    Returns (children, parents) where parents maps parent_id -> parent text.
    """
    parents: dict[str, str] = {}
    children: list[Chunk] = []
    for parent in chunk_sections(sections, "recursive", parent_size, 0):
        parents[parent.id] = parent.text
        section = Section(parent.text, parent.metadata)
        for child in chunk_sections(
            [section], "recursive", child_size, 0, with_header=False
        ):
            child.metadata["parent_id"] = parent.id
            child.id = _chunk_id(
                child.metadata, child.metadata["chunk_index"], parent.id + child.text
            )
            children.append(child)
    return children, parents
