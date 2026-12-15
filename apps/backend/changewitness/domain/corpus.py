"""The built-in repository: httpx at a pinned tag (docs + CHANGELOG for search_docs, source for the call graph).

The clone goes to config.REPOS_DIR (not into the repository).
"""

import subprocess
from pathlib import Path

from ..config import REPOS_DIR
from .chunking import Chunk, chunk_sections
from .parsing import Section, parse_markdown

HTTPX_TAG = "0.29.0"
HTTPX_DIR = REPOS_DIR / f"httpx-{HTTPX_TAG}"

# English chunks: about 800 chars ~ 180-200 tokens (chosen by comparing 400 / 800 / 1200 on a dev split)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def ensure_repo() -> Path:
    """Shallow-clone the pinned httpx tag once."""
    if not (HTTPX_DIR / "CHANGELOG.md").exists():
        HTTPX_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "-c",
                "advice.detachedHead=false",
                "clone",
                "-q",
                "--depth",
                "1",
                "--branch",
                HTTPX_TAG,
                "https://github.com/encode/httpx.git",
                str(HTTPX_DIR),
            ],
            check=True,
        )
    return HTTPX_DIR


def doc_files() -> list[Path]:
    """All Markdown docs plus the CHANGELOG (the CHANGELOG holds the version history the docs do not)."""
    repo = ensure_repo()
    return sorted((repo / "docs").rglob("*.md")) + [repo / "CHANGELOG.md"]


def load_sections() -> list[Section]:
    sections = []
    repo = ensure_repo()
    for path in doc_files():
        for section in parse_markdown(path):
            section.metadata["source"] = str(path.relative_to(repo))
            sections.append(section)
    return sections


def build_chunks(size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    return chunk_sections(load_sections(), "recursive", size, overlap)
