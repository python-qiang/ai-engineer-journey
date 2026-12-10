"""
week10_advanced_rag/corpus.py - 第 10 周共用的 httpx 语料: 下载固定版本、解析、切分、加载题目

源码只 clone 到 devenv_temp/references/repos/(不入库); 仓库里只有这个脚本和自己写的题目。
版本和本项目 venv 里装的 httpx 一致(0.29.0), 文档和代码对得上。
"""

import json
import subprocess
from pathlib import Path

from framework.chunking import Chunk, chunk_sections
from framework.parsing import Section, parse_markdown

ROOT = Path(__file__).resolve().parents[2]
HTTPX_TAG = "0.29.0"
HTTPX_DIR = ROOT / "devenv_temp" / "references" / "repos" / f"httpx-{HTTPX_TAG}"
QUESTIONS_PATH = Path(__file__).resolve().parent / "data" / "httpx_questions.json"

# English chunks: about 800 chars ~ 180-200 tokens. Chosen in 10a by comparing 400 / 800 / 1200 on the dev split.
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


def load_questions(split: str | None = None) -> list[dict]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    return [q for q in questions if split is None or q["split"] == split]
