"""
framework/retrieval.py - 纯内存向量检索 + 基于 evidence(证据片段)的检索评测

InMemoryIndex 就是 05b 的暴力搜索, 改成用 Chunk 和矩阵运算; 第 7 周换成向量数据库后接口保持一致。
评测方法: 每个问题标注"答案所在的原文片段", 检索结果里出现这些片段就算命中, 和切分方式无关, 所以能横向比较不同的切分配置。
"""

import json
import re
from pathlib import Path

import numpy as np

from framework.chunking import Chunk
from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
)
from framework.embeddings import embed_many

QUESTIONS_PATH = (
    Path(__file__).resolve().parents[1] / "week06_chunking" / "data" / "questions.json"
)


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


class InMemoryIndex:
    """Brute-force cosine search over chunk embeddings held in a numpy matrix."""

    def __init__(
        self,
        chunks: list[Chunk],
        model: str = DEFAULT_EMBEDDING_MODEL,
        url: str = beijing_openai_embedding_http_api_url,
    ):
        self.chunks, self.model, self.url = chunks, model, url
        matrix = np.array(embed_many([c.text for c in chunks], model=model, url=url))
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def search(self, query: str, k: int = 5) -> list[tuple[float, Chunk]]:
        vector = np.array(embed_many([query], model=self.model, url=self.url)[0])
        scores = self.matrix @ (vector / np.linalg.norm(vector))
        order = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.chunks[i]) for i in order]


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def evidence_rank(question: dict, ranked_texts: list[str]) -> int | None:
    """Smallest k such that every evidence group appears (as a whole) in some chunk among the top k; None if never.

    Unanswerable questions (no evidence) return None and are excluded from retrieval metrics by callers.
    """
    groups = question["evidence"]
    if not groups:
        return None
    compact = [_compact(t) for t in ranked_texts]
    found_at = []
    for group in groups:
        needles = [_compact(s) for s in group]
        position = next(
            (i for i, text in enumerate(compact) if all(n in text for n in needles)),
            None,
        )
        if position is None:
            return None
        found_at.append(position + 1)
    return max(found_at)


def retrieval_metrics(
    questions: list[dict], ranked: dict[str, list[str]], ks=(1, 3, 5)
) -> dict:
    """hit@k and MRR over answerable questions. ranked maps question id -> retrieved chunk texts in order."""
    answerable = [q for q in questions if q["evidence"]]
    ranks = [evidence_rank(q, ranked[q["id"]]) for q in answerable]
    result = {
        f"hit@{k}": float(np.mean([r is not None and r <= k for r in ranks]))
        for k in ks
    }
    result["mrr"] = float(np.mean([1 / r if r else 0.0 for r in ranks]))
    result["misses@5"] = [
        q["id"] for q, r in zip(answerable, ranks) if r is None or r > 5
    ]
    return result
