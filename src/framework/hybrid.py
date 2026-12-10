"""
framework/hybrid.py - BM25 关键词检索 + dense 向量检索 + 两种融合(RRF / 加权分数)

BM25 用 rank_bm25(本地, 免费); 中文用 jieba 分词。分词方式决定 BM25 的效果, 所以 tokenize 提供几档, 10b 逐档对比。
融合函数只吃"每路的排名或分数", 不关心分数从哪来, 10c 的 rerank、10d 的多查询也能复用。
"""

import logging
import re

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from framework.consts import DEFAULT_EMBEDDING_MODEL
from framework.embeddings import embed_many

jieba.setLogLevel(logging.WARNING)

_EN_STOPWORDS_TEXT = (
    "a an the i my me you your we do does did how can could what which who is are was were be been to of in on "
    "for and or with from when it its by not no than then into there their this that these those why isn't "
    "should would will if so as at use using"
)
_ZH_STOPWORDS_TEXT = (
    "的 了 吗 呢 吧 是 在 和 与 或 有 没有 什么 怎么 怎么样 如何 哪些 哪个 哪种 为什么 可以 能 能不能 要 "
    "我 我们 你 它 这个 那个 一个 时 会 让 用 把 就 都 还 也 又 被 给 对 从 到"
)
EN_STOPWORDS = frozenset(_EN_STOPWORDS_TEXT.split())
ZH_STOPWORDS = frozenset(_ZH_STOPWORDS_TEXT.split())
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")
TOKENIZERS = ("whitespace", "word", "split", "split_stem")


def _stem(word: str) -> str:
    """Crude plural stripping (proxies -> proxy, timeouts -> timeout); enough to show what stemming buys."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str, mode: str = "split_stem") -> list[str]:
    """Tokenizers from naive to identifier-aware.

    whitespace: str.split(), punctuation stays glued ("httpx.Client(" is one token)
    word:       ASCII words (underscores kept, so HTTPX_LOG_LEVEL stays whole) + jieba for Chinese runs, stopwords out
    split:      word + the parts of camelCase / snake_case identifiers as extra tokens
                (ConnectTimeout -> connecttimeout, connect, timeout)
    split_stem: split + crude plural stripping
    """
    if mode == "whitespace":
        return text.lower().split()
    tokens = []
    for piece in _TOKEN_RE.findall(text):
        if "\u4e00" <= piece[0] <= "\u9fff":
            tokens += [w for w in jieba.lcut_for_search(piece) if w not in ZH_STOPWORDS]
            continue
        lower = piece.lower()
        if lower in EN_STOPWORDS:
            continue
        tokens.append(lower)
        if mode in ("split", "split_stem"):
            parts = [
                p.lower()
                for chunk in piece.split("_")
                for p in _CAMEL_RE.findall(chunk)
            ]
            if len(parts) > 1:
                tokens += parts
    if mode == "split_stem":
        tokens = [_stem(t) for t in tokens]
    return tokens


class BM25Index:
    def __init__(
        self,
        texts: list[str],
        mode: str = "split_stem",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.mode = mode
        self.bm25 = BM25Okapi([tokenize(t, mode) for t in texts], k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query, self.mode))


def dense_scores(
    texts: list[str], queries: list[str], model: str = DEFAULT_EMBEDDING_MODEL
) -> np.ndarray:
    """Cosine scores, shape (len(queries), len(texts)). One batch per side, so the embedding cache is read twice."""
    docs = np.array(embed_many(texts, model=model))
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    qs = np.array(embed_many(queries, model=model))
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    return qs @ docs.T


def top_indices(scores: np.ndarray, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def rrf(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d)), rank starting at 1.

    Only ranks are used, so scores on different scales (BM25 0-30, cosine 0-1) never need to be compared.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + weight / (k + rank)
    return sorted(fused, key=lambda d: -fused[d])


def weighted_fusion(
    score_lists: list[np.ndarray], weights: list[float], depth: int
) -> list[int]:
    """Min-max normalise each retriever's scores over its own top-`depth`, then take the weighted sum.

    A document outside one retriever's top-`depth` gets 0 from it. Normalisation is per query, so one query
    with a single strong BM25 hit and one with a flat BM25 distribution end up looking alike - a known weakness.
    """
    fused: dict[int, float] = {}
    for scores, weight in zip(score_lists, weights):
        top = top_indices(scores, depth)
        low, high = scores[top[-1]], scores[top[0]]
        span = (high - low) or 1.0
        for doc in top:
            fused[doc] = fused.get(doc, 0.0) + weight * (scores[doc] - low) / span
    return sorted(fused, key=lambda d: -fused[d])
