"""
framework/rerank.py - Rerank(重排序)调用: 百炼 qwen3-vl-rerank, DashScope 原生接口

qwen3-vl-rerank 是唯一有免费额度的 rerank 模型, 只能走原生接口(多模态 rerank 不支持 OpenAI 兼容接口)。
它对每个 (query, document) 单独打分: 同一个文档换一批同伴, 分数不变(10c 探测过), 所以可以按 (instruct, query, doc) 缓存,
先对 top-20 打分, 再截出 top-10 的重排结果, 不用重复花钱。
"""

import hashlib
import json
import os
import threading
from pathlib import Path

import httpx

RERANK_MODEL = "qwen3-vl-rerank"
MAX_DOCS_PER_CALL = 100  # qwen3-vl-rerank: at most 100 text documents per request
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "rerank"
_URL = (
    f"{os.environ.get('API_HOST', '')}/api/v1/services/rerank/text-rerank/text-rerank"
)

usage_tokens = {"total": 0, "calls": 0}
_LOCK = (
    threading.Lock()
)  # the JSON cache file is read and rewritten whole; LCEL batch() calls from threads


def _call(query: str, documents: list[str], model: str, instruct: str | None):
    parameters = {"return_documents": False}
    if instruct:
        parameters["instruct"] = instruct
    payload = {
        "model": model,
        "input": {
            "query": {"text": query},
            "documents": [{"text": d} for d in documents],
        },
        "parameters": parameters,
    }
    resp = httpx.post(
        _URL,
        headers={"Authorization": f"Bearer {os.environ['BEIJING_API_KEY']}"},
        json=payload,
        timeout=httpx.Timeout(120.0, connect=10.0),
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    usage_tokens["total"] += data.get("usage", {}).get("total_tokens", 0)
    usage_tokens["calls"] += 1
    scores = [0.0] * len(documents)
    for item in data["output"]["results"]:
        scores[item["index"]] = item["relevance_score"]
    return scores


def _key(instruct: str | None, query: str, doc: str) -> str:
    raw = json.dumps([instruct or "", query, doc], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _load_cache(model: str) -> dict:
    cache_file = CACHE_DIR / f"{model}.json"
    if not cache_file.exists():
        return {}
    return json.loads(cache_file.read_text(encoding="utf-8"))


def uncached_pairs(
    pairs: list[tuple[str, str]], instruct: str | None = None, model: str = RERANK_MODEL
) -> int:
    """How many distinct (query, doc) pairs would actually be billed; for ensure_quota estimates."""
    cache = _load_cache(model)
    return len({_key(instruct, q, d) for q, d in pairs} - cache.keys())


def rerank_scores(
    query: str,
    documents: list[str],
    instruct: str | None = None,
    model: str = RERANK_MODEL,
) -> list[float]:
    """Relevance score for each document (same order as given), with a per-model disk cache.

    Scores are only comparable within one model (and one instruct); 0.5 is not "half relevant".
    """
    with _LOCK:
        return _rerank_scores(query, documents, instruct, model)


def _rerank_scores(query, documents, instruct, model):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{model}.json"
    cache = _load_cache(model)

    def key(doc: str) -> str:
        return _key(instruct, query, doc)

    missing = [d for d in dict.fromkeys(documents) if key(d) not in cache]
    for start in range(0, len(missing), MAX_DOCS_PER_CALL):
        batch = missing[start : start + MAX_DOCS_PER_CALL]
        cache.update(
            {key(d): s for d, s in zip(batch, _call(query, batch, model, instruct))}
        )
    if missing:
        cache_file.write_text(json.dumps(cache), encoding="utf-8")
    return [cache[key(d)] for d in documents]
