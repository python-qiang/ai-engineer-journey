"""
framework/rerank.py - Rerank(重排序)调用: 百炼 qwen3-vl-rerank, DashScope 原生接口

qwen3-vl-rerank 是唯一有免费额度的 rerank 模型, 只能走原生接口(多模态 rerank 不支持 OpenAI 兼容接口)。
它对每个 (query, document) 单独打分: 同一个文档换一批同伴, 分数不变(10c 探测过), 所以可以按 (instruct, query, doc) 缓存,
先对 top-20 打分, 再截出 top-10 的重排结果, 不用重复花钱。

listwise_rerank: 让一个对话模型把候选一次排好序(10c Part D 的做法)。qwen3-vl-rerank 免费额度快用完时(第 13 周)
codebase_tools.search_docs 改用它, 选型见 week13 notes。
"""

import hashlib
import json
import os
import re
import threading
import time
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


LISTWISE_SYSTEM = (
    '你是检索结果排序器。根据用户的问题, 把候选段落按"能否回答这个问题"从最相关到最不相关排序。'
    '只输出 JSON: {"ranking": [段落编号, ...]}, 必须包含全部编号, 每个编号出现一次。'
)
listwise_stats = {"calls": 0, "incomplete": 0, "input_tokens": 0, "output_tokens": 0}


def parse_ranking(raw: str, n: int) -> tuple[list[int], bool]:
    """Valid 0-based positions in order; ids the model left out are appended in first-stage order (week 10 10c)."""
    try:
        ids = json.loads(raw)["ranking"]
    except (json.JSONDecodeError, KeyError, TypeError):
        ids = [int(x) for x in re.findall(r"\d+", raw)]
    seen = []
    for i in ids:
        if isinstance(i, int) and 1 <= i <= n and i - 1 not in seen:
            seen.append(i - 1)
    return seen + [i for i in range(n) if i not in seen], len(seen) == n


def _listwise_key(query, documents, model):
    raw = json.dumps([model, query, documents], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _listwise_cache_file(model):
    return CACHE_DIR / f"listwise_{model.replace('/', '_')}.json"


def listwise_uncached(pairs: list[tuple[str, list[str]]], model: str) -> int:
    """How many (query, candidates) rankings would actually call the model; for ensure_quota estimates."""
    path = _listwise_cache_file(model)
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return sum(1 for q, docs in pairs if _listwise_key(q, docs, model) not in cache)


def listwise_rerank(query: str, documents: list[str], model: str) -> list[int]:
    """LLM listwise rerank (week 10 10c Part D): returns document positions, most relevant first.

    The fallback when qwen3-vl-rerank's free quota runs low; cached per (model, query, documents)."""
    from framework.lc import chat_model

    key = _listwise_key(query, documents, model)
    cache_file = _listwise_cache_file(model)
    with _LOCK:
        cache = (
            json.loads(cache_file.read_text(encoding="utf-8"))
            if cache_file.exists()
            else {}
        )
    if key not in cache:
        numbered = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(documents))
        llm = chat_model(model, temperature=0).bind(
            response_format={"type": "json_object"}
        )
        from framework.lc import is_transient_model_error

        prompt = [
            ("system", LISTWISE_SYSTEM),
            ("user", f"问题: {query}\n\n候选段落:\n\n{numbered}"),
        ]
        for attempt in range(5):
            try:
                reply = llm.invoke(prompt)
                break
            except Exception as e:
                if attempt == 4 or not is_transient_model_error(e):
                    raise
                time.sleep(10 * 2**attempt)
        usage = reply.usage_metadata or {}
        listwise_stats["calls"] += 1
        listwise_stats["input_tokens"] += usage.get("input_tokens", 0)
        listwise_stats["output_tokens"] += usage.get("output_tokens", 0)
        with _LOCK:
            cache = (
                json.loads(cache_file.read_text(encoding="utf-8"))
                if cache_file.exists()
                else {}
            )
            cache[key] = reply.content
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(cache, ensure_ascii=False), encoding="utf-8"
            )
    order, complete = parse_ranking(cache[key], len(documents))
    if not complete:
        listwise_stats["incomplete"] += 1
    return order
