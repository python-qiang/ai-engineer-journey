"""
rerank.py - LLM listwise rerank: a chat model orders all candidates in one call

Chosen over a dedicated rerank model when that model's free quota ran out; on the learning repo's eval set
it ranked as well (week 13 notes). Rankings are cached per (model, query, candidates) in a JSON file.
"""

import hashlib
import json
import re
import threading
import time

from ..config import CACHE_DIR
from .models import chat_model, is_transient_model_error

RERANK_DIR = CACHE_DIR / "rerank"
LISTWISE_SYSTEM = (
    '你是检索结果排序器。根据用户的问题, 把候选段落按"能否回答这个问题"从最相关到最不相关排序。'
    '只输出 JSON: {"ranking": [段落编号, ...]}, 必须包含全部编号, 每个编号出现一次。'
)
_LOCK = threading.Lock()  # the cache file is read and rewritten whole


def parse_ranking(raw: str, n: int) -> tuple[list[int], bool]:
    """Valid 0-based positions in order; ids the model left out are appended in first-stage order."""
    try:
        ids = json.loads(raw)["ranking"]
    except (json.JSONDecodeError, KeyError, TypeError):
        ids = [int(x) for x in re.findall(r"\d+", raw)]
    seen = []
    for i in ids:
        if isinstance(i, int) and 1 <= i <= n and i - 1 not in seen:
            seen.append(i - 1)
    return seen + [i for i in range(n) if i not in seen], len(seen) == n


def _key(query, documents, model):
    raw = json.dumps([model, query, documents], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_file(model):
    return RERANK_DIR / f"listwise_{model.replace('/', '_')}.json"


def _load(model) -> dict:
    path = _cache_file(model)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def is_cached(query: str, documents: list[str], model: str) -> bool:
    with _LOCK:
        return _key(query, documents, model) in _load(model)


def listwise_rerank(query: str, documents: list[str], model: str) -> list[int]:
    """Document positions, most relevant first."""
    key = _key(query, documents, model)
    with _LOCK:
        cached = _load(model).get(key)
    if cached is None:
        numbered = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(documents))
        llm = chat_model(model, temperature=0).bind(
            response_format={"type": "json_object"}
        )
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
        cached = reply.content
        with _LOCK:
            cache = _load(model)
            cache[key] = cached
            RERANK_DIR.mkdir(parents=True, exist_ok=True)
            _cache_file(model).write_text(
                json.dumps(cache, ensure_ascii=False), encoding="utf-8"
            )
    return parse_ranking(cached, len(documents))[0]
