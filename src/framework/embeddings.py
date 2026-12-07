"""
framework/embeddings.py - 统一的 embedding 调用函数

本地 Ollama 和云端百炼都走 OpenAI 兼容的 /embeddings 接口, 只换 url 和 model.
Embedding 一次请求返回完整向量, 没有 stream.
"""

import json
import logging
import os
from pathlib import Path

import httpx

from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
)

logger = logging.getLogger(__name__)

API_KEY = os.environ.get("BEIJING_API_KEY")
if not API_KEY:
    raise RuntimeError("BEIJING_API_KEY 未设置, 请确认 direnv 已加载")


def embed(
    texts: list[str] | str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    url: str = beijing_openai_embedding_http_api_url,
    dimensions: int | None = None,
) -> tuple[list[list[float]], dict | None]:
    """Convert texts to embedding vectors.

    Args:
        texts: one string or a list of strings (cloud batch limit: 20 for qwen3.7-text-embedding*)
        model: embedding model name
        url: full /embeddings endpoint (cloud or local Ollama)
        dimensions: output vector size; None = model default. Only valid for models that support it

    Returns:
        (vectors, usage) tuple:
            vectors: list[list[float]] - one vector per input, in input order
            usage: dict | None - token statistics

    Raises:
        RuntimeError: on non-200 response, with the API error code and message
    """
    headers = {"Content-Type": "application/json"}
    # Local Ollama needs no auth; any remote (cloud) endpoint needs the API key.
    is_local = "localhost" in url or "127.0.0.1" in url
    if not is_local:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {"model": model, "input": texts}
    if dimensions is not None:
        payload["dimensions"] = dimensions

    logger.debug("embed: model=%s, url=%s", model, url[:40])

    resp = httpx.post(url, headers=headers, json=payload, timeout=httpx.Timeout(60.0, connect=10.0))

    if resp.status_code != 200:
        try:
            error = resp.json().get("error", {})
            detail = f"{error.get('code')}: {error.get('message')}"
        except ValueError:
            detail = resp.text[:200]
        logger.error("Embedding API error: HTTP %d - %s", resp.status_code, detail)
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")

    data = resp.json()
    # Do not assume response order matches input order; sort by index.
    items = sorted(data["data"], key=lambda item: item["index"])
    vectors = [item["embedding"] for item in items]

    return vectors, data.get("usage")


CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "embeddings"


def embed_many(
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    url: str = beijing_openai_embedding_http_api_url,
    dimensions: int | None = None,
    batch_size: int = 10,
) -> list[list[float]]:
    """Embed many texts with batching and a per-model disk cache.

    Cached vectors are reused, so reruns cost nothing and stay stable (cloud vectors vary slightly between calls).
    The cache lives in <repo>/.cache/embeddings/ (gitignored).

    Args:
        batch_size: texts per request; keep <= 20 (cloud documented limit)

    Returns:
        One vector per input text, in input order.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{model.replace('/', '_').replace(':', '_')}.json"
    cache: dict[str, list[float]] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    )

    def key(text: str) -> str:
        return f"{dimensions}|{text}"

    missing = [t for t in dict.fromkeys(texts) if key(t) not in cache]
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        vectors, _ = embed(batch, model=model, url=url, dimensions=dimensions)
        cache.update({key(t): v for t, v in zip(batch, vectors)})
    if missing:
        cache_file.write_text(json.dumps(cache), encoding="utf-8")

    return [cache[key(t)] for t in texts]
