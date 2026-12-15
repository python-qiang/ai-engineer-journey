"""
embeddings.py - text embeddings with a per-model SQLite cache

Most models use the OpenAI-compatible /embeddings endpoint; the free qwen3-vl-embedding is only served by
DashScope's native multimodal-embedding endpoint, embed() switches automatically.
19c: EMBEDDING_BASE_URL (+ EMBEDDING_API_KEY) points at any other OpenAI-compatible /embeddings endpoint
(OpenAI, a local Ollama at http://localhost:11434/v1, ...); without it the endpoint is Bailian (API_HOST + BEIJING_API_KEY).
Cached vectors are reused, so reruns cost nothing and stay stable (cloud vectors vary slightly between calls).
"""

import logging
import os
import threading

import httpx

from ..config import CACHE_DIR
from .caching import VectorCache

logger = logging.getLogger(__name__)

# query and documents must use the same model (same vector space): changing it means re-embedding everything
EMBEDDING_MODEL = os.environ.get("DEFAULT_EMBEDDING_MODEL", "qwen3-vl-embedding")
_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
_CACHES: dict[str, VectorCache] = {}
_LOCK = threading.Lock()  # several request threads may embed at once


def _host() -> str:
    return os.environ.get("API_HOST", "")


def _headers() -> dict:
    key = os.environ.get(
        "EMBEDDING_API_KEY"
        if os.environ.get("EMBEDDING_BASE_URL")
        else "BEIJING_API_KEY"
    )
    if not key:
        raise RuntimeError(
            "no embedding API key (EMBEDDING_API_KEY or BEIJING_API_KEY)"
        )
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def is_multimodal_embedding(model: str) -> bool:
    """qwen3-vl-embedding & co. are not served by the OpenAI-compatible /embeddings endpoint (it returns 'url error')."""
    return "vl-embedding" in model or "multimodal-embedding" in model


def embed(texts: list[str], model: str = EMBEDDING_MODEL) -> list[list[float]]:
    """One request, one vector per text in input order. Raises RuntimeError on a non-200 response."""
    other = os.environ.get("EMBEDDING_BASE_URL")
    if other:
        url = other.rstrip("/") + "/embeddings"
        payload = {"model": model, "input": texts}
    elif is_multimodal_embedding(model):
        url = f"{_host()}/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
        payload = {"model": model, "input": {"contents": [{"text": t} for t in texts]}}
    else:
        url = f"{_host()}/compatible-mode/v1/embeddings"
        payload = {"model": model, "input": texts}
    resp = httpx.post(url, headers=_headers(), json=payload, timeout=_TIMEOUT)
    if resp.status_code != 200:
        logger.error(
            "Embedding API error: HTTP %d - %s", resp.status_code, resp.text[:200]
        )
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    items = data["output"]["embeddings"] if "output" in data else data["data"]
    # do not assume the response order matches the input order
    return [i["embedding"] for i in sorted(items, key=lambda i: i["index"])]


def _cache(model: str) -> VectorCache:
    if model not in _CACHES:
        stem = model.replace("/", "_").replace(":", "_")
        _CACHES[model] = VectorCache(CACHE_DIR / "embeddings" / f"{stem}.sqlite")
    return _CACHES[model]


def embed_many(
    texts: list[str], model: str = EMBEDDING_MODEL, batch_size: int = 10
) -> list[list[float]]:
    """Embed many texts with batching (keep batch_size <= 20, the documented cloud limit) and the disk cache."""
    with _LOCK:
        cache = _cache(model)

        def key(text: str) -> str:
            return f"None|{text}"  # "<dimensions>|<text>"; the product always uses the model's default size

        absent = set(cache.missing(key(t) for t in texts))
        missing = [t for t in dict.fromkeys(texts) if key(t) in absent]
        for i in range(0, len(missing), batch_size):
            batch = missing[i : i + batch_size]
            cache.update({key(t): v for t, v in zip(batch, embed(batch, model))})
        return [cache[key(t)] for t in texts]
