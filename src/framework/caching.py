"""
framework/caching.py - SQLite-backed caches (week 14, 14d)

VectorCache: embedding vectors keyed by text (or image hash). Replaces the per-model JSON files of weeks 5-13:
the qwen3-vl-embedding one reached ~140 MB and was rewritten in full after every new query.
On first open it imports the old JSON file once; the JSON file is left in place.

SqliteLLMCache: a LangChain BaseCache, so a chat model built with cache=SqliteLLMCache(path) returns the stored
generation for an identical (messages, model parameters) request instead of calling the API.
"""

import json
import sqlite3
import struct
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

from langchain_core.caches import BaseCache
from langchain_core.load import dumps, loads
from langchain_core.outputs import Generation


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}d", *vector)


def _unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{len(blob) // 8}d", blob))


class VectorCache:
    """Dict-like (in, [], update) over a SQLite table; doubles keep the vectors bit-identical to the JSON ones."""

    def __init__(self, path: Path, legacy_json: Path | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not path.exists()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        if fresh and legacy_json is not None and legacy_json.exists():
            self.update(json.loads(legacy_json.read_text(encoding="utf-8")))

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return (
                self._conn.execute(
                    "SELECT 1 FROM vectors WHERE key = ?", (key,)
                ).fetchone()
                is not None
            )

    def __getitem__(self, key: str) -> list[float]:
        with self._lock:
            row = self._conn.execute(
                "SELECT vector FROM vectors WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            raise KeyError(key)
        return _unpack(row[0])

    def missing(self, keys: Iterable[str]) -> list[str]:
        keys = list(dict.fromkeys(keys))
        with self._lock:
            found = set()
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                marks = ",".join("?" * len(chunk))
                found.update(
                    r[0]
                    for r in self._conn.execute(
                        f"SELECT key FROM vectors WHERE key IN ({marks})", chunk
                    )
                )
        return [k for k in keys if k not in found]

    def update(self, items: dict[str, list[float]]) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO vectors (key, vector) VALUES (?, ?)",
                [(k, _pack(v)) for k, v in items.items()],
            )

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]


class SqliteLLMCache(BaseCache):
    """Exact-match response cache for chat models. The key is LangChain's serialised prompt plus the model's
    parameter string, so a different model, temperature or tool list is a different entry."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS llm (prompt TEXT, llm TEXT, response TEXT, PRIMARY KEY (prompt, llm))"
        )
        self.hits = 0
        self.misses = 0

    def lookup(self, prompt: str, llm_string: str) -> Sequence[Generation] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response FROM llm WHERE prompt = ? AND llm = ?",
                (prompt, llm_string),
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return loads(row[0])

    def update(
        self, prompt: str, llm_string: str, return_val: Sequence[Generation]
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm (prompt, llm, response) VALUES (?, ?, ?)",
                (prompt, llm_string, dumps(list(return_val))),
            )

    def clear(self, **kwargs) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM llm")
