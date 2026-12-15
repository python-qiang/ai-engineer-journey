"""VectorCache: embedding vectors keyed by text in SQLite (one file per model)."""

import sqlite3
import struct
import threading
from collections.abc import Iterable
from pathlib import Path


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}d", *vector)


def _unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{len(blob) // 8}d", blob))


class VectorCache:
    """Dict-like (in, [], update) over a SQLite table; doubles keep the vectors bit-identical."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )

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
