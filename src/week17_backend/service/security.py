"""
security.py - 服务的鉴权、权限、限流和用量(17e)

- API Key: 形如 cik_<key_id>_<secret>。只存 secret 的 SHA-256(secret 是 32 字节随机数, 不是用户密码,
  不需要 bcrypt 这类慢哈希); 校验用 hmac.compare_digest(比较耗时和内容无关, 防计时攻击)。明文只在签发时返回一次
- 角色: user 只能导入 GitHub 仓库; admin 还能导入本机目录(会读服务端磁盘)
- 限流分两种: 请求频率(令牌桶, 每个 key 一个桶) / 模型用量(每个 owner 每天的 token 上限 + 同时运行的任务数上限)。
  一次 Agent 运行几千到几万 token, 只按请求数限流挡不住花钱
- 浏览器的 EventSource 和 WebSocket 都不能自定义请求头, 所以流式接口另外接受一个短期的 stream token:
  用 key 换取, 只对一个任务有效, 60 秒过期, HMAC 签名(服务端不用存)
- 以上状态都在本进程内存或本机 SQLite, 只适合单实例; 多实例时令牌桶和用量要放到 Redis 一类的共享存储
"""

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Role = Literal["user", "admin"]


@dataclass(frozen=True)
class Principal:
    owner: str
    role: Role
    key_id: str


class AuthError(Exception):
    """Missing, malformed, unknown, revoked or expired credentials (-> 401)."""


class Forbidden(Exception):
    """Authenticated but not allowed (-> 403)."""


class RateLimited(Exception):
    def __init__(self, kind: str, detail: str, retry_after: int):
        super().__init__(detail)
        self.kind = kind
        self.retry_after = retry_after


class KeyStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS api_keys (key_id TEXT PRIMARY KEY, secret_hash TEXT, owner TEXT,"
                " role TEXT, revoked INTEGER DEFAULT 0, created REAL)"
            )

    def issue(self, owner: str, role: Role = "user") -> str:
        key_id, secret = secrets.token_hex(6), secrets.token_urlsafe(32)
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO api_keys VALUES (?, ?, ?, ?, 0, ?)",
                (key_id, _sha256(secret), owner, role, time.time()),
            )
        return f"cik_{key_id}_{secret}"

    def revoke(self, key_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE api_keys SET revoked = 1 WHERE key_id = ?", (key_id,)
            )

    def verify(self, token: str) -> Principal:
        parts = token.split("_", 2)
        if len(parts) != 3 or parts[0] != "cik":
            raise AuthError("malformed API key")
        _, key_id, secret = parts
        with self.lock:
            row = self.conn.execute(
                "SELECT secret_hash, owner, role, revoked FROM api_keys WHERE key_id = ?",
                (key_id,),
            ).fetchone()
        # compare against a dummy hash when the id is unknown, so both paths cost the same
        stored = row[0] if row else _sha256("unknown")
        if not hmac.compare_digest(stored, _sha256(secret)) or row is None:
            raise AuthError("invalid API key")
        if row[3]:
            raise AuthError("API key revoked")
        return Principal(owner=row[1], role=row[2], key_id=key_id)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class RateLimiter:
    """Token bucket per key: `burst` requests at once, refilled at `per_minute` / 60 per second."""

    def __init__(self, per_minute: int, burst: int):
        self.rate, self.burst = per_minute / 60, burst
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self.lock:
            tokens, last = self.buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.buckets[key] = (tokens, now)
                raise RateLimited(
                    "rate-limited",
                    f"more than {self.burst} requests in a burst; slow down",
                    max(1, int((1 - tokens) / self.rate) + 1),
                )
            self.buckets[key] = (tokens - 1, now)


class UsageStore:
    """Model tokens spent per owner per (UTC) day."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS usage (owner TEXT, day TEXT, tokens INTEGER, ts REAL)"
            )

    def add(self, owner: str, tokens: int) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO usage VALUES (?, ?, ?, ?)",
                (owner, _today(), tokens, time.time()),
            )

    def today(self, owner: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(tokens), 0) FROM usage WHERE owner = ? AND day = ?",
                (owner, _today()),
            ).fetchone()
        return row[0]


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _seconds_to_midnight() -> int:
    now = time.time()
    return int(86400 - now % 86400) + 1


class StreamTokens:
    """Short-lived, task-bound tokens for EventSource / WebSocket (no custom headers in browsers)."""

    def __init__(self, secret: bytes, ttl: int = 60):
        self.secret, self.ttl = secret, ttl

    def issue(self, task_id: str, owner: str) -> str:
        payload = base64.urlsafe_b64encode(
            json.dumps(
                {"t": task_id, "o": owner, "e": int(time.time()) + self.ttl}
            ).encode()
        ).decode()
        return f"{payload}.{self._sign(payload)}"

    def verify(self, token: str, task_id: str) -> str:
        payload, _, signature = token.partition(".")
        if not hmac.compare_digest(signature, self._sign(payload)):
            raise AuthError("invalid stream token")
        data = json.loads(base64.urlsafe_b64decode(payload))
        if data["t"] != task_id:
            raise AuthError("stream token is for another task")
        if data["e"] < time.time():
            raise AuthError("stream token expired")
        return data["o"]

    def _sign(self, payload: str) -> str:
        return hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()


@dataclass
class Security:
    keys: KeyStore
    limiter: RateLimiter
    usage: UsageStore
    streams: StreamTokens
    daily_tokens: int
    max_running: int
    # 17g: an MCP client sends 3-4 HTTP requests per tool call (initialize, initialized, tools/call, ...) and an agent
    # makes several tool calls per question, so MCP traffic gets its own, larger bucket
    mcp_limiter: RateLimiter | None = None

    def check_spend(self, principal: Principal, running: int) -> None:
        """Before starting model work: today's token quota and the number of tasks already running."""
        used = self.usage.today(principal.owner)
        if used >= self.daily_tokens:
            raise RateLimited(
                "token-quota-exhausted",
                f"used {used} of {self.daily_tokens} model tokens today",
                _seconds_to_midnight(),
            )
        if running >= self.max_running:
            raise RateLimited(
                "too-many-running-tasks",
                f"{running} tasks already running (limit {self.max_running})",
                10,
            )
