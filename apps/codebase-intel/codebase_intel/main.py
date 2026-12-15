"""
main.py - 组装根(composition root): 唯一知道"用哪个模型、哪个产品版本"的地方

启动(在 apps/codebase-intel 目录): uvicorn codebase_intel.main:app --host 127.0.0.1 --port 8017
签发 API Key: python -m codebase_intel.main issue-key <用户名> [admin], 明文只打印这一次。
添加网页登录用户(19a): python -m codebase_intel.main add-user <用户名> [admin], 密码从终端输入(不回显)或从 stdin 读一行。
默认要求 API Key; SERVICE_AUTH=off 只给本机实验用。仍然只监听 127.0.0.1: 没有 HTTPS, key 在网络上是明文。
换模型 / 换产品版本: 环境变量 PRODUCT_MODEL / PRODUCT_VERSION, 不用改其他文件。
"""

import getpass
import logging
import os
import secrets
import sys
from pathlib import Path

from .agent.graph import build_react_graph
from .agent.models import chat_model
from .agent.product import MAX_MODEL_CALLS, build_product
from .api.http import create_app
from .api.mcp import build_mcp
from .api.security import (
    Accounts,
    KeyStore,
    RateLimiter,
    Security,
    StreamTokens,
    UsageStore,
)
from .config import DATA_DIR
from .runtime import otel
from .runtime.actions import APPROVE_TOOLS, CommentStore, comment_tool
from .runtime.harness import TaskStore
from .runtime.repos import RepoIndex, RepoService, RepoStore, system_for, tools_for
from .runtime.service import ProductService
from .runtime.tasks import TaskService

MODEL = os.environ.get("PRODUCT_MODEL", "scnet/SCNet-Max")
VERSION = os.environ.get("PRODUCT_VERSION", "v2")
# SERVICE_AUTH=off only for local experiments; the default requires API keys
AUTH = os.environ.get("SERVICE_AUTH", "on") != "off"
CORS_ORIGINS = tuple(
    o
    for o in os.environ.get("SERVICE_CORS_ORIGINS", "http://localhost:3000").split(",")
    if o
)
MAX_BODY_BYTES = 64 * 1024
RATE_PER_MINUTE = int(os.environ.get("SERVICE_RATE_PER_MINUTE", "60"))
RATE_BURST = int(os.environ.get("SERVICE_RATE_BURST", "20"))
MCP_RATE_PER_MINUTE, MCP_RATE_BURST = (
    600,
    100,
)  # HTTP requests, about 3-4 per MCP tool call
DAILY_TOKENS = int(os.environ.get("SERVICE_DAILY_TOKENS", "300000"))
MAX_RUNNING = 2
# worker threads (model calls are I/O-bound), queued tasks beyond them, seconds a shutdown waits for running tasks
WORKERS = int(os.environ.get("SERVICE_WORKERS", "4"))
MAX_QUEUE = int(os.environ.get("SERVICE_MAX_QUEUE", "16"))
SHUTDOWN_GRACE = float(os.environ.get("SERVICE_SHUTDOWN_GRACE", "20"))


def real_service(model: str = MODEL, version: str = VERSION) -> ProductService:
    return ProductService(
        lambda: build_product(model, version=version), name=f"{version}@{model}"
    )


def repo_agent(model: str = MODEL, version: str = VERSION):
    def build(index: RepoIndex, checkpointer=None):
        return build_react_graph(
            chat_model(model, thinking=False),
            tools_for(index, version),
            system_prompt=system_for(index, version),
            max_model_calls=MAX_MODEL_CALLS,
            checkpointer=checkpointer,
        )

    return build


def task_agent(comments: CommentStore, model: str = MODEL, version: str = VERSION):
    """Long tasks also get the side-effect tool; its calls stop for a human decision."""

    def build(index: RepoIndex, checkpointer=None):
        return build_react_graph(
            chat_model(model, thinking=False),
            [*tools_for(index, version), comment_tool(comments)],
            system_prompt=system_for(index, version),
            max_model_calls=MAX_MODEL_CALLS,
            checkpointer=checkpointer,
            approve_tools=APPROVE_TOOLS,
        )

    return build


SESSION_HOURS = float(os.environ.get("SERVICE_SESSION_HOURS", "8"))
LOGIN_PER_MINUTE, LOGIN_BURST = 10, 5
# signed-in browser users: a page view is about 5 backend calls (19a), so the API-key bucket (20 at once) ran out
# after 4 quick page views
SESSION_RATE_PER_MINUTE = int(os.environ.get("SERVICE_SESSION_RATE_PER_MINUTE", "300"))
SESSION_RATE_BURST = int(os.environ.get("SERVICE_SESSION_RATE_BURST", "60"))


def build_security(data_dir: Path) -> Security:
    secret = os.environ.get("SERVICE_STREAM_SECRET")
    return Security(
        keys=KeyStore(data_dir / "keys.sqlite"),
        limiter=RateLimiter(per_minute=RATE_PER_MINUTE, burst=RATE_BURST),
        usage=UsageStore(data_dir / "usage.sqlite"),
        # without a configured secret, stream tokens only survive until the process restarts (they live 60 s anyway)
        streams=StreamTokens(secret.encode() if secret else secrets.token_bytes(32)),
        daily_tokens=DAILY_TOKENS,
        max_running=MAX_RUNNING,
        mcp_limiter=RateLimiter(per_minute=MCP_RATE_PER_MINUTE, burst=MCP_RATE_BURST),
        accounts=Accounts(
            data_dir / "accounts.sqlite", session_ttl=int(SESSION_HOURS * 3600)
        ),
        login_limiter=RateLimiter(per_minute=LOGIN_PER_MINUTE, burst=LOGIN_BURST),
        session_limiter=RateLimiter(
            per_minute=SESSION_RATE_PER_MINUTE, burst=SESSION_RATE_BURST
        ),
    )


def build_app(
    model: str = MODEL,
    version: str = VERSION,
    data_dir: Path = DATA_DIR,
    auth: bool = AUTH,
    *,
    service: ProductService | None = None,
    repo_builder=None,
    task_builder=None,
):
    """service / repo_builder / task_builder replace the real-model pieces (testing.fake_app passes scripted ones)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    # 19e: before the app exists, so FastAPI's own HTTP spans go to the same exporter (no-op without an endpoint)
    otel.configure()
    security = build_security(data_dir) if auth else None
    repos = RepoService(
        RepoStore(data_dir / "repos.sqlite"),
        repo_builder or repo_agent(model, version),
    )
    tasks = TaskService(
        TaskStore(data_dir / "tasks.sqlite", wal=True),
        data_dir / "checkpoints.sqlite",
        repos,
        task_builder
        or task_agent(CommentStore(data_dir / "comments.sqlite"), model, version),
        workers=WORKERS,
        max_queue=MAX_QUEUE,
        usage_hook=security.usage.add if security else None,
    )
    return create_app(
        service or real_service(model, version),
        repos,
        tasks,
        security=security,
        cors_origins=CORS_ORIGINS,
        max_body_size=MAX_BODY_BYTES,
        shutdown_grace=SHUTDOWN_GRACE,
        mcp=build_mcp(repos),
    )


def configure_logging() -> None:
    """uvicorn only sets up its own loggers; without this the JSON access lines (logger service.access) go nowhere."""
    logger = logging.getLogger("service")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


configure_logging()


def __getattr__(name: str):
    """`app` is built on first access (uvicorn codebase_intel.main:app), not on import: importing this module
    for build_app (tests, testing.fake_app) must not open the real data directory."""
    if name == "app":
        globals()["app"] = build_app()
        return globals()["app"]
    raise AttributeError(name)


if __name__ == "__main__":
    # python -m codebase_intel.main issue-key <owner> [admin]: prints the key once; only its hash is stored
    if sys.argv[1:2] == ["issue-key"]:
        role = "admin" if sys.argv[3:4] == ["admin"] else "user"
        print(KeyStore(DATA_DIR / "keys.sqlite").issue(sys.argv[2], role))
    # python -m codebase_intel.main add-user <username> [admin]: the password is read from the terminal without echo,
    # or as one line from stdin when piped (scripts, e2e); never from argv, which other users can see in `ps`
    elif sys.argv[1:2] == ["add-user"]:
        role = "admin" if sys.argv[3:4] == ["admin"] else "user"
        password = (
            getpass.getpass("password: ")
            if sys.stdin.isatty()
            else sys.stdin.readline().rstrip("\n")
        )
        Accounts(DATA_DIR / "accounts.sqlite").add_user(sys.argv[2], password, role)
        print(f"added {role} {sys.argv[2]}")
