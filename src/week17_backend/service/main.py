"""
main.py - 组装根(composition root): 唯一知道"用哪个模型、哪个产品版本"的地方

启动(在 src 目录): uvicorn week17_backend.service.main:app --host 127.0.0.1 --port 8017
签发 API Key: python -m week17_backend.service.main issue-key <用户名> [admin], 明文只打印这一次。
默认要求 API Key(17e); SERVICE_AUTH=off 只给 17a-17d 的本机实验用。仍然只监听 127.0.0.1: 没有 HTTPS, key 在网络上是明文。
换模型 / 换产品版本: 环境变量 PRODUCT_MODEL / PRODUCT_VERSION, 不用改其他文件。
"""

import logging
import os
import secrets
import sys
from pathlib import Path

from framework.harness import TaskStore
from framework.lc import chat_model
from week13_langgraph.react_graph import build_react_graph
from week16_evaluation.product import MAX_MODEL_CALLS, build_product

from .actions import APPROVE_TOOLS, CommentStore, comment_tool
from .api import create_app
from .core import ProductService
from .mcp_surface import build_mcp
from .repos import RepoIndex, RepoService, RepoStore, system_for, tools_for
from .security import KeyStore, RateLimiter, Security, StreamTokens, UsageStore
from .tasks import TaskService

MODEL = os.environ.get("PRODUCT_MODEL", "scnet/SCNet-Max")
VERSION = os.environ.get("PRODUCT_VERSION", "v2")
# 17e: SERVICE_AUTH=off only for local experiments (17a-17d); the default requires API keys
AUTH = os.environ.get("SERVICE_AUTH", "on") != "off"
CORS_ORIGINS = tuple(
    o
    for o in os.environ.get("SERVICE_CORS_ORIGINS", "http://localhost:3000").split(",")
    if o
)
MAX_BODY_BYTES = 64 * 1024
RATE_PER_MINUTE, RATE_BURST = 60, 20
MCP_RATE_PER_MINUTE, MCP_RATE_BURST = (
    600,
    100,
)  # 17g: HTTP requests, about 3-4 per MCP tool call
DAILY_TOKENS = int(os.environ.get("SERVICE_DAILY_TOKENS", "300000"))
MAX_RUNNING = 2
# 17f: worker threads (model calls are I/O-bound), queued tasks beyond them, seconds a shutdown waits for running tasks
WORKERS = int(os.environ.get("SERVICE_WORKERS", "4"))
MAX_QUEUE = int(os.environ.get("SERVICE_MAX_QUEUE", "16"))
SHUTDOWN_GRACE = float(os.environ.get("SERVICE_SHUTDOWN_GRACE", "20"))
DATA_DIR = Path(
    os.environ.get(
        "SERVICE_DATA_DIR",
        Path(__file__).resolve().parents[3] / "devenv_temp" / "service",
    )
)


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
    """Long tasks also get the side-effect tool; its calls stop for a human decision (17d)."""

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
    )


def build_app(
    model: str = MODEL,
    version: str = VERSION,
    data_dir: Path = DATA_DIR,
    auth: bool = AUTH,
):
    security = build_security(data_dir) if auth else None
    repos = RepoService(
        RepoStore(data_dir / "repos.sqlite"), repo_agent(model, version)
    )
    tasks = TaskService(
        TaskStore(data_dir / "tasks.sqlite", wal=True),
        data_dir / "checkpoints.sqlite",
        repos,
        task_agent(CommentStore(data_dir / "comments.sqlite"), model, version),
        workers=WORKERS,
        max_queue=MAX_QUEUE,
        usage_hook=security.usage.add if security else None,
    )
    return create_app(
        real_service(model, version),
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
app = build_app()

if __name__ == "__main__":
    # python -m week17_backend.service.main issue-key <owner> [admin]: prints the key once; only its hash is stored
    if sys.argv[1:2] == ["issue-key"]:
        role = "admin" if sys.argv[3:4] == ["admin"] else "user"
        print(KeyStore(DATA_DIR / "keys.sqlite").issue(sys.argv[2], role))
