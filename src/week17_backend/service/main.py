"""
main.py - 组装根(composition root): 唯一知道"用哪个模型、哪个产品版本"的地方

启动(在 src 目录): uvicorn week17_backend.service.main:app --host 127.0.0.1 --port 8017
只监听 127.0.0.1: 17a 还没有鉴权(17e 才加), 不能让局域网里的其他机器调用(会花模型额度、能读代码库)。
换模型 / 换产品版本: 环境变量 PRODUCT_MODEL / PRODUCT_VERSION, 不用改其他文件。
"""

import os
from pathlib import Path

from framework.harness import TaskStore
from framework.lc import chat_model
from week13_langgraph.react_graph import build_react_graph
from week16_evaluation.product import MAX_MODEL_CALLS, build_product

from .actions import APPROVE_TOOLS, CommentStore, comment_tool
from .api import create_app
from .core import ProductService
from .repos import RepoIndex, RepoService, RepoStore, system_for, tools_for
from .tasks import TaskService

MODEL = os.environ.get("PRODUCT_MODEL", "scnet/SCNet-Max")
VERSION = os.environ.get("PRODUCT_VERSION", "v2")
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


def build_app(model: str = MODEL, version: str = VERSION, data_dir: Path = DATA_DIR):
    repos = RepoService(
        RepoStore(data_dir / "repos.sqlite"), repo_agent(model, version)
    )
    tasks = TaskService(
        TaskStore(data_dir / "tasks.sqlite", wal=True),
        data_dir / "checkpoints.sqlite",
        repos,
        task_agent(CommentStore(data_dir / "comments.sqlite"), model, version),
    )
    return create_app(real_service(model, version), repos, tasks)


app = build_app()
