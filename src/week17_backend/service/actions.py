"""
actions.py - 有副作用的工具(17d): 把分析结论作为评论发到一个代码评审(change)上, 必须人工批准

"发评论"在本项目里是假的: 只写进 SQLite 的 comments 表, 不连 Gerrit / GitHub。
要演示的是有副作用的工具在服务里怎么走: 模型提出调用 -> 图在 review 节点 interrupt() -> 任务进入 awaiting_input ->
人通过 WebSocket 或 REST 给出 approve / edit / reject -> 任务继续。
幂等键(第 15 周 15a)= 任务 id + 参数: 恢复时重做最后一步也不会发两条。
"""

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

APPROVE_TOOLS = frozenset({"post_review_comment"})


class CommentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    change: str = Field(description="代码评审的编号, 如 12345")
    comment: str = Field(min_length=1, max_length=4000, description="评论正文")


class CommentStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS comments (key TEXT PRIMARY KEY, task_id TEXT, change TEXT,"
                " comment TEXT, ts REAL)"
            )

    def post(self, task_id: str, change: str, comment: str) -> dict:
        key = hashlib.sha256(
            json.dumps([task_id, change, comment], ensure_ascii=False).encode()
        ).hexdigest()[:16]
        with self.lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO comments VALUES (?, ?, ?, ?, ?)",
                (key, task_id, change, comment, time.time()),
            )
        return {"posted": True, "comment_id": key, "duplicate": cur.rowcount == 0}

    def for_task(self, task_id: str) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT key, change, comment FROM comments WHERE task_id = ? ORDER BY ts",
                (task_id,),
            ).fetchall()
        return [{"comment_id": k, "change": c, "comment": m} for k, c, m in rows]


def comment_tool(store: CommentStore) -> StructuredTool:
    def post_review_comment(change: str, comment: str, config: RunnableConfig) -> str:
        task_id = config["configurable"]["thread_id"]
        return json.dumps(store.post(task_id, change, comment), ensure_ascii=False)

    return StructuredTool.from_function(
        func=post_review_comment,
        name="post_review_comment",
        description=(
            "把结论作为评论发到一个代码评审(change)上。有副作用, 会先交给用户批准;"
            " 只有用户明确要求发评论时才调用。"
        ),
        args_schema=CommentArgs,
    )
