"""
tasks.py - 长任务(17c): 提交后在后台跑第 15 周的 AgentRuntime, 进度全部写进事件日志, SSE 只负责读日志

执行和连接分开: 任务由线程池里的 worker 跑, 和哪个 HTTP 连接都没有关系。客户端断开不影响任务;
重连时带上次收到的事件 id(Last-Event-ID), 从日志里接着读, 不丢也不重复。

对客户端公开的事件(PUBLIC_EVENTS): status / model_start / model_end / tool_start / step / token / budget_exceeded /
cancel_requested / resume / failure / result / end。
end 永远是一个任务的最后一个事件(带最终状态), SSE 读到它才结束, 所以 result 一定在 end 之前送到。运行时内部的 error 事件(异常的 repr, 可能带内部细节)不推送,
改由 failure 事件给出分类后的错误(和 17a 的 problem type 一致)。
"""

import sqlite3
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError

from framework.harness import AgentRuntime, Budget, TaskStore
from framework.lc import is_transient_model_error

from .core import parse_evidence
from .repos import RepoService

TERMINAL = frozenset({"succeeded", "failed", "cancelled", "stopped", "interrupted"})
PUBLIC_EVENTS = frozenset(
    {
        "status",
        "model_start",
        "model_end",
        "tool_start",
        "step",
        "token",
        "budget_exceeded",
        "cancel_requested",
        "resume",
        "failure",
        "result",
        "interrupt",
        "decision",
        "end",
    }
)
DEFAULT_BUDGET = Budget(max_model_calls=12, max_seconds=600, max_repeats=3)


class TaskNotFound(Exception):
    pass


class TaskConflict(Exception):
    """The task is not in a state that accepts this command (e.g. a decision while it is running)."""


def classify(exc: Exception) -> dict:
    if isinstance(exc, (ModelConnectionError, ModelRateLimitError)):
        if is_transient_model_error(exc):
            return {
                "error_type": "model-unavailable",
                "detail": "The model could not be reached after retries.",
            }
        return {
            "error_type": "model-quota-exhausted",
            "detail": "The configured model has no quota left.",
        }
    return {
        "error_type": "internal-error",
        "detail": "Unexpected error while running the task.",
    }


class TaskService:
    """agent_factory(index, checkpointer=...) -> compiled graph (the composition root decides the model)."""

    def __init__(
        self,
        store: TaskStore,
        checkpoint_path: Path,
        repos: RepoService,
        agent_factory: Callable,
        workers: int = 4,
        budget: Budget = DEFAULT_BUDGET,
    ):
        self.store = store
        self.checkpoint_path = checkpoint_path
        self.repos = repos
        self.agent_factory = agent_factory
        self.budget = budget
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix="task")
        self.claim_lock = threading.Lock()
        self.resuming: set[str] = set()
        self.meta = sqlite3.connect(store_path(store), check_same_thread=False)
        self.meta_lock = threading.Lock()
        with self.meta_lock, self.meta:
            self.meta.execute(
                "CREATE TABLE IF NOT EXISTS task_meta (task_id TEXT PRIMARY KEY, repo_id TEXT)"
            )

    def submit(self, repo_id: str, question: str) -> dict:
        index = self.repos.index(repo_id)
        task_id = uuid.uuid4().hex
        self.store.create(task_id, question)
        with self.meta_lock, self.meta:
            self.meta.execute("INSERT INTO task_meta VALUES (?, ?)", (task_id, repo_id))
        self.executor.submit(self._run, task_id, index)
        return self.get(task_id)

    def get(self, task_id: str) -> dict:
        try:
            task = self.store.get(task_id)
        except KeyError as e:
            raise TaskNotFound(task_id) from e
        with self.meta_lock:
            row = self.meta.execute(
                "SELECT repo_id FROM task_meta WHERE task_id = ?", (task_id,)
            ).fetchone()
        return {
            "id": task_id,
            "repo_id": row[0] if row else None,
            "question": task["question"],
            "status": task["status"],
            "result": task["result"],
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
        }

    def cancel(self, task_id: str) -> dict:
        with self.claim_lock:
            status = self.get(task_id)["status"]
            if status not in TERMINAL:
                self.store.request_cancel(task_id)
            # no worker is running a task that waits for a decision, so nobody else will write its end event
            if status == "awaiting_input" and task_id not in self.resuming:
                self.store.log(task_id, "end", status="cancelled")
        return self.get(task_id)

    def decide(self, task_id: str, decisions: list[dict]) -> dict:
        """The human decision for the pending interrupt, one per gated tool call, in order (week 13 13c format)."""
        with self.claim_lock:
            # check and claim in one step: two clients deciding at once must not resume the task twice
            task = self.get(task_id)
            if task["status"] != "awaiting_input" or task_id in self.resuming:
                state = "being resumed" if task_id in self.resuming else task["status"]
                raise TaskConflict(f"task {task_id} is {state}, not awaiting_input")
            expected = len(task["result"]["awaiting"][0]["action_requests"])
            if len(decisions) != expected:
                raise TaskConflict(
                    f"expected {expected} decision(s), got {len(decisions)}"
                )
            self.resuming.add(task_id)
        self.executor.submit(
            self._run, task_id, self.repos.index(task["repo_id"]), decisions
        )
        return task

    def events(self, task_id: str, after_id: int = 0) -> list[dict]:
        return [
            {k: v for k, v in e.items() if k not in ("pid", "run_id")}
            for e in self.store.events_after(task_id, after_id)
            if e["type"] in PUBLIC_EVENTS
        ]

    def _run(self, task_id: str, index, resume=None) -> None:
        try:
            if self.store.get(task_id)["status"] == "cancelled":  # while queued
                return
            self._run_agent(task_id, index, resume)
        finally:
            self.resuming.discard(task_id)
            status = self.store.get(task_id)["status"]
            if status != "awaiting_input":  # the stream stays open until the decision
                self.store.log(task_id, "end", status=status)

    def _run_agent(self, task_id: str, index, resume) -> None:
        runtime = AgentRuntime(
            self.store,
            lambda checkpointer: self.agent_factory(index, checkpointer=checkpointer),
            self.checkpoint_path,
            budget=self.budget,
        )
        try:
            report = runtime.run(task_id, stream_tokens=True, resume=resume)
        except Exception as e:  # noqa: BLE001 - the runtime already marked the task failed; tell the client why
            self.store.log(task_id, "failure", **classify(e))
            return
        if report.get("awaiting"):
            return
        answer = report.get("answer") or ""
        self.store.log(
            task_id,
            "result",
            answer=answer,
            evidence=[r.model_dump() for r in parse_evidence(answer)],
            stop_reason=report.get("stop_reason"),
            model_calls=report.get("model_calls"),
            tool_calls=[c["name"] for c in report.get("tool_calls_done", [])],
        )


def store_path(store: TaskStore) -> str:
    return store.conn.execute("PRAGMA database_list").fetchone()[2]
