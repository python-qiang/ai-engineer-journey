"""
tasks.py - 长任务: 提交后在后台跑 AgentRuntime, 进度全部写进事件日志, SSE 只负责读日志

执行和连接分开: 任务由线程池里的 worker 跑, 和哪个 HTTP 连接都没有关系。客户端断开不影响任务;
重连时带上次收到的事件 id(Last-Event-ID), 从日志里接着读, 不丢也不重复。

对客户端公开的事件(PUBLIC_EVENTS): status / model_start / model_end / tool_start / step / token / budget_exceeded /
cancel_requested / resume / failure / result / end。
end 永远是一个任务的最后一个事件(带最终状态), SSE 读到它才结束, 所以 result 一定在 end 之前送到。运行时内部的 error 事件(异常的 repr, 可能带内部细节)不推送,
改由 failure 事件给出分类后的错误(和 HTTP 错误的 problem type 一致)。
"""

import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError

from ..agent.models import is_transient_model_error
from ..domain.answer import parse_evidence
from .feedback import FeedbackStore
from .harness import AgentRuntime, Budget, TaskStore
from .repos import RepoService, check_evidence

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


class Overloaded(Exception):
    """Too much queued work, or the service is shutting down (-> 503 + Retry-After)."""

    def __init__(self, detail: str, retry_after: int):
        super().__init__(detail)
        self.retry_after = retry_after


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
        max_queue: int = 16,
        budget: Budget = DEFAULT_BUDGET,
        usage_hook: Callable | None = None,
    ):
        """usage_hook(owner, tokens) is called after every run with the model tokens that run spent (17e)."""
        self.store = store
        self.checkpoint_path = checkpoint_path
        self.repos = repos
        self.agent_factory = agent_factory
        self.budget = budget
        self.usage_hook = usage_hook
        self.workers, self.max_queue = workers, max_queue
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix="task")
        # 17f: jobs submitted but not finished (queued + running), and the shutdown flag the runtime checks between steps
        self.inflight, self.running = 0, 0
        self.count_lock = threading.Lock()
        self.stopping = threading.Event()
        self.claim_lock = threading.Lock()
        self.resuming: set[str] = set()
        self.meta = sqlite3.connect(store_path(store), check_same_thread=False)
        self.feedback = FeedbackStore(Path(store_path(store)))
        self.meta_lock = threading.Lock()
        with self.meta_lock, self.meta:
            self.meta.execute(
                "CREATE TABLE IF NOT EXISTS task_meta (task_id TEXT PRIMARY KEY, repo_id TEXT, owner TEXT)"
            )
            columns = [r[1] for r in self.meta.execute("PRAGMA table_info(task_meta)")]
            if "owner" not in columns:  # databases created before 17e
                self.meta.execute("ALTER TABLE task_meta ADD COLUMN owner TEXT")
            if (
                "parent_id" not in columns
            ):  # regenerate / edit link a task to the one it replaces (18c)
                self.meta.execute("ALTER TABLE task_meta ADD COLUMN parent_id TEXT")

    def _schedule(self, task_id: str, index, resume=None) -> None:
        with self.count_lock:
            self.inflight += 1
        future = self.executor.submit(self._run, task_id, index, resume)
        future.add_done_callback(lambda _: self._done())

    def _done(self) -> None:
        with self.count_lock:
            self.inflight -= 1

    def check_capacity(self) -> None:
        if self.stopping.is_set():
            raise Overloaded(
                "the service is shutting down; retry on the new instance", 5
            )
        if self.inflight >= self.workers + self.max_queue:
            raise Overloaded(
                f"{self.inflight} tasks queued or running (capacity {self.workers} + {self.max_queue} queued)",
                10,
            )

    def readiness(self) -> dict:
        with self.count_lock:
            inflight, running = self.inflight, self.running
        return {
            "ready": not self.stopping.is_set()
            and inflight < self.workers + self.max_queue,
            "stopping": self.stopping.is_set(),
            "running": running,
            "queued": inflight - running,
            "workers": self.workers,
            "max_queue": self.max_queue,
        }

    def recover(self) -> list[str]:
        """At startup: tasks a dead process left behind (running -> interrupted) and tasks still queued (pending)
        run again; the runtime resumes them from their checkpoint. awaiting_input ones keep waiting."""
        # single instance, just started: nothing can be running yet, whatever pid the store recorded (17f: pids repeat
        # in containers). Several instances on one store would need instance ids and leases instead
        self.store.recover_orphans(alive=lambda pid: False)
        with self.meta_lock:
            rows = self.meta.execute(
                "SELECT task_id, repo_id FROM task_meta"
            ).fetchall()
        resumed = []
        for task_id, repo_id in rows:
            if self.store.get(task_id)["status"] in ("interrupted", "pending"):
                self.store.log(task_id, "recovered")
                self._schedule(task_id, self.repos.index(repo_id))
                resumed.append(task_id)
        return resumed

    def shutdown(self, grace: float) -> dict:
        """Stop taking work; running tasks stop at their next step boundary as interrupted (resumable), queued ones
        stay pending. Waits up to `grace` seconds; a model call in flight still has to return first."""
        self.stopping.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and self.running:
            time.sleep(0.05)
        return {"still_running": self.running}

    def submit(
        self,
        repo_id: str,
        question: str,
        owner: str = "anonymous",
        parent_id: str | None = None,
    ) -> dict:
        """parent_id: the task this one regenerates or edits; it must be the same owner's (else TaskNotFound)."""
        if parent_id is not None and self.get(parent_id)["owner"] != owner:
            raise TaskNotFound(parent_id)
        index = self.repos.index(repo_id)
        self.check_capacity()
        task_id = uuid.uuid4().hex
        self.store.create(task_id, question)
        with self.meta_lock, self.meta:
            self.meta.execute(
                "INSERT INTO task_meta (task_id, repo_id, owner, parent_id) VALUES (?, ?, ?, ?)",
                (task_id, repo_id, owner, parent_id),
            )
        self._schedule(task_id, index)
        return self.get(task_id)

    def list_for(self, owner: str | None, limit: int = 50) -> list[dict]:
        """Newest first; owner None = every owner (auth off)."""
        with self.meta_lock:
            ids = [
                r[0]
                for r in self.meta.execute(
                    "SELECT task_id FROM task_meta WHERE ? IS NULL OR owner = ? ORDER BY rowid DESC LIMIT ?",
                    (owner, owner, limit),
                )
            ]
        return [self.get(i) for i in ids]

    def result_event(self, task_id: str) -> dict | None:
        events = self.store.events_after(task_id, limit=None)
        return next((e for e in reversed(events) if e["type"] == "result"), None)

    def get(self, task_id: str) -> dict:
        try:
            task = self.store.get(task_id)
        except KeyError as e:
            raise TaskNotFound(task_id) from e
        with self.meta_lock:
            row = self.meta.execute(
                "SELECT repo_id, owner, parent_id FROM task_meta WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return {
            "id": task_id,
            "repo_id": row[0] if row else None,
            "owner": row[1] if row else None,
            "parent_id": row[2] if row else None,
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
        self._schedule(task_id, self.repos.index(task["repo_id"]), decisions)
        return task

    def active_count(self, owner: str) -> int:
        """Tasks of this owner that hold or wait for a worker."""
        with self.meta_lock:
            ids = [
                r[0]
                for r in self.meta.execute(
                    "SELECT task_id FROM task_meta WHERE owner = ?", (owner,)
                )
            ]
        return sum(
            1
            for i in ids
            if self.store.get(i)["status"] in ("pending", "running", "cancelling")
        )

    def events(self, task_id: str, after_id: int = 0) -> list[dict]:
        return [
            {k: v for k, v in e.items() if k not in ("pid", "run_id")}
            for e in self.store.events_after(task_id, after_id)
            if e["type"] in PUBLIC_EVENTS
        ]

    def _run(self, task_id: str, index, resume=None) -> None:
        before = self.store.last_event_id(task_id)
        with self.count_lock:
            self.running += 1
        try:
            if self.store.get(task_id)["status"] == "cancelled":  # while queued
                return
            self._run_agent(task_id, index, resume)
        finally:
            with self.count_lock:
                self.running -= 1
            self.resuming.discard(task_id)
            if self.usage_hook is not None:
                spent = sum(
                    e["input_tokens"] + e["output_tokens"]
                    for e in self.store.events_after(task_id, before, limit=None)
                    if e["type"] == "model_end"
                )
                self.usage_hook(self.get(task_id)["owner"], spent)
            status = self.store.get(task_id)["status"]
            # awaiting_input: the stream stays open for the decision; interrupted: a new process resumes it
            if status not in (
                "awaiting_input",
                "interrupted",
            ):  # the stream stays open until the decision
                self.store.log(task_id, "end", status=status)

    def _run_agent(self, task_id: str, index, resume) -> None:
        runtime = AgentRuntime(
            self.store,
            lambda checkpointer: self.agent_factory(index, checkpointer=checkpointer),
            self.checkpoint_path,
            budget=self.budget,
        )
        try:
            report = runtime.run(
                task_id,
                stream_tokens=True,
                resume=resume,
                should_stop=self.stopping.is_set,
            )
        except Exception as e:  # noqa: BLE001 - the runtime already marked the task failed; tell the client why
            self.store.log(task_id, "failure", **classify(e))
            return
        if report.get("awaiting") or self.store.get(task_id)["status"] == "interrupted":
            return
        answer = report.get("answer") or ""
        self.store.log(
            task_id,
            "result",
            answer=answer,
            evidence=[
                r.model_dump() for r in check_evidence(index, parse_evidence(answer))
            ],
            stop_reason=report.get("stop_reason"),
            model_calls=report.get("model_calls"),
            tool_calls=[c["name"] for c in report.get("tool_calls_done", [])],
        )


def store_path(store: TaskStore) -> str:
    return store.conn.execute("PRAGMA database_list").fetchone()[2]
