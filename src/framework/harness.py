"""Agent Runtime pieces around a LangGraph agent (week 15): task lifecycle, event log, checkpoint resume, cancel.

The graph itself is unchanged (any compiled graph with a `messages` state, e.g. week13 react_graph); this module only
wraps it:

    TaskStore      SQLite tables `tasks` (status machine) and `events` (append-only log)
    AgentRuntime   run(task_id): start or resume from the LangGraph checkpoint with the same thread_id,
                   log every model / tool start and end (callbacks) and every checkpointed step (stream updates),
                   check the cancel flag between steps, and end with a report of what was done and what was not

Cancellation is cooperative: the flag is read after each step, so a model call already in flight finishes first.
"""

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

STATUSES = (
    "pending",
    "running",
    "cancelling",
    "cancelled",
    "succeeded",
    "failed",
    "interrupted",
)
TRANSITIONS = {
    "pending": {"running", "cancelled"},
    "running": {"succeeded", "failed", "cancelling", "interrupted"},
    # the cancel can arrive during the last step: the run then ends normally
    "cancelling": {"cancelled", "succeeded", "failed", "interrupted"},
    # interrupted = the owner process died; failed = an error ended the run. Both can be resumed
    "interrupted": {"running", "cancelled"},
    "failed": {"running", "cancelled"},
    "succeeded": set(),
    "cancelled": set(),
}


class IllegalTransition(Exception):
    pass


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class TaskStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.lock = threading.Lock()
        with self.lock, self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS tasks (task_id TEXT PRIMARY KEY, question TEXT, status TEXT,"
                " owner_pid INTEGER, cancel_requested INTEGER DEFAULT 0, result TEXT,"
                " created_at REAL, updated_at REAL)"
            )
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT,"
                " ts REAL, pid INTEGER, type TEXT, data TEXT)"
            )

    def create(self, task_id: str, question: str) -> None:
        now = time.time()
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO tasks (task_id, question, status, created_at, updated_at) VALUES (?, ?, 'pending', ?, ?)",
                (task_id, question, now, now),
            )
        self.log(task_id, "status", to="pending")

    def get(self, task_id: str) -> dict:
        with self.lock:
            cur = self.conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
            row = cur.fetchone()
            names = [d[0] for d in cur.description]
        if row is None:
            raise KeyError(task_id)
        task = dict(zip(names, row, strict=True))
        task["result"] = json.loads(task["result"]) if task["result"] else None
        return task

    def transition(self, task_id: str, to: str, **fields) -> None:
        current = self.get(task_id)["status"]
        if to not in TRANSITIONS[current]:
            raise IllegalTransition(f"{task_id}: {current} -> {to}")
        sets = {"status": to, "updated_at": time.time(), **fields}
        if "result" in sets:
            sets["result"] = json.dumps(sets["result"], ensure_ascii=False)
        with self.lock, self.conn:
            self.conn.execute(
                f"UPDATE tasks SET {', '.join(f'{k} = ?' for k in sets)} WHERE task_id = ?",
                (*sets.values(), task_id),
            )
        self.log(task_id, "status", frm=current, to=to)

    def request_cancel(self, task_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE tasks SET cancel_requested = 1 WHERE task_id = ?", (task_id,)
            )
        self.log(task_id, "cancel_requested")
        status = self.get(task_id)["status"]
        if status == "running":
            self.transition(task_id, "cancelling")
        elif status in ("pending", "interrupted", "failed"):
            self.transition(task_id, "cancelled")

    def cancel_requested(self, task_id: str) -> bool:
        return bool(self.get(task_id)["cancel_requested"])

    def log(self, task_id: str, type_: str, **data) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO events (task_id, ts, pid, type, data) VALUES (?, ?, ?, ?, ?)",
                (
                    task_id,
                    time.time(),
                    os.getpid(),
                    type_,
                    json.dumps(data, ensure_ascii=False, default=str),
                ),
            )

    def events(self, task_id: str, type_: str | None = None) -> list[dict]:
        sql = "SELECT ts, pid, type, data FROM events WHERE task_id = ?"
        args = [task_id]
        if type_:
            sql += " AND type = ?"
            args.append(type_)
        with self.lock:
            rows = self.conn.execute(sql + " ORDER BY id", args).fetchall()
        return [
            {"ts": ts, "pid": pid, "type": t, **json.loads(d)} for ts, pid, t, d in rows
        ]

    def recover_orphans(self) -> list[str]:
        """Tasks left in running / cancelling by a process that no longer exists -> interrupted (resumable)."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT task_id, owner_pid FROM tasks WHERE status IN ('running', 'cancelling')"
            ).fetchall()
        orphans = [t for t, pid in rows if not _pid_alive(pid)]
        for t in orphans:
            self.transition(t, "interrupted")
        return orphans


class EventLogger(BaseCallbackHandler):
    """Model / tool starts and ends as they happen, including work that is lost if the process dies mid-step."""

    def __init__(self, store: TaskStore, task_id: str):
        self.store, self.task_id = store, task_id
        # the graph node a model call runs in: "model" / "finalize" for the agent, "tools" for a model used inside
        # a tool (search_docs reranks with an LLM)
        self.node: dict[str, str] = {}

    def on_chat_model_start(self, serialized, messages, **kwargs):
        run_id = str(kwargs["run_id"])
        self.node[run_id] = (kwargs.get("metadata") or {}).get("langgraph_node", "")
        self.store.log(
            self.task_id, "model_start", run_id=run_id, node=self.node[run_id]
        )

    def on_llm_end(self, response, **kwargs):
        msg = response.generations[0][0].message
        usage = getattr(msg, "usage_metadata", None) or {}
        run_id = str(kwargs["run_id"])
        self.store.log(
            self.task_id,
            "model_end",
            run_id=run_id,
            node=self.node.get(run_id, ""),
            tool_calls=[c["name"] for c in getattr(msg, "tool_calls", [])],
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )

    def on_llm_error(self, error, **kwargs):
        self.store.log(
            self.task_id, "model_error", run_id=str(kwargs["run_id"]), error=repr(error)
        )

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.store.log(
            self.task_id,
            "tool_start",
            run_id=str(kwargs["run_id"]),
            name=serialized.get("name"),
        )

    def on_tool_end(self, output, **kwargs):
        self.store.log(self.task_id, "tool_end", run_id=str(kwargs["run_id"]))


def progress_report(messages: list) -> dict:
    """What a stopped or finished run has to show the user: executed tool calls, planned but not executed ones,
    and the final answer if there is one."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    done, not_done = [], []
    for m in messages:
        for c in getattr(m, "tool_calls", None) or []:
            item = {"name": c["name"], "args": c["args"]}
            if c["id"] in results:
                done.append({**item, "status": results[c["id"]].status})
            else:
                not_done.append(item)
    last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    answer = last.content if last is not None and not last.tool_calls else None
    return {
        "answer": answer,
        "model_calls": sum(1 for m in messages if isinstance(m, AIMessage)),
        "tool_calls_done": done,
        "tool_calls_not_done": not_done,
    }


class AgentRuntime:
    """graph_factory(checkpointer) -> compiled graph. The thread_id of the checkpoint is the task_id."""

    def __init__(
        self, store: TaskStore, graph_factory: Callable, checkpoint_path: Path
    ):
        self.store = store
        self.graph_factory = graph_factory
        self.checkpoint_path = checkpoint_path

    def submit(self, task_id: str, question: str) -> str:
        self.store.create(task_id, question)
        return task_id

    def run(self, task_id: str, on_step: Callable | None = None) -> dict:
        task = self.store.get(task_id)
        self.store.transition(task_id, "running", owner_pid=os.getpid())
        config = {
            "configurable": {"thread_id": task_id},
            "callbacks": [EventLogger(self.store, task_id)],
        }
        conn = sqlite3.connect(self.checkpoint_path, check_same_thread=False)
        try:
            graph = self.graph_factory(SqliteSaver(conn))
            state = graph.get_state(config)
            if state.values:
                self.store.log(task_id, "resume", next=list(state.next))
                pending = None
            else:
                pending = {"messages": [HumanMessage(task["question"])]}
            cancelled = False
            for update in graph.stream(pending, config, stream_mode="updates"):
                for node, data in update.items():
                    self.store.log(
                        task_id,
                        "step",
                        node=node,
                        messages=len((data or {}).get("messages", [])),
                    )
                if on_step:
                    on_step(update)
                if self.store.cancel_requested(task_id):
                    cancelled = True
                    break
            messages = graph.get_state(config).values.get("messages", [])
            next_nodes = list(graph.get_state(config).next)
        except Exception as e:
            self.store.log(task_id, "error", error=repr(e))
            self.store.transition(task_id, "failed", result={"error": repr(e)})
            raise
        finally:
            conn.close()
        report = progress_report(messages)
        if cancelled and next_nodes:
            report["stopped_before"] = next_nodes
            self.store.transition(task_id, "cancelled", result=report)
        else:
            self.store.transition(task_id, "succeeded", result=report)
        return report
