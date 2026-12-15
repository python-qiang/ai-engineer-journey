"""Agent Runtime pieces around a LangGraph agent: task lifecycle, event log, checkpoint resume, cancel.

The graph itself is unchanged (any compiled graph with a `messages` state, e.g. agent.graph); this module only
wraps it:

    TaskStore      SQLite tables `tasks` (status machine) and `events` (append-only log)
    AgentRuntime   run(task_id): start or resume from the LangGraph checkpoint with the same thread_id,
                   log every model / tool start and end (callbacks) and every checkpointed step (stream updates),
                   check the cancel flag between steps, and end with a report of what was done and what was not

Cancellation is cooperative: the flag is read after each step, so a model call already in flight finishes first.
Budgets (15b) are checked at the same points: model calls / tokens (from the event log, so tool-internal model calls
and calls before a resume count too) / wall time / repeated identical tool calls. Over budget -> the run stops, unanswered
tool calls get a "not executed" ToolMessage, and an optional finalizer model writes the answer from what was gathered.
"""

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import otel

STATUSES = (
    "pending",
    "running",
    "cancelling",
    "cancelled",
    "succeeded",
    "failed",
    "interrupted",
    "stopped",
    "awaiting_input",
)
TRANSITIONS = {
    "pending": {"running", "cancelled"},
    "running": {
        "succeeded",
        "failed",
        "cancelling",
        "interrupted",
        "stopped",
        "awaiting_input",
    },
    # the cancel can arrive during the last step: the run then ends normally
    "cancelling": {"cancelled", "succeeded", "failed", "interrupted", "stopped"},
    # awaiting_input (week 17) = the graph called interrupt() for a human decision; run(resume=...) continues it
    "awaiting_input": {"running", "cancelled"},
    # stopped = a budget ran out; resumable with a bigger budget
    "stopped": {"running", "cancelled"},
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
    def __init__(self, path: Path, wal: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.lock = threading.Lock()
        if wal:
            # week 17: one commit per streamed token took ~7.5 ms in the default rollback journal. WAL + NORMAL
            # still survives a killed process (15a's kill -9); only an OS crash or power loss can drop the last commits
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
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
        elif status in (
            "pending",
            "interrupted",
            "failed",
            "stopped",
            "awaiting_input",
        ):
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

    def events_after(
        self, task_id: str, after_id: int = 0, limit: int | None = 500
    ) -> list[dict]:
        """Events with their ids, for streaming (week 17 SSE: the id is the Last-Event-ID a client resumes from)."""
        sql = "SELECT id, ts, type, data FROM events WHERE task_id = ? AND id > ? ORDER BY id"
        args = [task_id, after_id]
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        with self.lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [{"id": i, "ts": ts, "type": t, **json.loads(d)} for i, ts, t, d in rows]

    def last_event_id(self, task_id: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM events WHERE task_id = ?", (task_id,)
            ).fetchone()
        return row[0]

    def recover_orphans(self, alive: Callable[[int], bool] | None = None) -> list[str]:
        """Tasks left in running / cancelling by a process that no longer exists -> interrupted (resumable).

        alive(pid) decides whether the owner still runs; default: is a process with that pid alive here.
        Week 17: in a container every restart gets the same pid (uvicorn was pid 7 before and after a kill), so the
        default call found the new process "alive" and never resumed the task. A single-instance service that is just
        starting knows no task can be running yet and passes alive=lambda pid: False."""
        alive = alive or _pid_alive
        with self.lock:
            rows = self.conn.execute(
                "SELECT task_id, owner_pid FROM tasks WHERE status IN ('running', 'cancelling')"
            ).fetchall()
        orphans = [t for t, pid in rows if not alive(pid)]
        for t in orphans:
            self.transition(t, "interrupted")
        return orphans


class TaskCancelled(Exception):
    """Raised inside a streaming model call when the task's cancel flag is set (see CancelWatch)."""


class CancelWatch(BaseCallbackHandler):
    """Stop pressed while an answer streams. The loop in AgentRuntime.run only sees the flag between steps, and
    leaving its for-loop does not stop a node in flight (LangGraph finishes it, the whole answer is still generated
    and paid for). Raising from the token callback ends the model's own stream; raise_error makes LangChain pass
    the exception on instead of logging it. The checkpoint before the call is kept, so the run reads as cancelled."""

    raise_error = True

    def __init__(self, store: "TaskStore", task_id: str, every: float = 0.2):
        self.store, self.task_id, self.every, self.checked = store, task_id, every, 0.0

    def on_llm_new_token(self, token, **kwargs):
        now = time.monotonic()
        if now - self.checked >= self.every:
            self.checked = now
            if self.store.cancel_requested(self.task_id):
                raise TaskCancelled(self.task_id)


def _until_cancelled(stream, flag: dict):
    try:
        yield from stream
    except TaskCancelled:
        flag["cancelled"] = True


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
            # 19d: provider-side prompt cache hits are billed at about 2% of the input price on Bailian
            cached_tokens=(usage.get("input_token_details") or {}).get("cache_read", 0),
        )

    def on_llm_error(self, error, **kwargs):
        self.store.log(
            self.task_id, "model_error", run_id=str(kwargs["run_id"]), error=repr(error)
        )

    def on_tool_start(self, serialized, input_str, **kwargs):
        # `inputs` is the argument dict; input_str is its Python repr ("{'name': 'x'}"), not JSON for a client
        inputs = kwargs.get("inputs")
        args = inputs if isinstance(inputs, dict) else str(input_str)
        if len(json.dumps(args, ensure_ascii=False, default=str)) > 300:
            args = json.dumps(args, ensure_ascii=False, default=str)[:300]
        self.store.log(
            self.task_id,
            "tool_start",
            run_id=str(kwargs["run_id"]),
            name=serialized.get("name"),
            args=args,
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


BUDGET_PROMPT = (
    "{reason}, 本任务不能再调用工具。请根据目前已经拿到的信息回答用户: "
    "明确列出哪些做完了、哪些没有完成或没有拿到结果; 不要把没有完成的事说成已经完成。"
)
NOT_EXECUTED = "没有执行: {reason}"


@dataclass
class Budget:
    max_model_calls: int | None = None  # agent model calls (nodes model / finalize)
    # every model call of the task, tool-internal ones included
    max_tokens: int | None = None
    max_seconds: float | None = None  # wall time of this run() call
    # the n-th proposal of a call whose last n-1 results were identical
    max_repeats: int | None = None


def usage_so_far(store: TaskStore, task_id: str) -> dict:
    ends = store.events(task_id, "model_end")
    return {
        "agent_model_calls": sum(
            1 for e in ends if e.get("node") in ("model", "finalize")
        ),
        "tokens": sum(e["input_tokens"] + e["output_tokens"] for e in ends),
    }


def _key(call: dict) -> tuple[str, str]:
    return call["name"], json.dumps(call["args"], sort_keys=True, ensure_ascii=False)


def stuck_call(messages: list, n: int) -> tuple[str, str] | None:
    """A call the newest AI message proposes again although the same call returned the same result the last n-1 times.

    Checked before the call runs. Same arguments alone is not enough: polling that went running -> passed and then
    asks once more (15b, deepseek control run) is redundant, not stuck."""
    ai = [m for m in messages if isinstance(m, AIMessage)]
    if not ai or not ai[-1].tool_calls:
        return None
    results = {
        m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)
    }
    history: dict[tuple[str, str], list] = {}
    for m in ai[:-1]:
        for c in m.tool_calls:
            if c["id"] in results:
                history.setdefault(_key(c), []).append(results[c["id"]])
    for c in ai[-1].tool_calls:
        past = history.get(_key(c), [])[-(n - 1) :]
        if len(past) == n - 1 and len(set(past)) == 1:
            return _key(c)
    return None


def over_budget(
    budget: Budget, usage: dict, seconds: float, messages: list
) -> str | None:
    """The reason text (Chinese: it goes into the finalize prompt), or None."""
    b = budget
    if b.max_model_calls and usage["agent_model_calls"] >= b.max_model_calls:
        return f"已用完模型调用次数预算({b.max_model_calls} 次)"
    if b.max_tokens and usage["tokens"] >= b.max_tokens:
        return f"已用完 token 预算({usage['tokens']} / {b.max_tokens})"
    if b.max_seconds and seconds >= b.max_seconds:
        return f"已用完时间预算({seconds:.0f} / {b.max_seconds:.0f} 秒)"
    if b.max_repeats:
        stuck = stuck_call(messages, b.max_repeats)
        if stuck:
            name, args = stuck
            return (
                f"工具 {name} 用相同参数 {args} 连续 {b.max_repeats - 1} 次返回相同结果, "
                f"又被第 {b.max_repeats} 次调用, 判断为卡住"
            )
    return None


def close_dangling(messages: list, reason: str) -> list[ToolMessage]:
    """ToolMessages for tool calls that were proposed but will not run, so the history stays a valid protocol."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return [
        ToolMessage(
            NOT_EXECUTED.format(reason=reason),
            tool_call_id=c["id"],
            name=c["name"],
            status="error",
        )
        for m in messages
        if isinstance(m, AIMessage)
        for c in m.tool_calls
        if c["id"] not in answered
    ]


def with_repeat_note(tools: list, after: int = 2) -> list:
    """Soft alternative to a hard stop: when a call returns the same result for the (after+1)-th time in a row, the
    result carries a note telling the model it is repeating itself. State lives in the wrapper, so build new wrappers
    per task. Tools that take a RunnableConfig parameter are not supported."""
    outputs: dict[tuple[str, str], list[str]] = {}

    def wrap(tool):
        def run(**kwargs):
            key = (tool.name, json.dumps(kwargs, sort_keys=True, ensure_ascii=False))
            out = tool.invoke(kwargs)
            seen = outputs.setdefault(key, [])
            seen.append(out)
            if len(seen) <= after or len(set(seen[-(after + 1) :])) > 1:
                return out
            note = (
                f"这是第 {len(seen)} 次用相同参数调用 {tool.name}, 结果和之前一样。不要再重复调用; "
                "用已有信息完成任务, 并如实说明没有拿到的结果。"
            )
            return json.dumps({"note": note, "result": out}, ensure_ascii=False)

        return StructuredTool.from_function(
            func=run,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )

    return [wrap(t) for t in tools]


class AgentRuntime:
    """graph_factory(checkpointer) -> compiled graph. The thread_id of the checkpoint is the task_id."""

    def __init__(
        self,
        store: TaskStore,
        graph_factory: Callable,
        checkpoint_path: Path,
        budget: Budget | None = None,
        finalizer=None,
        system_prompt: str = "",
    ):
        """finalizer: a chat model (no tools bound) that answers when a budget stops the run; None -> no answer,
        only the deterministic progress report."""
        self.store = store
        self.graph_factory = graph_factory
        self.checkpoint_path = checkpoint_path
        self.budget = budget or Budget()
        self.finalizer = finalizer
        self.system_prompt = system_prompt

    def submit(self, task_id: str, question: str) -> str:
        self.store.create(task_id, question)
        return task_id

    def run(
        self,
        task_id: str,
        on_step: Callable | None = None,
        stream_tokens: bool = False,
        resume=None,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict:
        """stream_tokens (week 17): also log the agent's output tokens as "token" events, for SSE clients.
        resume (week 17): the human decision for a task in awaiting_input, passed to the graph as Command(resume=...).
        should_stop (week 17): checked with the cancel flag; True -> stop between steps as interrupted (resumable), for a
        graceful server shutdown."""
        task = self.store.get(task_id)
        self.store.transition(task_id, "running", owner_pid=os.getpid())
        config = {
            "configurable": {"thread_id": task_id},
            "callbacks": [
                EventLogger(self.store, task_id),
                CancelWatch(self.store, task_id),
                # 19e: the same run as OpenTelemetry spans, only when an OTLP endpoint is configured
                *([otel.AgentSpans(task_id)] if otel.configure() else []),
            ],
        }
        conn = sqlite3.connect(self.checkpoint_path, check_same_thread=False)
        try:
            graph = self.graph_factory(SqliteSaver(conn))
            state = graph.get_state(config)
            if resume is not None:
                self.store.log(task_id, "decision", decision=resume)
                pending = Command(resume=resume)
            elif state.values:
                self.store.log(task_id, "resume", next=list(state.next))
                pending = None
            else:
                pending = {"messages": [HumanMessage(task["question"])]}
            cancelled, stopping, reason, started = False, False, None, time.monotonic()
            modes = ["updates", "messages"] if stream_tokens else ["updates"]
            mid_call = {}
            stream = graph.stream(pending, config, stream_mode=modes)
            for mode, update in _until_cancelled(stream, mid_call):
                if mode == "messages":
                    chunk, meta = update
                    if (
                        isinstance(chunk.content, str)
                        and chunk.content
                        and meta.get("langgraph_node") in ("model", "finalize")
                    ):
                        self.store.log(
                            task_id,
                            "token",
                            node=meta["langgraph_node"],
                            text=chunk.content,
                        )
                    continue
                for node, data in update.items():
                    # an interrupt() arrives as {"__interrupt__": (Interrupt(...),)}, not a state update
                    new = data.get("messages", []) if isinstance(data, dict) else []
                    self.store.log(
                        task_id,
                        "step",
                        node=node,
                        messages=len(new),
                        tool_results=[
                            {
                                "name": m.name,
                                "status": m.status,
                                "preview": str(m.content)[:200],
                            }
                            for m in new
                            if isinstance(m, ToolMessage)
                        ],
                    )
                if on_step:
                    on_step(update)
                if self.store.cancel_requested(task_id):
                    cancelled = True
                    break
                if should_stop is not None and should_stop():
                    stopping = True
                    break
                reason = over_budget(
                    self.budget,
                    usage_so_far(self.store, task_id),
                    time.monotonic() - started,
                    graph.get_state(config).values.get("messages", []),
                )
                if reason:
                    self.store.log(task_id, "budget_exceeded", reason=reason)
                    break
            cancelled = cancelled or bool(mid_call)
            snapshot = graph.get_state(config)
            messages = snapshot.values.get("messages", [])
            next_nodes = list(snapshot.next)
            waiting = (
                [i.value for i in snapshot.interrupts]
                if not (cancelled or reason or stopping)
                else []
            )
            if not next_nodes and (cancelled or reason or stopping):
                # week 17: with stream_mode ["updates", "messages"] the update of a step arrives before that step's
                # checkpoint is committed; breaking there leaves next == () although tool calls are still unanswered
                last = next(
                    (m for m in reversed(messages) if isinstance(m, AIMessage)), None
                )
                answered = {
                    m.tool_call_id for m in messages if isinstance(m, ToolMessage)
                }
                if last is not None and any(
                    c["id"] not in answered for c in last.tool_calls
                ):
                    next_nodes = ["tools"]
            if reason and next_nodes:
                messages = messages + close_dangling(messages, reason)
                if self.finalizer is not None:
                    prompt = HumanMessage(BUDGET_PROMPT.format(reason=reason))
                    reply = self.finalizer.invoke(
                        [SystemMessage(self.system_prompt), *messages, prompt],
                        {
                            "callbacks": config["callbacks"],
                            "metadata": {"langgraph_node": "finalize"},
                        },
                    )
                    messages = messages + [prompt, reply]
        except Exception as e:
            self.store.log(task_id, "error", error=repr(e))
            self.store.transition(task_id, "failed", result={"error": repr(e)})
            raise
        finally:
            conn.close()
        report = progress_report(messages)
        if waiting:
            report["awaiting"] = waiting
            self.store.log(task_id, "interrupt", requests=waiting)
            self.store.transition(task_id, "awaiting_input", result=report)
        elif reason and next_nodes:
            report["stop_reason"] = reason
            report["stopped_before"] = next_nodes
            self.store.transition(task_id, "stopped", result=report)
        elif cancelled and next_nodes:
            report["stopped_before"] = next_nodes
            self.store.transition(task_id, "cancelled", result=report)
        elif stopping and next_nodes:
            report["stopped_before"] = next_nodes
            self.store.log(task_id, "shutdown_stop", next=next_nodes)
            self.store.transition(task_id, "interrupted", result=report)
        else:
            self.store.transition(task_id, "succeeded", result=report)
        return report
