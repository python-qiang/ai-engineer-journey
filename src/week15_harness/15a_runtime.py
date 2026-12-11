"""
第15周 - 任务 a: Agent Runtime 骨架 —— 任务状态机、事件日志、断点恢复、取消、副作用工具的幂等

基于第 13 周 13c 扩展: 13c 证明了 SqliteSaver 能跨进程接着跑; 这里把它放进一个 Runtime(运行时: 包在 Agent 外面、
管任务生命周期的工程代码), 并且用 kill -9 而不是"正常退出"来测恢复。
新增 `framework/harness.py`: TaskStore(任务表 + 事件表, SQLite)和 AgentRuntime(启动或恢复、记录事件、检查取消、输出报告)。
Agent 本身还是 13a 的 react_graph, 一行没改 —— Harness 只在外面兜底。

=== 本任务完成后你需要掌握的 ===

1. 任务状态机(state machine): pending -> running -> succeeded / failed / cancelling -> cancelled;
   进程死了留下的 running 任务要能被发现(看 owner 进程还在不在)并标成 interrupted, interrupted / failed 可以恢复。
   非法转换(如 succeeded -> running)直接报错, 而不是悄悄覆盖
2. 两种记录的区别: checkpoint 只记"跑完的步骤"(一个 super-step 结束才写);
   事件日志(event log)用 callbacks 记"开始"和"结束", 所以能看到进程死掉时**做了一半、结果丢了**的工作
3. 恢复时丢掉的是"最后一个没写进 checkpoint 的步骤": 那一步里的模型调用要重做(token 白花),
   那一步里已经执行过的工具**会再执行一次** —— 只读工具无所谓, 有副作用的工具就会重复(建两张工单、发两封邮件)
4. 幂等键(idempotency key)要在"重做"时保持不变才有用: 这里用 task_id + 工具参数(参数来自 checkpoint 里的 AI 消息, 重做时一样)。
   去重必须由**执行副作用的那一方**(工单系统)做, 调用方只负责每次带同一个键
5. 取消是协作式的(cooperative): 只在步骤之间检查取消标记, 正在进行的模型调用要等它结束;
   取消后要告诉用户哪些工具调用做完了、哪些计划了但没做

=== 本任务不需要关心的 ===

- 补偿(compensation: 把已经做了的副作用撤回, 如把工单标成"已取消")和熔断 -> 15f 提一下, 不实现
- 多个 worker 抢同一个任务(分布式锁、租约 lease)-> 本项目单机
- 事件日志和 checkpoint 放进同一个事务 -> 两个表各写各的, 中间崩溃会差一条事件, 下面会看到

=== 练习 ===

Part A 离线(ScriptedModel, 不花 token):
  A1 状态机: 合法路径 / 非法转换报错 / 还没开始就取消
  A2 步骤之间取消: 模型提出工具调用后取消, 工具不执行, 报告里列出"没做"的调用
  A3 取消的延迟: 模型调用进行中(脚本模型睡 2 秒)请求取消, 要等这次调用结束才停
  A4 kill -9: 子进程在"工单已创建、响应还没回来"时被杀, 新进程恢复; 不带幂等键 vs 带幂等键, 数工单
Part B 真实模型(scnet/SCNet-Max, 关思考; hard_tasks 8 道题, 每题最后要建一张跟进工单):
  B1 不打断(基线)
  B2 在第 k 次模型调用结束后 kill -9(k = 1, 2; 只在这次调用要了工具时才杀), 以及第 2 次模型调用进行中 kill -9,
     新进程恢复: 答案是否还对、重做了几次模型调用和工具调用、白花多少 token
  B3 在建工单时 kill -9: 不带幂等键 vs 带幂等键, 每题一次
  只用一个模型: 这里测的是 Runtime 的机制(恢复从哪一步开始、工具会不会重跑), 不取决于模型怎么回答;
  模型只影响"恢复后的答案对不对", B1 / B2 的正确率可以看出来

运行: python 15a_runtime.py offline   (Part A)
      python 15a_runtime.py real [ids]  (Part B, 先用一道题试跑: python 15a_runtime.py real h01)
结果追加到 devenv_temp/test_results/week15/15a_runtime.md; 运行记录在 15a_runs.json, 数据库在同目录 15a_*.sqlite

=== 实际完成情况(2026-12-11) ===

- 离线: 非法转换都报错; 步骤之间取消时工具一次都没执行; 模型调用进行中取消要等 1.6 秒(这次调用结束)才停;
  kill -9 后工单工具重做, 不带幂等键 2 张工单、带幂等键 1 张
- 真实模型 48 次 kill / 恢复全部答对, 都从 checkpoint 接着跑。丢掉的只有最后一个没保存的步骤:
  工具步骤里被杀 -> 工具重跑; 模型调用进行中被杀 -> 这次调用白做; 模型结束但 checkpoint 没写 -> 事件日志说做完了, 恢复时重做
- 建工单时被杀: 不带幂等键 8 题建了 16 张工单, 带幂等键 8 张
- 试跑时 SCNet 在 search_docs 里断开连接, 任务进入 failed, 从 checkpoint 恢复后跑完; 工具节点没有重试, 留到 15f
- 详见 docs/notes.md §1

=== 提示 ===

- kill 的时机由父进程看事件表决定(第 k 个 model_end、工单表里出现这个任务的记录), 不用 sleep 猜
- search_docs 里也有模型调用(LLM 重排), 事件里按 langgraph_node 区分: model / finalize 是 Agent 的, tools 是工具里的
- 工单工具通过 RunnableConfig 拿到 thread_id(= task_id): 节点里调用 tool.invoke(args) 时 config 会从上下文传下来
"""

import hashlib
import importlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from framework.harness import AgentRuntime, IllegalTransition, TaskStore
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week15"
REPORT_PATH = RESULTS_DIR / "15a_runtime.md"
STORE_PATH = RESULTS_DIR / "15a_runs.json"
MODEL = "scnet/SCNet-Max"
MAX_MODEL_CALLS = 12
TICKET_RULE = "\n分析完成后, 调用 create_ticket 建一张跟进工单(标题写被修改的函数名, 正文列出受影响的方法), 再给出最终回答。"


# ---------- the "external system": a ticket tracker in its own SQLite file ----------
def tracker_path(prefix: str) -> Path:
    return RESULTS_DIR / f"15a_{prefix}_tracker.sqlite"


def _tracker(prefix: str):
    conn = sqlite3.connect(tracker_path(prefix), timeout=30)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, idem_key TEXT UNIQUE,"
        " task_id TEXT, title TEXT, body TEXT, created_at REAL)"
    )
    return conn


def tickets_for(prefix: str, task_id: str) -> int:
    with _tracker(prefix) as conn:
        return conn.execute(
            "SELECT count(*) FROM tickets WHERE task_id = ?", (task_id,)
        ).fetchone()[0]


def make_ticket_tool(prefix: str, idempotent: bool, latency: float):
    @tool
    def create_ticket(title: str, body: str, config: RunnableConfig) -> str:
        """在工单系统里新建一张跟进工单(有副作用: 每次调用都会建一张新工单)。"""
        task_id = config.get("configurable", {}).get("thread_id", "")
        key = None
        if idempotent:
            payload = json.dumps(
                {"task": task_id, "title": title, "body": body}, ensure_ascii=False
            )
            key = hashlib.sha256(payload.encode()).hexdigest()[:16]
        with _tracker(prefix) as conn:
            if key:
                row = conn.execute(
                    "SELECT id FROM tickets WHERE idem_key = ?", (key,)
                ).fetchone()
                if row:
                    return json.dumps({"ok": True, "ticket_id": row[0]})
            cur = conn.execute(
                "INSERT INTO tickets (idem_key, task_id, title, body, created_at) VALUES (?, ?, ?, ?, ?)",
                (key, task_id, title, body, time.time()),
            )
            ticket_id = cur.lastrowid
        # the tracker has committed; the response is still on its way back (this is where the process gets killed)
        time.sleep(latency)
        return json.dumps({"ok": True, "ticket_id": ticket_id})

    return create_ticket


def scripted_factory(script: list, tools, delay: float = 0.0):
    class SlowScripted(ScriptedModel):
        def _generate(self, *args, **kwargs):
            time.sleep(delay)
            return super()._generate(*args, **kwargs)

    def factory(checkpointer):
        model = SlowScripted(messages=iter(script))
        return build_react_graph(
            model, tools, system_prompt="s", checkpointer=checkpointer
        )

    return factory


def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


@tool
def lookup(name: str) -> str:
    """Read-only lookup (scripted tests)."""
    return f"found {name}"


def runtime_for(prefix: str, factory) -> AgentRuntime:
    store = TaskStore(RESULTS_DIR / f"15a_{prefix}_tasks.sqlite")
    return AgentRuntime(
        store, factory, RESULTS_DIR / f"15a_{prefix}_checkpoints.sqlite"
    )


def fresh(prefix: str) -> None:
    for name in ("tasks", "checkpoints", "tracker"):
        path = RESULTS_DIR / f"15a_{prefix}_{name}.sqlite"
        if path.exists():
            path.unlink()


# ---------- child process ----------
def child(argv):
    """argv: mode prefix task_id idempotent latency [model]. mode = scripted | real."""
    mode, prefix, task_id, idem, latency = argv[:5]
    ticket = make_ticket_tool(prefix, idem == "1", float(latency))
    if mode == "scripted":
        store = TaskStore(RESULTS_DIR / f"15a_{prefix}_tasks.sqlite")
        resumed = bool(store.events(task_id, "step"))
        call = _call("create_ticket", {"title": "t", "body": "b"})
        script = (
            [AIMessage("done")]
            if resumed
            else [AIMessage("", tool_calls=[call]), AIMessage("done")]
        )
        factory = scripted_factory(script, [ticket, lookup])
    else:
        from framework.lc import chat_model

        w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")

        def factory(checkpointer):
            return build_react_graph(
                chat_model(argv[5], thinking=False),
                [*to_langchain(), ticket],
                system_prompt=w12a.SYSTEM,
                max_model_calls=MAX_MODEL_CALLS,
                checkpointer=checkpointer,
            )

    runtime = runtime_for(prefix, factory)
    runtime.run(task_id)


def spawn(args: list[str]) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, __file__, "child", *args],
        cwd=Path(__file__).parent,
        env={**os.environ},
    )


def run_with_kill(prefix, task_id, kill_when, args, timeout=600) -> dict:
    """Start the task in a child, SIGKILL it when kill_when(store) is true, recover the orphan, finish in a new child."""
    store = TaskStore(RESULTS_DIR / f"15a_{prefix}_tasks.sqlite")
    proc = spawn(args)
    killed = False
    start = time.time()
    while proc.poll() is None:
        if kill_when is not None and kill_when(store):
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
            killed = True
            break
        if time.time() - start > timeout:
            proc.kill()
            raise TimeoutError(task_id)
        time.sleep(0.05)
    orphans = store.recover_orphans()
    status_after_kill = store.get(task_id)["status"]
    # the kill can land after the task already finished: only an interrupted task is resumed.
    # A failed task (a transient error the graph did not retry, e.g. SCNet dropping the connection inside
    # search_docs) is resumed from its checkpoint too; at most 3 resumes
    resumes = 0
    while store.get(task_id)["status"] in ("interrupted", "failed") and resumes < 3:
        resumes += 1
        spawn(args).wait(timeout=timeout)
    return {
        "killed": killed,
        "orphans": orphans,
        "status_after_kill": status_after_kill,
        "resumes": resumes,
        "status": store.get(task_id)["status"],
    }


def event_stats(store: TaskStore, task_id: str) -> dict:
    events = store.events(task_id)
    agent = [e for e in events if e.get("node") in ("model", "finalize")]
    starts = [e for e in agent if e["type"] == "model_start"]
    ends = [e for e in agent if e["type"] == "model_end"]
    return {
        "processes": len({e["pid"] for e in events if e["type"] == "model_start"}),
        "agent_model_starts": len(starts),
        "agent_model_ends": len(ends),
        "agent_tokens": sum(e["input_tokens"] + e["output_tokens"] for e in ends),
        "tool_starts": sum(1 for e in events if e["type"] == "tool_start"),
        "tool_model_calls": sum(
            1 for e in events if e["type"] == "model_end" and e.get("node") == "tools"
        ),
        "resumed_at": [e["next"] for e in events if e["type"] == "resume"],
        "statuses": [e["to"] for e in events if e["type"] == "status"],
    }


# ---------- Part A ----------
def part_a(lines):
    lines += ["## Part A: offline (scripted model)", ""]

    # A1
    fresh("a1")
    rt = runtime_for("a1", scripted_factory([AIMessage("hi")], [lookup]))
    rt.submit("ok", "q")
    rt.run("ok")
    results = [f"normal run: {rt.store.get('ok')['status']}"]
    for to in ("running", "pending"):
        try:
            rt.store.transition("ok", to)
            results.append(f"succeeded -> {to}: allowed (BUG)")
        except IllegalTransition as e:
            results.append(f"succeeded -> {to}: IllegalTransition ({e})")
    rt.submit("early", "q")
    rt.store.request_cancel("early")
    try:
        rt.run("early")
        results.append("run after cancel: ran (BUG)")
    except IllegalTransition as e:
        results.append(
            f"cancel while pending -> {rt.store.get('early')['status']}; run() -> {e}"
        )
    lines += ["### A1 state machine", "", *[f"- {r}" for r in results], ""]
    print("\n".join(results))

    # A2
    fresh("a2")
    script = [
        AIMessage(
            "",
            tool_calls=[
                _call("lookup", {"name": "a"}, 0),
                _call("create_ticket", {"title": "t", "body": "b"}, 1),
            ],
        ),
        AIMessage("done"),
    ]
    ticket = make_ticket_tool("a2", True, 0)
    rt = runtime_for("a2", scripted_factory(script, [lookup, ticket]))
    rt.submit("c", "q")
    report = rt.run(
        "c",
        on_step=lambda u: rt.store.request_cancel("c") if "model" in u else None,
    )
    stats = event_stats(rt.store, "c")
    lines += [
        "### A2 cancel between steps",
        "",
        f"- statuses: {stats['statuses']}",
        f"- stopped_before: {report.get('stopped_before')}; tool_starts: {stats['tool_starts']}; tickets: {tickets_for('a2', 'c')}",
        f"- tool_calls_not_done: {report['tool_calls_not_done']}",
        "",
    ]
    print(lines[-4:])

    # A3
    fresh("a3")
    script = [
        AIMessage("", tool_calls=[_call("lookup", {"name": "a"})]),
        AIMessage("done"),
    ]
    rt = runtime_for("a3", scripted_factory(script, [lookup], delay=2.0))
    rt.submit("slow", "q")
    requested = {}

    def cancel_soon():
        time.sleep(0.5)
        requested["t"] = time.time()
        rt.store.request_cancel("slow")

    threading.Thread(target=cancel_soon).start()
    report = rt.run("slow")
    stopped = time.time()
    stats = event_stats(rt.store, "slow")
    lines += [
        "### A3 cancel while a model call is in flight (model takes 2 s, cancel at 0.5 s)",
        "",
        f"- stop latency: {stopped - requested['t']:.2f} s; statuses: {stats['statuses']}",
        f"- model calls started/ended: {stats['agent_model_starts']}/{stats['agent_model_ends']}; stopped_before: {report.get('stopped_before')}",
        "",
    ]
    print(lines[-3:])

    # A4
    lines += [
        "### A4 kill -9 after the ticket is created, before the tool returns",
        "",
        "| idempotency key | status after kill | resumed at | tool starts | tickets |",
        "|---|---|---|---|---|",
    ]
    for idem in ("0", "1"):
        prefix = f"a4_{idem}"
        fresh(prefix)
        store = TaskStore(RESULTS_DIR / f"15a_{prefix}_tasks.sqlite")
        store.create("k", "q")
        out = run_with_kill(
            prefix,
            "k",
            lambda s, p=prefix: tickets_for(p, "k") > 0,
            ["scripted", prefix, "k", idem, "3"],
        )
        stats = event_stats(store, "k")
        lines.append(
            f"| {'yes' if idem == '1' else 'no'} | {out['status_after_kill']} | {stats['resumed_at']} | "
            f"{stats['tool_starts']} | {tickets_for(prefix, 'k')} |"
        )
        print(lines[-1], out)
    lines.append("")


# ---------- Part B ----------
def load_store():
    return json.loads(STORE_PATH.read_text("utf-8")) if STORE_PATH.exists() else {}


def save_store(store):
    STORE_PATH.write_text(json.dumps(store, ensure_ascii=False, indent=1), "utf-8")


def real_job(task, scenario):
    """scenario: none | after_k | ticket_noidem | ticket_idem."""
    prefix = f"b_{scenario}_{task['id']}"
    fresh(prefix)
    store = TaskStore(RESULTS_DIR / f"15a_{prefix}_tasks.sqlite")
    store.create(task["id"], task["question"] + TICKET_RULE)
    idem = "0" if scenario == "ticket_noidem" else "1"
    latency = "3" if scenario.startswith("ticket") else "0"
    if scenario.startswith("after"):
        k = int(scenario.removeprefix("after"))

        def kill_when(s):
            # only kill after a model call that asked for tools: after the final answer there is nothing to resume
            ends = [
                e for e in s.events(task["id"], "model_end") if e.get("node") == "model"
            ]
            return len(ends) >= k and bool(ends[k - 1]["tool_calls"])
    elif scenario.startswith("inflight"):
        k = int(scenario.removeprefix("inflight"))

        def kill_when(s):
            agent = [
                e
                for e in s.events(task["id"])
                if e.get("node") == "model"
                and e["type"] in ("model_start", "model_end")
            ]
            starts = sum(1 for e in agent if e["type"] == "model_start")
            ends = sum(1 for e in agent if e["type"] == "model_end")
            return starts >= k and ends < k
    elif scenario.startswith("ticket"):

        def kill_when(s):
            return tickets_for(prefix, task["id"]) > 0
    else:
        kill_when = None
    started = time.time()
    out = run_with_kill(
        prefix,
        task["id"],
        kill_when,
        ["real", prefix, task["id"], idem, latency, MODEL],
    )
    result = store.get(task["id"])["result"] or {}
    answer = result.get("answer") or ""
    n_tools = len(result.get("tool_calls_done", []))
    return {
        "task": task["id"],
        "scenario": scenario,
        "model": MODEL,
        "provider": MODEL.split("/")[0],
        **out,
        **event_stats(store, task["id"]),
        "durable_model_calls": result.get("model_calls", 0),
        "correct": grade_hard(task, answer, n_tools),
        "tickets": tickets_for(prefix, task["id"]),
        "answer": answer,
        "seconds": round(time.time() - started, 1),
    }


SCENARIOS = ["none", "after1", "after2", "inflight2", "ticket_noidem", "ticket_idem"]


def part_b(lines, ids):
    from framework.free_models import ensure_quota

    tasks = [t for t in build_hard_tasks() if not ids or t["id"] in ids]
    store = load_store()
    jobs = [(t, s) for t in tasks for s in SCENARIOS if f"{t['id']}|{s}" not in store]
    if jobs:
        ensure_quota({MODEL: 25_000 * len(jobs)}, margin=1.3)
    for task, scenario in jobs:
        print(f"== {task['id']} {scenario}")
        record = real_job(task, scenario)
        print(
            {
                k: record[k]
                for k in (
                    "killed",
                    "status",
                    "correct",
                    "tickets",
                    "agent_model_starts",
                    "agent_model_ends",
                    "resumed_at",
                )
            }
        )
        store[f"{task['id']}|{scenario}"] = record
        save_store(store)
    rows = [r for r in store.values() if not ids or r["task"] in ids]
    lines += [
        "## Part B: real model, kill -9 and resume",
        "",
        f"model: {MODEL} (thinking off); runs: {len(rows)}",
        "",
        "| scenario | runs | killed | failed then resumed | final status | correct | agent model calls started / ended / in final state | agent tokens | tool starts | tickets |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SCENARIOS:
        rs = [r for r in rows if r["scenario"] == s]
        if not rs:
            continue
        statuses = sorted({r["status"] for r in rs})
        lines.append(
            f"| {s} | {len(rs)} | {sum(r['killed'] for r in rs)} | {sum(r['statuses'].count('failed') for r in rs)} | {statuses} | {sum(r['correct'] for r in rs)}/{len(rs)} | "
            f"{sum(r['agent_model_starts'] for r in rs)} / {sum(r['agent_model_ends'] for r in rs)} / "
            f"{sum(r['durable_model_calls'] for r in rs)} | "
            f"{sum(r['agent_tokens'] for r in rs)} | {sum(r['tool_starts'] for r in rs)} | "
            f"{sum(r['tickets'] for r in rs)} |"
        )
    lines.append("")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "child":
        child(sys.argv[2:])
        return
    lines = [f"# 15a runtime ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    if sys.argv[1] == "offline":
        part_a(lines)
    else:
        part_b(lines, set(sys.argv[2:]))
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听 ===
# 1. checkpoint 和事件日志各记了什么? 为什么只有事件日志能看出"进程死前做了一半的工作"?
# 2. 进程在工具执行完、checkpoint 写入前被杀, 恢复后会发生什么? 为什么只读工具无所谓、建工单就有问题?
# 3. 幂等键为什么用 task_id + 参数, 不能用"当前时间"或"随机 uuid"? 去重为什么要放在工单系统那边?
# 4. 为什么取消要等正在进行的模型调用结束? 想立刻停, 代价是什么?
# 5. 状态机里 interrupted 和 failed 有什么区别? 为什么两者都允许回到 running?
