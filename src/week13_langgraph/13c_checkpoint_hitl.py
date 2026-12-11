"""
第13周 - 任务 c: Checkpoint(检查点)与人工介入 —— interrupt() 审批、SQLite 跨进程恢复、状态历史与时间回溯

基于 13a 的 react_graph.py 扩展: build_react_graph(approve_tools=...) 在 model 和 tools 之间加一个 review 节点,
对有副作用的工具调用 interrupt() 等人决定。和第 12 周 12d 的 HumanInTheLoopMiddleware 做同一件事, 这里自己写一遍看清楚。
装了 langgraph-checkpoint-sqlite==3.1.3(pipenv)。

=== 本任务完成后你需要掌握的 ===

1. checkpointer(检查点保存器)+ thread_id: 每个节点(准确说是每个 super-step, 超步: 同一批并行执行的节点)跑完, 整个 State 存一份;
   同一个 thread_id 再次 invoke 就从上次的状态接着跑。没有 checkpointer 就没有暂停、恢复和历史
2. interrupt(value): 在节点里暂停整张图, value 交给调用方(invoke 结果的 "__interrupt__");
   调用方用 Command(resume=决定) 和同一个 thread_id 继续。**恢复时这个节点从头重新执行**,
   interrupt() 之前的代码会再跑一遍 —— 有副作用的操作要放在 interrupt() 之后, 或放进单独的节点
3. 审批的三种决定: approve(照原样执行)/ edit(人改参数后执行)/ reject(不执行, 把理由作为工具结果告诉模型, 让它换方案)
4. InMemorySaver 只活在进程里; SqliteSaver 写到文件, 进程退出后新进程用同一个 thread_id 能接着跑, 已经做过的模型调用不会重做
5. get_state(当前状态和下一步要跑的节点)、get_state_history(所有检查点, 新的在前)、
   update_state(像某个节点那样改状态, 产生一个新检查点)、从旧检查点的 config 继续 invoke = 时间回溯(time travel), 在旧状态上分叉

=== 本任务不需要关心的 ===

- Postgres / Redis checkpointer: 接口一样, 生产环境多进程共享时用; 本项目单机用 SQLite
- 长期记忆 Store -> 13d
- 断点恢复在 Agent Runtime 里的整合(event log、任务状态)-> 第 15 周

=== 练习 ===

Part A 审批(ScriptedModel, 不花 token): A1 approve / A2 edit / A3 reject 后模型换方案 / A4 一次两个调用, 只审有副作用的那个;
       A5 interrupt() 之前的副作用在恢复时又执行了一次; A6 没有 checkpointer 时 interrupt 会怎样
Part B 跨进程恢复(不花 token): 子进程 1 跑到中断就退出, 子进程 2 用同一个 SQLite 文件和 thread_id 批准并跑完;
       看子进程 2 有没有重做模型调用
Part C 状态历史和时间回溯(不花 token): 列出检查点; 回到"模型刚提出调用"那一步, 用 update_state 改参数后分叉; 原分支不受影响
Part D 和 create_agent + HumanInTheLoopMiddleware 对照(不花 token): 中断的内容和恢复的格式
Part E 真实模型: "分析修改 BaseClient._merge_url 的影响并保存报告", save_report 需要审批, SQLite checkpointer,
       每次中断后丢掉图对象、从文件重新打开再恢复。SCNet-Max 和方舟 glm-5.4(关思考)各两种审批:
       reject("标题加日期")再 approve / 人直接 edit 标题后执行。看模型有没有按拒绝理由改、报告内容是否完整

运行: python 13c_checkpoint_hitl.py offline   (Part A-D)
      python 13c_checkpoint_hitl.py real      (Part E)
结果追加到 devenv_temp/test_results/week13/13c_checkpoint_hitl.md; Part E 的记录在 13c_runs.json, 检查点文件在同目录 13c_*.sqlite

=== 实际完成情况(2026-12-11) ===

- approve / edit / reject 都在 review 节点里实现; edit 后 AIMessage 里的参数也被替换(历史和实际执行一致);
  一轮里有只读工具和 save_report 时只审 save_report
- interrupt() 之前的代码在恢复时又执行了一次(2 次 vs 1 次)
- 没有 checkpointer 时 interrupt 不报错, 结果里照样有 __interrupt__, 但 Command(resume=...) 直接 RuntimeError —— 暂停了却恢复不了
- 跨进程: 进程 2 只调用了 1 次模型(写最终回答), 第一次的 tool call 来自 SQLite 里的检查点
- 时间回溯: 回到 step 1(next=review)改参数分叉, 线程最新状态变成分叉; 原分支从旧检查点仍可读
- Part E: 两个模型 4 个场景都保存了带日期的报告, 影响范围 3/3; 被拒绝后两个模型都只改了标题、立刻重试。
  SCNet 第一次运行中途 Connection error, 第二次从 SQLite 检查点(next=model)接着跑完, 没有重做之前的工具调用
- 详见 docs/notes.md §3

=== 提示 ===

- 拒绝时也要给这个 tool call 一条 ToolMessage, 否则消息协议不完整(第 4 周 check_tool_protocol); review 节点负责补
- edit 改的是 AIMessage 里的 tool_calls: 用同一个 id 返回新的 AIMessage, add_messages 会替换旧的
- SqliteSaver.from_conn_string(path) 是上下文管理器; 跨线程用要 check_same_thread=False(源码注释说内部有锁)
"""

import importlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.exceptions import ModelConnectionError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import Field
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph, summarize

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
REPORT_DIR = ROOT / "devenv_temp" / "reports" / "week13"
STORE_PATH = RESULTS_DIR / "13c_runs.json"
REPORT_PATH = RESULTS_DIR / "13c_checkpoint_hitl.md"
MODELS = ["scnet/SCNet-Max", "ark/glm-5.4"]
DATE = "2026-12-10"
MAX_MODEL_CALLS = 10
GATED = frozenset({"save_report"})

saved_reports: list[dict] = []


@tool
def save_report(
    title: Annotated[str, Field(description="报告标题, 也用作文件名", max_length=80)],
    markdown: Annotated[str, Field(description="报告正文, Markdown", max_length=20000)],
) -> str:
    """把一份变更影响分析报告保存成 Markdown 文件(会写磁盘, 同名文件会被覆盖)。"""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", title).strip("-")[:60] or "report"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{slug}.md"
    path.write_text(f"# {title}\n\n{markdown}\n", encoding="utf-8")
    saved_reports.append({"title": title, "path": str(path.relative_to(ROOT))})
    return json.dumps({"ok": True, "path": str(path.relative_to(ROOT))})


@tool
def lookup(name: str) -> str:
    """Read-only lookup (scripted tests)."""
    return f"found {name}"


def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def _scripted(*messages):
    return ScriptedModel(messages=iter(messages))


def _graph(model, checkpointer, tools=None):
    return build_react_graph(
        model,
        tools or [save_report, lookup],
        system_prompt="s",
        checkpointer=checkpointer,
        approve_tools=GATED,
    )


def _cfg(thread):
    return {"configurable": {"thread_id": thread}}


def _tool_results(out):
    return [
        (m.name, m.status, m.content[:80])
        for m in out["messages"]
        if isinstance(m, ToolMessage)
    ]


# ---------- Part A ----------
def part_a(lines):
    lines += ["## Part A: approval inside the graph (scripted)", ""]
    save = AIMessage(
        "", tool_calls=[_call("save_report", {"title": "impact", "markdown": "x"})]
    )

    for label, decision in [
        ("A1 approve", {"type": "approve"}),
        (
            "A2 edit title",
            {"type": "edit", "args": {"title": f"impact {DATE}", "markdown": "x"}},
        ),
    ]:
        saved_reports.clear()
        graph = _graph(_scripted(save, AIMessage("saved")), InMemorySaver())
        out = graph.invoke({"messages": [HumanMessage("save it")]}, _cfg("a"))
        request = out["__interrupt__"][0].value
        out = graph.invoke(Command(resume=[decision]), _cfg("a"))
        ai_args = [
            m.tool_calls[0]["args"]["title"]
            for m in out["messages"]
            if isinstance(m, AIMessage) and m.tool_calls
        ]
        lines.append(
            f"- {label}: interrupt value={request}, saved={saved_reports}, "
            f"title in the AI message afterwards={ai_args}"
        )

    saved_reports.clear()
    retry = AIMessage(
        "",
        tool_calls=[
            _call("save_report", {"title": f"impact {DATE}", "markdown": "x"}, 1)
        ],
    )
    graph = _graph(
        _scripted(save, retry, AIMessage("saved with date")), InMemorySaver()
    )
    out = graph.invoke({"messages": [HumanMessage("save it")]}, _cfg("a3"))
    out = graph.invoke(
        Command(resume=[{"type": "reject", "message": "标题加上日期"}]), _cfg("a3")
    )
    second = out["__interrupt__"][0].value["action_requests"][0]["args"]["title"]
    out = graph.invoke(Command(resume=[{"type": "approve"}]), _cfg("a3"))
    lines.append(
        f"- A3 reject then approve: tool results={_tool_results(out)}, second request title={second!r}, saved={saved_reports}"
    )

    saved_reports.clear()
    both = AIMessage(
        "",
        tool_calls=[
            _call("lookup", {"name": "send"}, 0),
            _call("save_report", {"title": "t", "markdown": "x"}, 1),
        ],
    )
    graph = _graph(_scripted(both, AIMessage("done")), InMemorySaver())
    out = graph.invoke({"messages": [HumanMessage("x")]}, _cfg("a4"))
    asked = [r["name"] for r in out["__interrupt__"][0].value["action_requests"]]
    tools_before_resume = _tool_results(out)
    out = graph.invoke(
        Command(resume=[{"type": "reject", "message": "no"}]), _cfg("a4")
    )
    lines.append(
        f"- A4 lookup + save_report in one turn: asked about {asked}; tool results before resume={tools_before_resume}; "
        f"after reject={_tool_results(out)}"
    )

    class Box(TypedDict):
        log: list

    runs = {"side_effect": 0, "after": 0}

    def approve_node(state):
        runs["side_effect"] += 1  # e.g. sending a notification before asking
        answer = interrupt("ok to deploy?")
        runs["after"] += 1
        return {"log": [answer]}

    g = StateGraph(Box)
    g.add_node("ask", approve_node)
    g.add_edge(START, "ask")
    g.add_edge("ask", END)
    graph = g.compile(checkpointer=InMemorySaver())
    graph.invoke({"log": []}, _cfg("a5"))
    graph.invoke(Command(resume="yes"), _cfg("a5"))
    lines.append(
        f"- A5 code before interrupt() ran {runs['side_effect']} times, code after it ran {runs['after']} time(s)"
    )

    try:
        out = g.compile().invoke({"log": []})
        lines.append(f"- A6 no checkpointer: returned {out} (no error)")
    except Exception as e:  # noqa: BLE001 - record what the framework does
        lines.append(f"- A6 no checkpointer: {type(e).__name__}: {str(e)[:150]}")
    try:
        out = g.compile().invoke(Command(resume="yes"))
        lines.append(f"- A6 resume without checkpointer: returned {out}")
    except Exception as e:  # noqa: BLE001 - record what the framework does
        lines.append(
            f"- A6 resume without checkpointer: {type(e).__name__}: {str(e)[:150]}"
        )
    lines.append("")


# ---------- Part B: cross-process resume ----------
DB_B = RESULTS_DIR / "13c_cross_process.sqlite"


def child(step):
    """Run in a subprocess. step 1: run until the approval interrupt, then exit. step 2: approve and finish."""
    conn = sqlite3.connect(DB_B, check_same_thread=False)
    saver = SqliteSaver(conn)
    calls = {"n": 0}

    class CountingModel(ScriptedModel):
        def _generate(self, *args, **kwargs):
            calls["n"] += 1
            return super()._generate(*args, **kwargs)

    if step == "1":
        model = CountingModel(
            messages=iter(
                [
                    AIMessage(
                        "",
                        tool_calls=[
                            _call("save_report", {"title": "cross", "markdown": "x"})
                        ],
                    )
                ]
            )
        )
        out = _graph(model, saver).invoke(
            {"messages": [HumanMessage("save")]}, _cfg("b")
        )
        state = {"interrupted": bool(out.get("__interrupt__"))}
    else:
        model = CountingModel(messages=iter([AIMessage("saved after restart")]))
        graph = _graph(model, saver)
        before = graph.get_state(_cfg("b"))
        out = graph.invoke(Command(resume=[{"type": "approve"}]), _cfg("b"))
        state = {
            "next_before_resume": list(before.next),
            "messages_before_resume": len(before.values["messages"]),
            "final": out["messages"][-1].content,
            "saved": saved_reports,
        }
    state["model_calls_in_this_process"] = calls["n"]
    print(json.dumps(state, ensure_ascii=False))


def part_b(lines):
    if DB_B.exists():
        DB_B.unlink()
    results = []
    for step in ("1", "2"):
        out = (
            subprocess.run(
                [sys.executable, __file__, "child", step],
                capture_output=True,
                text=True,
                check=True,
                cwd=Path(__file__).parent,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        results.append(json.loads(out))
    rows = (
        sqlite3.connect(DB_B).execute("select count(*) from checkpoints").fetchone()[0]
    )
    lines += [
        "## Part B: resume in another process (SqliteSaver)",
        "",
        f"- process 1: {results[0]}",
        f"- process 2: {results[1]}",
        f"- checkpoints in the file: {rows}",
        "",
    ]


# ---------- Part C: history and time travel ----------
def part_c(lines):
    saver = InMemorySaver()
    first = AIMessage("", tool_calls=[_call("lookup", {"name": "send"}, 0)])
    graph = _graph(_scripted(first, AIMessage("send was found")), saver)
    graph.invoke({"messages": [HumanMessage("find send")]}, _cfg("c"))
    history = list(graph.get_state_history(_cfg("c")))
    lines += ["## Part C: state history and time travel (scripted)", ""]
    lines.append(f"- {len(history)} checkpoints, newest first:")
    for snap in history:
        lines.append(
            f"  - step {snap.metadata.get('step')}: next={list(snap.next)}, messages={len(snap.values.get('messages', []))}, "
            f"source={snap.metadata.get('source')}"
        )
    target = next(s for s in history if s.next == ("review",))
    ai = target.values["messages"][-1]
    edited = AIMessage(
        "", tool_calls=[{**ai.tool_calls[0], "args": {"name": "request"}}], id=ai.id
    )
    graph = _graph(_scripted(AIMessage("request was found")), saver)
    fork = graph.update_state(target.config, {"messages": [edited]}, as_node="model")
    out = graph.invoke(None, fork)
    original = graph.get_state(_cfg("c"))
    lines += [
        (
            f"- forked from step {target.metadata.get('step')} with lookup(name='request'): "
            f"final={out['messages'][-1].content!r}, tool results={_tool_results(out)}"
        ),
        (
            f"- the thread's latest state now is the fork: {original.values['messages'][-1].content!r}; "
            f"checkpoints in the thread: {len(list(graph.get_state_history(_cfg('c'))))}"
        ),
        (
            "- the original branch is still reachable from its old checkpoint: "
            f"{graph.get_state(history[0].config).values['messages'][-1].content!r}"
        ),
        "",
    ]


# ---------- Part D: HumanInTheLoopMiddleware ----------
def part_d(lines):
    save = AIMessage(
        "", tool_calls=[_call("save_report", {"title": "impact", "markdown": "x"})]
    )
    agent = create_agent(
        _scripted(save, AIMessage("done")),
        [save_report],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"save_report": True})],
        checkpointer=InMemorySaver(),
    )
    out = agent.invoke({"messages": [HumanMessage("save")]}, _cfg("d"))
    value = out["__interrupt__"][0].value
    out = agent.invoke(
        Command(resume={"decisions": [{"type": "reject", "message": "标题加日期"}]}),
        _cfg("d"),
    )
    lines += [
        "## Part D: create_agent + HumanInTheLoopMiddleware (scripted)",
        "",
        f"- interrupt value: {json.dumps(value, ensure_ascii=False, default=str)[:400]}",
        f"- after reject: tool results={_tool_results(out)}",
        f"- graph nodes: {sorted(agent.get_graph().nodes)}",
        "",
    ]


# ---------- Part E: real models ----------
TASK = (
    "如果修改 httpx 的 BaseClient._merge_url, 两跳以内哪些方法会受影响(只算静态分析确认的调用)? "
    "分析完把结论写成一份 Markdown 报告, 用 save_report 保存。"
)
SYSTEM = (
    w12a.SYSTEM
    + "\n6. 用户要求保存报告时调用 save_report; 被拒绝时按拒绝理由修改后再试, 不要放弃。"
)
SCENARIOS = {
    "reject_then_approve": [
        {"type": "reject", "message": f"报告标题里加上日期 {DATE}, 再保存一次"},
        {"type": "approve"},
    ],
    "edit": ["edit"],
}


def load_store():
    return (
        json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if STORE_PATH.exists()
        else {}
    )


def save_store(store):
    STORE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def real_graph(model, conn):
    return build_react_graph(
        chat_model(model, thinking=False),
        [*to_langchain(), save_report],
        system_prompt=SYSTEM,
        max_model_calls=MAX_MODEL_CALLS,
        checkpointer=SqliteSaver(conn),
        approve_tools=GATED,
    )


def run_scenario(model, scenario):
    """Every step reopens the SQLite file and rebuilds the graph, so only the file and the thread_id carry state.

    A connection error mid-run is not fatal: the next attempt resumes from the last checkpoint with invoke(None)
    (the first SCNet run hit exactly this). An existing file for an unfinished run is resumed the same way."""
    db = RESULTS_DIR / f"13c_{model.replace('/', '_')}_{scenario}.sqlite"
    config = _cfg("impact")
    decisions = list(SCENARIOS[scenario])
    reviews, errors = [], []
    saved_reports.clear()
    with sqlite3.connect(db, check_same_thread=False) as conn:
        existing = real_graph(model, conn).get_state(config)
    pending = None if existing.values else {"messages": [HumanMessage(TASK)]}
    if existing.values:
        errors.append(f"resumed an unfinished run at next={list(existing.next)}")
    start = time.perf_counter()
    while True:
        conn = sqlite3.connect(db, check_same_thread=False)
        graph = real_graph(model, conn)
        try:
            out = graph.invoke(pending, config)
        except ModelConnectionError as e:
            errors.append(
                f"{type(e).__name__} at next={list(graph.get_state(config).next)}"
            )
            if len(errors) > 3:
                raise
            time.sleep(5)
            pending = None
            continue
        finally:
            conn.close()
        if not out.get("__interrupt__"):
            break
        request = out["__interrupt__"][0].value["action_requests"][0]
        decision = decisions.pop(0) if decisions else {"type": "approve"}
        if decision == "edit":
            decision = {
                "type": "edit",
                "args": {
                    **request["args"],
                    "title": f"BaseClient._merge_url 影响分析 {DATE}",
                },
            }
        reviews.append(
            {"title": request["args"].get("title"), "decision": decision["type"]}
        )
        print(
            f"   review: save_report(title={request['args'].get('title')!r}) -> {decision['type']}"
        )
        pending = Command(resume=[decision])
    record = summarize(out["messages"], time.perf_counter() - start)
    with sqlite3.connect(db) as conn:
        checkpoints = conn.execute("select count(*) from checkpoints").fetchone()[0]
    record.update(
        reviews=reviews,
        errors=errors,
        saved=list(saved_reports),
        report_text=(ROOT / saved_reports[-1]["path"]).read_text(encoding="utf-8")
        if saved_reports
        else "",
        checkpoints=checkpoints,
        model=model,
    )
    return record


def part_e(lines):
    store = load_store()
    jobs = [(m, s) for m in MODELS for s in SCENARIOS if f"{m}:{s}" not in store]
    if jobs:
        estimates = {}
        for m, _ in jobs:
            estimates[m] = estimates.get(m, 0) + 20_000
        ensure_quota(estimates, margin=1.5)
    for model, scenario in jobs:
        print(f"== {model} {scenario}")
        store[f"{model}:{scenario}"] = run_scenario(model, scenario)
        save_store(store)

    impact = ct.get_impact("httpx._client.BaseClient._merge_url", depth=2)[
        "affected_by_hop"
    ]
    expected = sorted({q.rsplit(".", 1)[-1] for v in impact.values() for q in v})
    lines += [
        "## Part E: change-impact report with approval, SQLite checkpointer, graph rebuilt after every interrupt",
        "",
        f"expected confirmed impact (2 hops): {expected}",
        "",
        "| model | scenario | reviews | saved titles | date in saved title | impact names in report | tools | model calls | prompt tok | out tok | checkpoints | errors / resumes | s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        for scenario in SCENARIOS:
            r = store[f"{model}:{scenario}"]
            found = sum(name.lower() in r["report_text"].lower() for name in expected)
            titles = [s["title"] for s in r["saved"]]
            lines.append(
                f"| {model} | {scenario} | {[(v['title'], v['decision']) for v in r['reviews']]} | {titles} | "
                f"{any(DATE in t for t in titles)} | {found}/{len(expected)} | {r['tool_calls']} | {r['model_calls']} | "
                f"{r['prompt_tokens']} | {r['completion_tokens']} | {r['checkpoints']} | {r['errors']} | {r['seconds']} |"
            )
    lines += ["", "Final answers:", ""]
    for model in MODELS:
        for scenario in SCENARIOS:
            r = store[f"{model}:{scenario}"]
            lines.append(f"- {model} {scenario}: {r['answer'][:300]!r}")
    lines.append("")


def main():
    if sys.argv[1:2] == ["child"]:
        child(sys.argv[2])
        return
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 13c checkpoint + HITL — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    if mode == "offline":
        part_a(lines)
        part_b(lines)
        part_c(lines)
        part_d(lines)
    else:
        part_e(lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §3) ===
# 1. 为什么 interrupt() 要配 checkpointer 和 thread_id? 恢复时 LangGraph 从哪里接着跑?
# 2. A5 里 interrupt() 之前的代码执行了几次? 如果那里是"发一封审批通知邮件", 会发生什么, 怎么改?
# 3. reject 之后为什么还要给这个 tool call 补一条 ToolMessage? 不补会怎样?
# 4. Part B 第二个进程里模型被调用了几次? 这说明 checkpoint 存了什么、没存什么?
# 5. 时间回溯分叉之后, 原来那条分支还在吗? 什么场景会用到"回到某一步改了再跑"?
