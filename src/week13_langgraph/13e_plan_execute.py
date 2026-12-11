"""
第13周 - 任务 e: 子图(subgraph)与 Plan-and-Execute(先规划再执行)—— 和 ReAct 在同一批多步题上比

基于 13a 的 react_graph.py(ReAct 图)扩展: Plan-and-Execute 的"执行一步"就是把 ReAct 图当子图调用。
题目换成 hard_tasks.py 的 8 道多步变更影响题(12a 的题在所有模型上都到顶了), 13f 也用这批题。
承接 cross_week_deferrals.md: Plan-and-Execute 用 LangGraph 实现, 和第 12 周的 ReAct 对比(12a 讲过三种范式)。

=== 本任务完成后你需要掌握的 ===

1. 子图的两种接法:
   - 直接把编译好的子图当节点 add_node("name", subgraph): 父子 State 有同名字段(如 messages)时自动传递和合并
   - 在节点函数里 subgraph.invoke(...): 父子 State 结构不同, 自己转换输入输出(这里的执行器就是这样)
   - 父图有 checkpointer 时, 子图里的 interrupt() 会冒泡到父图, 用父图的 thread_id 恢复; stream(subgraphs=True) 能看到子图内部的事件
2. Plan-and-Execute: planner(规划器)先把任务拆成几步 -> executor(执行器)一次做一步 -> replanner(重新规划)看结果决定
   还要做什么或者结束 -> 汇总。ReAct 是"走一步看一步", 每次都由模型在完整历史上决定下一步
3. 两者的代价不同: P&E 多了规划、重新规划和汇总的模型调用; 每一步的执行器只带当前一步和之前的结果摘要, 上下文更短;
   计划写错了(漏步骤、步骤不可执行)要靠 replanner 补救
4. 规划要知道有哪些工具: 规划器的 prompt 里只放工具名和一句话用途, 不绑定工具(它只规划, 不调用)

=== 本任务不需要关心的 ===

- 多个 Agent 之间的分工、校验 -> 13f
- 让规划结果可以被人工审批: 13c 的 interrupt 放在 planner 之后即可, 这里不做
- LLMCompiler 这类并行执行计划的变体: 原理是把无依赖的步骤用 Send 并行(13b), 只了解

=== 练习 ===

Part A 子图(不花 token): A1 子图直接当节点, 共享 messages; A2 节点里调用子图并转换输入输出;
       A3 子图里 interrupt, 父图暂停和恢复; A4 stream(subgraphs=True) 看到的事件
Part B ReAct vs Plan-and-Execute: hard_tasks 的 8 道题, SCNet-Max 各跑 2 次, 百炼 deepseek-v4.1-flash-1017 各跑 1 次(都关思考);
       记录正确率、漏掉的关键词、模型调用和工具调用次数、token、延迟、P&E 的计划步数和重新规划次数
Part C 工具变弱: 去掉 get_impact(一次算出多跳影响的工具), 模型只能用 get_callers 一跳一跳往上找;
       5 道影响范围题, SCNet-Max 各跑 2 次, 看规划在"工具不够强、步骤多"时有没有用

运行: python 13e_plan_execute.py offline   (Part A)
      python 13e_plan_execute.py pilot     (Part B, SCNet-Max 只跑 h01 和 h05)
      python 13e_plan_execute.py full      (Part B 全部)
      python 13e_plan_execute.py noimpact  (Part C)
结果追加到 devenv_temp/test_results/week13/13e_plan_execute.md; 运行记录存在 13e_runs.json

=== 实际完成情况(2026-12-11) ===

- 子图: 直接当节点时父图只拿到同名字段(messages), 子图自己的 model_calls 不会出现在父图; 子图里 interrupt 能冒泡到父图并恢复;
  stream(subgraphs=True) 才能看到子图内部的 model / tools 事件
- Part B: 8 道多步题, ReAct 和 P&E 在两个模型上都是全对(SCNet 16/16、deepseek 8/8)。逐条看了回答, 内容确实对,
  不是判分太松 —— get_impact 这类工具把多跳分析一次做完, 模型只需要调对工具。P&E 的 prompt token 是 ReAct 的 2.8 倍、耗时约 3 倍
- Part C: 去掉 get_impact 后 ReAct 9/10、token 多 46%(它把 get_callers 一次并行发出); P&E 8/10、token 是 ReAct 的 4.1 倍。
  (更正 2026-12-11: 第一版 ReAct 分支漏传了去掉 get_impact 的工具列表, 当时的"10/10、只多 4%"其实还带着 get_impact; 修好后重跑)
  P&E 两次错都是计划本身错了: 一次规划成"往下查被调用者"(方向反了), 一次只规划了第一跳; replanner 都判断"已经够了", 没有补救
- 试跑时遇到的两个问题: SCNet 几分钟内拒绝连接(react_graph 的 model 节点加了只针对连接错误的 RetryPolicy);
  SCNet-Max 把计划的 steps 返回成对象而不是字符串, 校验失败(Plan 加了 before 校验器把对象转成字符串)
- 详见 docs/notes.md §5

=== 提示 ===

- token 用回调统计(CallStats), 子图里的模型调用也算进去; 不能只数父图 State 里的 AIMessage
- 规划器和重新规划器用 with_structured_output(method="function_calling")(SCNet-Max 不执行 json_schema)
"""

import importlib
import json
import operator
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard, missing_keywords
from week13_langgraph.react_graph import DOCS_RERANKER, MODEL_RETRY, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
STORE_PATH = RESULTS_DIR / "13e_runs.json"
REPORT_PATH = RESULTS_DIR / "13e_plan_execute.md"
RUNS = {"scnet/SCNet-Max": 2, "deepseek-v4.1-flash-1017": 1}
DESIGNS = ["react", "plan_execute"]
REACT_MAX_CALLS = 12
STEP_MAX_CALLS = 5
MAX_STEPS = 6
EST_TOKENS = {"react": 15_000, "plan_execute": 25_000}


class CallStats(BaseCallbackHandler):
    """Counts every chat model call in the run, subgraphs included."""

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        for gens in response.generations:
            for g in gens:
                usage = (
                    getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                )
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)


# ---------- Plan-and-Execute ----------
def planner_system(tools) -> str:
    menu = "\n".join(f"- {t.name}: {t.description.split('。')[0]}" for t in tools)
    return (
        "你是 httpx 0.29.0 代码库问答的规划器。把用户的问题拆成 2-6 个可以用工具完成的步骤, 每步一句话, 写清楚要查什么(函数名、跳数、是否算推测的调用)。"
        "不要回答问题, 不要合并成一步。可用的工具:\n" + menu
    )


REPLANNER_SYSTEM = (
    "你是规划器。根据用户问题、原计划和已完成步骤的结果, 判断信息是否已经足够回答问题。"
    "足够就 done=true; 不够就 done=false, 并给出还需要执行的步骤(只写剩下的, 不要重复已完成的)。"
)
EXECUTOR_SYSTEM = w12a.SYSTEM + (
    "\n6. 你只负责完成当前这一步: 用工具查证, 然后简洁报告这一步的结果, 保留完整限定名、跳数、confirmed / inferred 标注和出处。"
)
SYNTH_SYSTEM = (
    w12a.SYSTEM
    + "\n6. 根据各步骤的结果回答用户, 结论只依据这些结果; 步骤结果里没有的不要补充。"
)


coerced_steps = {"n": 0}


def _steps_as_text(value):
    """SCNet-Max sometimes returns steps as objects ({"step": ..., "tool": ...}) despite list[str] (13e pilot)."""
    if not isinstance(value, list):
        return value
    out = []
    for item in value:
        if isinstance(item, dict):
            coerced_steps["n"] += 1
            item = "; ".join(str(v) for v in item.values())
        out.append(item)
    return out


class Plan(BaseModel):
    steps: list[str] = Field(description="2-6 个步骤, 每步一句话")
    _coerce = field_validator("steps", mode="before")(_steps_as_text)


class Replan(BaseModel):
    done: bool = Field(description="已完成步骤的结果是否足够回答问题")
    steps: list[str] = Field(
        default_factory=list, description="done=false 时还要执行的步骤"
    )
    _coerce = field_validator("steps", mode="before")(_steps_as_text)


class PEState(TypedDict):
    question: str
    plan: list[str]
    past: Annotated[list[dict], operator.add]
    replans: int
    answer: str


def _past_text(past):
    return (
        "\n\n".join(
            f"步骤 {n}: {p['step']}\n结果: {p['result']}" for n, p in enumerate(past, 1)
        )
        or "(无)"
    )


def build_plan_execute(llm, tools):
    planner = llm.with_structured_output(Plan, method="function_calling")
    replanner = llm.with_structured_output(Replan, method="function_calling")
    executor = build_react_graph(
        llm, tools, system_prompt=EXECUTOR_SYSTEM, max_model_calls=STEP_MAX_CALLS
    )

    def plan(state: PEState):
        result = planner.invoke(
            [SystemMessage(planner_system(tools)), HumanMessage(state["question"])]
        )
        return {"plan": result.steps[:MAX_STEPS], "replans": 0}

    def execute(state: PEState):
        step = state["plan"][0]
        prompt = f"总任务: {state['question']}\n\n已完成的步骤:\n{_past_text(state['past'])}\n\n当前步骤: {step}"
        out = executor.invoke({"messages": [HumanMessage(prompt)]})
        ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
        return {
            "plan": state["plan"][1:],
            "past": [
                {
                    "step": step,
                    "result": ai[-1].content if ai else "",
                    "tools": [c["name"] for m in ai for c in m.tool_calls],
                }
            ],
        }

    def replan(state: PEState):
        if len(state["past"]) >= MAX_STEPS:
            return Command(goto="synthesize")
        result = replanner.invoke(
            [
                SystemMessage(REPLANNER_SYSTEM),
                HumanMessage(
                    f"问题: {state['question']}\n\n已完成:\n{_past_text(state['past'])}\n\n原计划剩下的步骤: {state['plan'] or '(无)'}"
                ),
            ]
        )
        if result.done or not result.steps:
            return Command(goto="synthesize", update={"replans": state["replans"] + 1})
        return Command(
            goto="execute",
            update={
                "plan": result.steps[: MAX_STEPS - len(state["past"])],
                "replans": state["replans"] + 1,
            },
        )

    def synthesize(state: PEState):
        reply = llm.invoke(
            [
                SystemMessage(SYNTH_SYSTEM),
                HumanMessage(
                    f"问题: {state['question']}\n\n各步骤的结果:\n{_past_text(state['past'])}"
                ),
            ]
        )
        return {"answer": str(reply.content)}

    g = StateGraph(PEState)
    g.add_node("plan", plan, retry_policy=MODEL_RETRY)
    g.add_node("execute", execute)
    g.add_node(
        "replan",
        replan,
        destinations=("execute", "synthesize"),
        retry_policy=MODEL_RETRY,
    )
    g.add_node("synthesize", synthesize, retry_policy=MODEL_RETRY)
    g.add_edge(START, "plan")
    g.add_edge("plan", "execute")
    g.add_edge("execute", "replan")
    g.add_edge("synthesize", END)
    return g.compile()


# ---------- Part A: subgraphs ----------
class Chat(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    note: str


def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def part_a(lines):
    lines += ["## Part A: subgraphs (scripted)", ""]
    sub = build_react_graph(
        ScriptedModel(
            messages=iter(
                [
                    AIMessage("", tool_calls=[_call("find_symbol", {"name": "send"})]),
                    AIMessage("found it"),
                ]
            )
        ),
        to_langchain(["find_symbol"]),
        system_prompt="s",
    )
    parent = StateGraph(Chat)
    parent.add_node("agent", sub)
    parent.add_node(
        "after", lambda s: {"note": f"parent saw {len(s['messages'])} messages"}
    )
    parent.add_edge(START, "agent")
    parent.add_edge("agent", "after")
    parent.add_edge("after", END)
    out = parent.compile().invoke({"messages": [HumanMessage("where is send")]})
    lines.append(
        f"- A1 subgraph as a node (shared messages key): {[type(m).__name__ for m in out['messages']]}, note={out['note']!r}; "
        f"model_calls (only in the subgraph's schema) in parent output: {'model_calls' in out}"
    )

    class Task(TypedDict):
        question: str
        result: str

    sub2 = build_react_graph(
        ScriptedModel(messages=iter([AIMessage("answer from the subgraph")])),
        [],
        system_prompt="s",
    )

    def wrapper(state: Task):
        res = sub2.invoke({"messages": [HumanMessage(state["question"])]})
        return {"result": res["messages"][-1].content}

    g = StateGraph(Task)
    g.add_node("run", wrapper)
    g.add_edge(START, "run")
    g.add_edge("run", END)
    lines.append(
        f"- A2 subgraph called inside a node (different schemas): {g.compile().invoke({'question': 'q'})}"
    )

    def ask(state: Chat):
        return {"note": interrupt("approve step?")}

    inner = StateGraph(Chat)
    inner.add_node("ask", ask)
    inner.add_edge(START, "ask")
    inner.add_edge("ask", END)
    inner_graph = inner.compile()

    outer = StateGraph(Chat)
    outer.add_node("inner", lambda s: inner_graph.invoke(s))
    outer.add_edge(START, "inner")
    outer.add_edge("inner", END)
    graph = outer.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "a3"}}
    first = graph.invoke({"messages": [HumanMessage("x")]}, cfg)
    second = graph.invoke(Command(resume="yes"), cfg)
    lines.append(
        f"- A3 interrupt inside a subgraph (subgraph compiled without its own checkpointer): parent got "
        f"{[i.value for i in first.get('__interrupt__', [])]}, after resume note={second.get('note')!r}"
    )

    sub3 = build_react_graph(
        ScriptedModel(
            messages=iter(
                [
                    AIMessage("", tool_calls=[_call("find_symbol", {"name": "send"})]),
                    AIMessage("found it"),
                ]
            )
        ),
        to_langchain(["find_symbol"]),
        system_prompt="s",
    )
    p3 = StateGraph(Chat)
    p3.add_node("agent", sub3)
    p3.add_edge(START, "agent")
    p3.add_edge("agent", END)
    plain = [
        list(e)
        for e in p3.compile().stream(
            {"messages": [HumanMessage("x")]}, stream_mode="updates"
        )
    ]
    sub3 = build_react_graph(
        ScriptedModel(
            messages=iter(
                [
                    AIMessage("", tool_calls=[_call("find_symbol", {"name": "send"})]),
                    AIMessage("found it"),
                ]
            )
        ),
        to_langchain(["find_symbol"]),
        system_prompt="s",
    )
    p3 = StateGraph(Chat)
    p3.add_node("agent", sub3)
    p3.add_edge(START, "agent")
    p3.add_edge("agent", END)
    nested = [
        (ns, list(e))
        for ns, e in p3.compile().stream(
            {"messages": [HumanMessage("x")]}, stream_mode="updates", subgraphs=True
        )
    ]
    lines.append(f"- A4 stream updates: default {plain}; subgraphs=True {nested}")
    lines.append("")


# ---------- Part B ----------
NO_IMPACT = [n for n in ct.TOOLS if n != "get_impact"]
C_TASKS = ["h01", "h02", "h04", "h05", "h08"]  # the impact questions
C_RUNS = 2
C_MODEL = "scnet/SCNet-Max"


def run_design(design, model, task):
    """design: react / plan_execute, optionally with the suffix _noimpact (Part C: get_impact removed)."""
    tools = to_langchain(NO_IMPACT) if design.endswith("_noimpact") else to_langchain()
    design = design.removesuffix("_noimpact")
    llm = chat_model(model, thinking=False)
    stats = CallStats()
    coerced_before = coerced_steps["n"]
    start = time.perf_counter()
    if design == "react":
        graph = build_react_graph(
            llm,
            tools,
            system_prompt=w12a.SYSTEM,
            max_model_calls=REACT_MAX_CALLS,
        )
        out = graph.invoke(
            {"messages": [HumanMessage(task["question"])]}, {"callbacks": [stats]}
        )
        ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
        record = {
            "answer": ai[-1].content if ai and not ai[-1].tool_calls else "",
            "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        }
    else:
        graph = build_plan_execute(llm, tools)
        out = graph.invoke(
            {
                "question": task["question"],
                "past": [],
                "plan": [],
                "replans": 0,
                "answer": "",
            },
            {"callbacks": [stats]},
        )
        record = {
            "answer": out["answer"],
            "tool_calls": [t for p in out["past"] for t in p["tools"]],
            "steps": [p["step"] for p in out["past"]],
            "replans": out["replans"],
            "coerced_steps": coerced_steps["n"] - coerced_before,
        }
    record.update(
        model_calls=stats.calls,
        prompt_tokens=stats.input_tokens,
        completion_tokens=stats.output_tokens,
        seconds=round(time.perf_counter() - start, 1),
        model=model,
    )
    return record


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


def part_b(lines, pilot):
    store = load_store()
    tasks = build_hard_tasks()
    if pilot:
        tasks = [t for t in tasks if t["id"] in ("h01", "h05")]
        runs = {"scnet/SCNet-Max": 1}
    else:
        runs = RUNS
    jobs = [
        (d, m, t, n)
        for m, r in runs.items()
        for d in DESIGNS
        for t in tasks
        for n in range(1, r + 1)
        if f"{d}:{m}:{t['id']}:{n}" not in store
    ]
    if jobs:
        estimates = {}
        for d, m, _, _ in jobs:
            estimates[m] = estimates.get(m, 0) + EST_TOKENS[d]
        ensure_quota(estimates, margin=1.3)
    for design, model, task, n in jobs:
        print(f"== {design} {model} {task['id']} run {n}: {task['question']}")
        try:
            record = run_design(design, model, task)
        except Exception as e:  # noqa: BLE001 - keep the batch going
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}", "model": model}
        store[f"{design}:{model}:{task['id']}:{n}"] = record
        save_store(store)
        print(
            f"   -> correct={'error' not in record and grade_hard(task, record['answer'], len(record['tool_calls']))} "
            f"calls={record.get('model_calls')} tok={record.get('prompt_tokens')} steps={record.get('steps')}"
        )

    lines += [
        "## Part B: ReAct vs Plan-and-Execute on hard_tasks"
        + (" (pilot)" if pilot else ""),
        "",
        "| model | design | correct | errors | model calls | tool calls | prompt tok | out tok | seconds | P&E steps / replans |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, r in runs.items():
        for design in DESIGNS:
            recs = [
                (t, store.get(f"{design}:{model}:{t['id']}:{n}"))
                for t in tasks
                for n in range(1, r + 1)
            ]
            recs = [(t, x) for t, x in recs if x]
            good = [(t, x) for t, x in recs if "error" not in x]
            ok = sum(grade_hard(t, x["answer"], len(x["tool_calls"])) for t, x in good)
            pe = (
                f"{sum(len(x['steps']) for _, x in good) / max(len(good), 1):.1f} / "
                f"{sum(x['replans'] for _, x in good) / max(len(good), 1):.1f}"
                if design == "plan_execute"
                else "-"
            )
            lines.append(
                f"| {model} | {design} | {ok}/{len(recs)} | {len(recs) - len(good)} | "
                f"{sum(x['model_calls'] for _, x in good)} | {sum(len(x['tool_calls']) for _, x in good)} | "
                f"{sum(x['prompt_tokens'] for _, x in good)} | {sum(x['completion_tokens'] for _, x in good)} | "
                f"{sum(x['seconds'] for _, x in good):.0f} | {pe} |"
            )
    lines += ["", "Per task:", ""]
    for t in tasks:
        lines.append(
            f"- {t['id']} {t['kind']} — {t['question']} (keywords {t['keywords']})"
        )
        for model, r in runs.items():
            for design in DESIGNS:
                for n in range(1, r + 1):
                    x = store.get(f"{design}:{model}:{t['id']}:{n}")
                    if not x:
                        continue
                    if "error" in x:
                        lines.append(
                            f"  - {model} {design} r{n}: ERROR {x['error'][:150]}"
                        )
                        continue
                    ok = grade_hard(t, x["answer"], len(x["tool_calls"]))
                    lines.append(
                        f"  - {model} {design} r{n}: {'Y' if ok else 'N'} missing={missing_keywords(t, x['answer'])} "
                        f"calls={x['model_calls']} tools={x['tool_calls']} "
                        + (f"steps={x['steps']} " if design == "plan_execute" else "")
                        + f"answer={x['answer'][:120]!r}"
                    )
    lines.append("")


def part_c(lines):
    """Without get_impact the model has to walk the call graph itself with get_callers, hop by hop."""
    store = load_store()
    tasks = [t for t in build_hard_tasks() if t["id"] in C_TASKS]
    designs = ["react_noimpact", "plan_execute_noimpact"]
    jobs = [
        (d, t, n)
        for d in designs
        for t in tasks
        for n in range(1, C_RUNS + 1)
        if f"{d}:{C_MODEL}:{t['id']}:{n}" not in store
    ]
    if jobs:
        ensure_quota({C_MODEL: 40_000 * len(jobs)}, margin=1.3)
    for design, task, n in jobs:
        print(f"== {design} {task['id']} run {n}")
        try:
            record = run_design(design, C_MODEL, task)
        except Exception as e:  # noqa: BLE001 - keep the batch going
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}", "model": C_MODEL}
        store[f"{design}:{C_MODEL}:{task['id']}:{n}"] = record
        save_store(store)
    lines += [
        f"## Part C: impact questions without get_impact ({C_MODEL}, {C_RUNS} runs, tasks {C_TASKS})",
        "",
        "| design | correct | errors | stopped at the call limit | model calls | tool calls | prompt tok | out tok | seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for design in ["react", "plan_execute", *designs]:
        recs = [
            (t, store.get(f"{design}:{C_MODEL}:{t['id']}:{n}"))
            for t in tasks
            for n in range(1, C_RUNS + 1)
        ]
        recs = [(t, x) for t, x in recs if x]
        good = [(t, x) for t, x in recs if "error" not in x]
        ok = sum(grade_hard(t, x["answer"], len(x["tool_calls"])) for t, x in good)
        limited = sum(1 for _, x in good if not x["answer"])
        lines.append(
            f"| {design} | {ok}/{len(recs)} | {len(recs) - len(good)} | {limited} | "
            f"{sum(x['model_calls'] for _, x in good)} | {sum(len(x['tool_calls']) for _, x in good)} | "
            f"{sum(x['prompt_tokens'] for _, x in good)} | {sum(x['completion_tokens'] for _, x in good)} | "
            f"{sum(x['seconds'] for _, x in good):.0f} |"
        )
    lines += ["", "Per task (no get_impact):", ""]
    for t in tasks:
        for design in designs:
            for n in range(1, C_RUNS + 1):
                x = store.get(f"{design}:{C_MODEL}:{t['id']}:{n}")
                if x and "error" not in x:
                    lines.append(
                        f"- {t['id']} {design} r{n}: {'Y' if grade_hard(t, x['answer'], len(x['tool_calls'])) else 'N'} "
                        f"missing={missing_keywords(t, x['answer'])} calls={x['model_calls']} tools={len(x['tool_calls'])} "
                        f"answer={x['answer'][:150]!r}"
                    )
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 13e plan-and-execute — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    if mode == "offline":
        part_a(lines)
    elif mode == "noimpact":
        part_c(lines)
    else:
        part_b(lines, pilot=mode == "pilot")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §5) ===
# 1. 子图直接当节点和在节点里调用子图, 各在什么情况下用? A1 里父图为什么看不到子图的 model_calls?
# 2. Plan-and-Execute 比 ReAct 多了哪几次模型调用? 它在哪里可能更省?
# 3. 规划器为什么不绑定工具? 如果计划漏了一步, 谁来补救?
# 4. 执行器每一步只看到"总任务 + 之前步骤的结果", 这和 13d 的哪种上下文策略类似? 会丢什么?
# 5. 根据 Part B 的数据, 北极星产品的影响分析你会用哪种范式? 依据是哪些数字?
