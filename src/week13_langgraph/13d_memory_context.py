"""
第13周 - 任务 d: 状态、记忆与上下文 —— 第 2 周的上下文管理做成图里的节点, 对比"摘要压缩"和"硬切窗口 + 外部记忆"

基于第 2 周 Section 3(滑动窗口 03a、摘要压缩 03b, 模板 prompts/chat/summary_compaction.v1.j2)和 13a 的工具循环扩展。
承接 cross_week_deferrals.md 的"Context Engineering 系统化", 并检验小记 891264 的说法:
"摘要压缩会丢精确细节, 应该硬切窗口, 把原文存进外部记忆, 需要时再查"。

=== 本任务完成后你需要掌握的 ===

1. 三种"记忆"在 LangGraph 里的位置:
   - State + checkpointer: 一个 thread(一次对话)里的工作记忆, 每轮 invoke 只传新消息, 历史由检查点带着
   - Store(BaseStore): 跨 thread 的长期记忆, 按 namespace(命名空间, 如 ("users", 用户 id))存取; 节点通过 runtime.store 拿到
   - 上下文窗口: 每次真正发给模型的那部分, 由压缩节点决定; State 里存了什么 ≠ 模型看到了什么
2. 删消息: 节点返回 RemoveMessage(id=...), add_messages 把它从 State 里删掉(REMOVE_ALL_MESSAGES 清空)
3. 切的位置: 只在用户消息处切, 不能把 assistant 的 tool_calls 和对应的 tool 结果分开(第 4 周的工具协议)
4. 四种策略:
   - full: 不压缩(基线)
   - window: 只留最近 KEEP_TURNS 轮, 更早的直接删(第 2 周 03a)
   - summary: 更早的轮次用模型合并进结构化摘要(第 2 周 03b), 摘要放进 system prompt
   - archive: 更早的轮次原文存进 Store, 从 State 删掉; 给模型一个 recall 工具按关键词(BM25)查归档
5. 评估长对话记忆要分两类细节: 用户自己说过的事实(只存在于对话里, 工具查不到)和工具查到的精确结果(行号、名单, 可以重查但要花钱)

=== 本任务不需要关心的 ===

- 向量检索做 recall: BM25 对标识符和中文关键词够用(第 10 周), 换 embedding 不影响这里要看的结论
- 自动从对话里抽取"用户画像"写进 Store(memory extraction): 只在 Part A 手动演示 Store 的读写
- 多用户并发、Store 的持久化后端(Postgres)

=== 练习 ===

Part A(不花 token): A1 Store 跨 thread: 两个 thread 读到同一个用户偏好, State 互不影响;
       A2 RemoveMessage 删消息、REMOVE_ALL_MESSAGES; A3 切窗口的位置不会拆开 tool_calls 和 tool 结果
Part B 一段 10 轮的对话: 前 6 轮查 httpx(第 1 轮里用户说了自己项目的约束), 后 4 轮只问前面出现过的内容:
       R1 按用户最初的约束写代码 / R2 第 1 轮查到的行号 / R3 第 4 轮查到的受影响方法 / R4 用户的项目名和超时要求。
       4 种策略 × SCNet-Max(3 次)+ 方舟 deepseek-v4-flash(1 次), 都关思考;
       记录每题对错、回忆时有没有重新调用代码库工具或 recall、每轮发给模型的 token、压缩本身花的 token

运行: python 13d_memory_context.py offline   (Part A)
      python 13d_memory_context.py pilot     (Part B, SCNet-Max 的 full 和 archive 各 1 次)
      python 13d_memory_context.py full      (Part B 全部)
结果追加到 devenv_temp/test_results/week13/13d_memory_context.md; 运行记录存在 13d_runs.json

=== 实际完成情况(2026-12-11) ===

- 第一次试跑阈值 6000 token, 10 轮里状态最多 7K, 回忆题之前一次都没压缩; 降到 1500 后从第 4-5 轮开始压缩
- window: 用户说过的事(R1、R4)和第 4 轮的名单(R3)全丢, 4 次都错; R2 能答对是因为模型重新调用了 find_symbol
- summary: 用户约束(R1、R4)都保住了; R3(4 个方法名的名单)4 次里错 2 次 —— 摘要只记了"有 4 个", 没记名字;
  有一次模型自己发现"凭摘要列的名字是错的"后重新查。压缩本身每次会话花 1.1-1.9 万 token
- archive: 4 题 4 次全对, 需要旧内容时模型调用 recall(16 次回忆里 10 次), 没有凭空猜
- 这段对话很短(完整历史才约 7K token), 四种策略的总 token 差别不大(window 少 44% 但答错); 省 token 要在历史远大于固定开销时才看得出来
- 详见 docs/notes.md §4

=== 提示 ===

- 压缩阈值 THRESHOLD 按 framework.tokens 估算(Qwen 分词器, 对其他模型是近似值); 每轮开始时检查一次
- 判分: 回忆题看关键词; 同时记录"有没有再调用工具"—— 重新去查也能答对, 但说明它没记住, 而且多花钱
"""

import importlib
import itertools
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.hybrid import BM25Index
from framework.lc import chat_model
from framework.prompts import render_messages
from framework.tokens import count_message_tokens
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.react_graph import DOCS_RERANKER, run_tool

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
STORE_PATH = RESULTS_DIR / "13d_runs.json"
REPORT_PATH = RESULTS_DIR / "13d_memory_context.md"
STRATEGIES = ["full", "window", "summary", "archive"]
RUNS = {
    "scnet/SCNet-Max": 3,
    "ark/deepseek-v4-flash": 1,
}  # deepseek-v4-pro had too little quota left
THRESHOLD = 1_500  # pilot at 6000: the state never got that big before the recall turns, nothing was compacted
KEEP_TURNS = 2
MAX_MODEL_CALLS = 8
SUMMARY_CHARS = 600
CODE_TOOLS = {
    "search_docs",
    "find_symbol",
    "read_source",
    "get_callers",
    "get_callees",
    "get_impact",
}


# ---------- context management helpers ----------
def turn_starts(messages) -> list[int]:
    return [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]


def split_old(messages, keep_turns=KEEP_TURNS):
    """Old messages = everything before the keep_turns-th last user message; never splits a tool round."""
    starts = turn_starts(messages)
    if len(starts) <= keep_turns:
        return [], messages
    cut = starts[-keep_turns]
    return messages[:cut], messages[cut:]


def as_text(messages, tool_chars=1500) -> str:
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"用户: {m.content}")
        elif isinstance(m, AIMessage):
            for c in m.tool_calls:
                lines.append(
                    f"助手调用工具 {c['name']}({json.dumps(c['args'], ensure_ascii=False)})"
                )
            if m.content:
                lines.append(f"助手: {m.content}")
        elif isinstance(m, ToolMessage):
            lines.append(f"工具 {m.name} 返回: {str(m.content)[:tool_chars]}")
    return "\n".join(lines)


def history_tokens(messages) -> int:
    return count_message_tokens(
        [{"content": as_text([m], tool_chars=100_000)} for m in messages]
    )


def archived_turns(messages):
    starts = turn_starts(messages) + [len(messages)]
    return [messages[a:b] for a, b in itertools.pairwise(starts)]


# ---------- the session graph ----------
class SessionState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str
    turn: int
    compactions: Annotated[list[dict], lambda a, b: a + b]


SYSTEM = w12a.SYSTEM + (
    "\n6. 用户在对话里告诉你的信息(项目名、约束、要求)要记住, 后面的回答要遵守。"
    "\n7. 用户问前面对话里出现过的内容时, 先用你已经知道的信息回答。"
)
ARCHIVE_RULE = "\n8. 更早的对话轮次已经归档, 不在下面的消息里。需要用户以前说过的话或以前查到的结果时, 先用 recall 工具查归档, 不要猜。"


class RecallArgs(BaseModel):
    query: str = Field(
        description="要在归档的早期对话里找的内容, 用关键词, 如 '超时 重试 要求'、'Client.send 行号'"
    )


def build_session(llm, strategy: str, store, thread: str):
    namespace = ("archive", thread)

    def recall(query: str) -> str:
        items = store.search(namespace, limit=100)
        if not items:
            return json.dumps({"ok": True, "result": []}, ensure_ascii=False)
        texts = [i.value["text"] for i in items]
        scores = BM25Index(texts).scores(query)
        top = sorted(range(len(texts)), key=lambda i: -scores[i])[:2]
        return json.dumps(
            {
                "ok": True,
                "result": [
                    {"turn": items[i].value["turn"], "text": texts[i]} for i in top
                ],
            },
            ensure_ascii=False,
        )

    tools = to_langchain()
    if strategy == "archive":
        tools.append(
            StructuredTool.from_function(
                recall,
                name="recall",
                description="在已归档的早期对话(用户说过的话、当时的工具结果)里按关键词查找, 返回最相关的两轮原文。",
                args_schema=RecallArgs,
            )
        )
    by_name = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)
    system = SYSTEM + (ARCHIVE_RULE if strategy == "archive" else "")

    def compact(state: SessionState, runtime: Runtime):
        messages = state["messages"]
        before = history_tokens(messages)
        if strategy == "full" or before <= THRESHOLD:
            return {}
        old, _ = split_old(messages)
        if not old:
            return {}
        update = {"messages": [RemoveMessage(id=m.id) for m in old]}
        event = {
            "turn": state["turn"],
            "removed": len(old),
            "tokens_before": before,
            "cost_tokens": 0,
        }
        if strategy == "summary":
            prompt = render_messages(
                "chat/summary_compaction",
                1,
                existing_summary=state.get("summary") or "(无)",
                new_conversations=as_text(old),
                max_chars=SUMMARY_CHARS,
            )
            reply = llm.invoke([(m["role"], m["content"]) for m in prompt])
            usage = reply.usage_metadata or {}
            event["cost_tokens"] = usage.get("input_tokens", 0) + usage.get(
                "output_tokens", 0
            )
            update["summary"] = str(reply.content)
            event["summary"] = update["summary"]
        elif strategy == "archive":
            first_turn = state["turn"] - len(turn_starts(messages)) + 1
            for n, turn_messages in enumerate(archived_turns(old)):
                number = first_turn + n
                runtime.store.put(
                    namespace,
                    f"turn-{number:03d}",
                    {"turn": number, "text": as_text(turn_messages, 4000)},
                )
        event["tokens_after"] = history_tokens(messages[len(old) :])
        update["compactions"] = [event]
        return update

    def model(state: SessionState):
        prefix = system
        if state.get("summary"):
            prefix += f"\n\n## 之前对话的摘要\n{state['summary']}"
        return {"messages": [bound.invoke([SystemMessage(prefix), *state["messages"]])]}

    def run_tools(state: SessionState):
        calls = state["messages"][-1].tool_calls
        with ContextThreadPoolExecutor(max_workers=max(len(calls), 1)) as pool:
            return {"messages": list(pool.map(lambda c: run_tool(by_name, c), calls))}

    def after_model(state: SessionState):
        if not state["messages"][-1].tool_calls:
            return END
        start = turn_starts(state["messages"])[-1]
        calls = sum(1 for m in state["messages"][start:] if isinstance(m, AIMessage))
        return "tools" if calls < MAX_MODEL_CALLS else END

    g = StateGraph(SessionState)
    g.add_node("compact", compact)
    g.add_node("model", model)
    g.add_node("tools", run_tools)
    g.add_edge(START, "compact")
    g.add_edge("compact", "model")
    g.add_conditional_edges("model", after_model, ["tools", END])
    g.add_edge("tools", "model")
    return g.compile(checkpointer=InMemorySaver(), store=store)


# ---------- Part A ----------
class Profile(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    greeting: str


def part_a(lines):
    lines += ["## Part A: Store, RemoveMessage, where to cut (no tokens)", ""]
    store = InMemoryStore()
    store.put(("users", "dev-1"), "prefs", {"timeout_seconds": 3, "project": "Orion"})

    def greet(state: Profile, runtime: Runtime):
        prefs = runtime.store.get(("users", "dev-1"), "prefs").value
        return {
            "greeting": f"{prefs['project']} uses a {prefs['timeout_seconds']}s timeout",
            "messages": [AIMessage("hi")],
        }

    g = StateGraph(Profile)
    g.add_node("greet", greet)
    g.add_edge(START, "greet")
    g.add_edge("greet", END)
    graph = g.compile(checkpointer=InMemorySaver(), store=store)
    a = graph.invoke(
        {"messages": [HumanMessage("thread A")]}, {"configurable": {"thread_id": "A"}}
    )
    b = graph.invoke(
        {"messages": [HumanMessage("thread B")]}, {"configurable": {"thread_id": "B"}}
    )
    lines.append(
        f"- A1 two threads, one store: A greeting={a['greeting']!r} messages={[m.content for m in a['messages']]}; "
        f"B greeting={b['greeting']!r} messages={[m.content for m in b['messages']]}"
    )

    msgs = [
        HumanMessage("q1", id="h1"),
        AIMessage("a1", id="a1"),
        HumanMessage("q2", id="h2"),
    ]
    kept = add_messages(msgs, [RemoveMessage(id="h1"), RemoveMessage(id="a1")])
    cleared = add_messages(
        msgs, [RemoveMessage(id=REMOVE_ALL_MESSAGES), HumanMessage("fresh", id="n")]
    )
    lines.append(
        f"- A2 RemoveMessage h1, a1 -> {[m.id for m in kept]}; REMOVE_ALL + new -> {[m.id for m in cleared]}"
    )

    convo = [
        HumanMessage("t1"),
        AIMessage(
            "",
            tool_calls=[
                {
                    "name": "find_symbol",
                    "args": {"name": "send"},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage("r1", tool_call_id="c1"),
        AIMessage("answer 1"),
        HumanMessage("t2"),
        AIMessage(
            "",
            tool_calls=[
                {
                    "name": "find_symbol",
                    "args": {"name": "x"},
                    "id": "c2",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage("r2", tool_call_id="c2"),
        AIMessage("answer 2"),
        HumanMessage("t3"),
        AIMessage("answer 3"),
    ]
    old, recent = split_old(convo)
    lines.append(
        f"- A3 keep 2 turns of 3: removed {[type(m).__name__ for m in old]}, kept starts with "
        f"{type(recent[0]).__name__}({recent[0].content!r}); every kept AI tool call has its result: "
        f"{all(any(isinstance(r, ToolMessage) and r.tool_call_id == c['id'] for r in recent) for m in recent if isinstance(m, AIMessage) for c in m.tool_calls)}"
    )

    session = build_session(
        ScriptedModel(messages=iter([AIMessage("ok")] * 1)),
        "archive",
        InMemoryStore(),
        "t",
    )
    lines.append(f"- graph nodes of a session: {sorted(session.get_graph().nodes)}")
    lines.append("")


# ---------- Part B ----------
def session_script():
    send = ct.read_source("httpx._client.Client.send")["location"]
    send_line = send.split(":")[1].split("-")[0]
    t08 = next(t for t in w12a.build_tasks() if t["id"] == "t08")
    turns = [
        (
            (
                "我在做一个叫 Orion 的计费服务, 用 httpx 0.29.0 调用支付网关。网关要求单次请求总超时不超过 3 秒, "
                "连接失败时最多重试 2 次。先帮我查一下同步 Client.send 定义在哪个文件第几行?"
            ),
            None,
        ),
        ("BaseClient._merge_url 被谁直接调用?", None),
        ("keepalive_expiry 默认是多少秒?", None),
        (t08["question"], None),
        ("AsyncClient.send 的直接调用者有哪些? 区分确认的和推测的。", None),
        ("文档里 event hooks 支持哪两种事件?", None),
        (
            "按我一开始说的网关要求, 给 Orion 写一段创建 httpx.Client 的代码, 超时和重试都要配置。",
            {"id": "R1", "all": ["3", "retries=2", "HTTPTransport"]},
        ),
        (
            "第 1 个问题查到的同步 Client.send 在 _client.py 第几行?",
            {"id": "R2", "all": [send_line]},
        ),
        (
            "第 4 个问题里, 确认受影响的同步 Client 方法有哪些? 直接列出来。",
            {"id": "R3", "all": t08["keywords"]},
        ),
        (
            "我的服务叫什么名字? 网关的超时要求是多少秒?",
            {"id": "R4", "all": ["Orion", "3"]},
        ),
    ]
    return turns


def grade(check, answer) -> bool:
    text = answer.replace(" ", "")
    return all(k.replace(" ", "") in text for k in check["all"])


def run_session(model, strategy):
    store = InMemoryStore()
    graph = build_session(chat_model(model, thinking=False), strategy, store, "s")
    config = {"configurable": {"thread_id": "s"}}
    turns = []
    for n, (question, check) in enumerate(session_script(), start=1):
        start = time.perf_counter()
        out = graph.invoke(
            {"messages": [HumanMessage(question)], "turn": n, "compactions": []}, config
        )
        messages = out["messages"]
        new = messages[turn_starts(messages)[-1] :]
        ai = [m for m in new if isinstance(m, AIMessage)]
        usage = [m.usage_metadata or {} for m in ai]
        calls = [c["name"] for m in ai for c in m.tool_calls]
        record = {
            "turn": n,
            "answer": ai[-1].content if ai else "",
            "tool_calls": calls,
            "prompt_tokens": sum(u.get("input_tokens", 0) for u in usage),
            "completion_tokens": sum(u.get("output_tokens", 0) for u in usage),
            "state_tokens_after": history_tokens(messages),
            "seconds": round(time.perf_counter() - start, 1),
        }
        if check:
            record["check"] = check["id"]
            record["correct"] = grade(check, record["answer"])
            record["recalled_with"] = sorted(set(calls))
        turns.append(record)
        print(
            f"   turn {n} [{strategy}] tools={calls} prompt={record['prompt_tokens']} "
            f"state={record['state_tokens_after']} {('correct=' + str(record['correct'])) if check else ''}"
        )
    compactions = out["compactions"]
    return {
        "model": model,
        "strategy": strategy,
        "turns": turns,
        "compactions": compactions,
        "summary": out.get("summary", ""),
        "archived": len(store.search(("archive", "s"), limit=100)),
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


def part_b(lines, pilot):
    store = load_store()
    if pilot:
        plan = [("scnet/SCNet-Max", s, 1) for s in ("full", "archive")]
    else:
        plan = [
            (m, s, n)
            for m, runs in RUNS.items()
            for s in STRATEGIES
            for n in range(1, runs + 1)
        ]
    jobs = [p for p in plan if f"{p[0]}:{p[1]}:{p[2]}" not in store]
    if jobs:
        estimates = {}
        for m, s, _ in jobs:
            estimates[m] = estimates.get(m, 0) + (
                80_000 if s == "full" else 65_000
            )  # pilot: 78K / 65K
        ensure_quota(estimates, margin=1.2)
    for model, strategy, n in jobs:
        print(f"== {model} {strategy} run {n}")
        store[f"{model}:{strategy}:{n}"] = run_session(model, strategy)
        save_store(store)

    lines += [
        "## Part B: 10-turn session, recall questions R1-R4"
        + (" (pilot)" if pilot else ""),
        "",
        "| model | strategy | runs | R1 constraint code | R2 line | R3 impact list | R4 name+timeout | recall turns re-calling code tools | recall turns using recall | prompt tok (all turns) | compaction tok | max state tok |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    models = ["scnet/SCNet-Max"] if pilot else list(RUNS)
    for model in models:
        for strategy in ("full", "archive") if pilot else STRATEGIES:
            runs = [r for k, r in store.items() if k.startswith(f"{model}:{strategy}:")]
            if not runs:
                continue
            cells = []
            for cid in ("R1", "R2", "R3", "R4"):
                ok = sum(
                    t["correct"]
                    for r in runs
                    for t in r["turns"]
                    if t.get("check") == cid
                )
                cells.append(f"{ok}/{len(runs)}")
            recall_turns = [t for r in runs for t in r["turns"] if t.get("check")]
            recode = sum(1 for t in recall_turns if set(t["tool_calls"]) & CODE_TOOLS)
            used_recall = sum(1 for t in recall_turns if "recall" in t["tool_calls"])
            prompt = sum(t["prompt_tokens"] for r in runs for t in r["turns"]) / len(
                runs
            )
            comp = sum(
                c.get("cost_tokens", 0) for r in runs for c in r["compactions"]
            ) / len(runs)
            peak = max(t["state_tokens_after"] for r in runs for t in r["turns"])
            lines.append(
                f"| {model} | {strategy} | {len(runs)} | {' | '.join(cells)} | {recode}/{len(recall_turns)} | "
                f"{used_recall}/{len(recall_turns)} | {prompt:.0f} | {comp:.0f} | {peak} |"
            )
    lines += ["", "Recall answers (first run of each):", ""]
    for model in models:
        for strategy in STRATEGIES:
            r = store.get(f"{model}:{strategy}:1")
            if not r:
                continue
            lines.append(
                f"- {model} {strategy}: compactions at turns {[c['turn'] for c in r['compactions']]}, archived turns {r['archived']}"
            )
            for t in r["turns"]:
                if t.get("check"):
                    lines.append(
                        f"  - {t['check']} {'Y' if t['correct'] else 'N'} tools={t['tool_calls']} answer={t['answer'][:160]!r}"
                    )
            if r["summary"]:
                lines.append(f"  - final summary: {r['summary'][:600]!r}")
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 13d memory and context — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    if mode == "offline":
        part_a(lines)
    else:
        part_b(lines, pilot=mode == "pilot")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §4) ===
# 1. checkpointer 里的 State、Store、真正发给模型的上下文, 三者分别是什么? 哪个跨 thread?
# 2. 为什么切窗口只能在用户消息处切? 切在 assistant 的 tool_calls 和 tool 结果中间会怎样?
# 3. 摘要压缩和"硬切 + 归档"各会丢什么、各要多花什么?
# 4. 回忆题答对了, 但模型又调用了一次代码库工具, 这算记住了吗? 为什么要单独统计?
# 5. 第 15 周做 Agent Runtime 时, 你会选哪种策略作为默认? 依据是本任务里的哪个数字?
