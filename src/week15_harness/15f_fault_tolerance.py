"""
第15周 - 任务 f: 容错与降级 —— 只重试暂时性错误、单步超时、熔断器、换模型、降级回答; 故障注入下的成功率和成本

基于 15a 的 Runtime 和第 13 周的 react_graph 扩展。已经有的: react_graph 的模型节点只重试暂时性错误(MODEL_RETRY, 第 13 周),
工具的业务错误 / 参数错误转成 ToolMessage(第 4 周)。没有的: 工具后端连不上时整个运行直接崩溃(15a 试跑时 search_docs 断连就是这样)、
工具卡住没有超时、一个工具一直坏时 Agent 会反复调用、主模型整个不可用时没有备用。
新增 `framework/resilience.py`: resilient_tools(超时 + 只重试暂时性错误 + 熔断器)、FallbackChat(换模型)、故障注入工具。

=== 本任务完成后你需要掌握的 ===

1. 先分类再处理(第 4 周的失败分类在这里落到代码): 暂时性错误(连不上、限流)-> 有限次退避重试; 超时 -> 不重试(慢的后端通常一直慢);
   业务错误 / 参数错误 -> 不重试, 交给模型; 一直失败 -> 熔断。最后都要变成模型读得懂的错误结果, 而不是让整个运行崩溃
2. 熔断器(circuit breaker): 连续失败 N 次就"打开", 之后的调用直接返回"暂时不可用", 不再打到后端; 冷却时间过后"半开", 放一次试探调用。
   它省的是: 对一个已经坏掉的后端的重复重试(时间和后端压力), 以及模型反复调用坏工具的步数
3. 换模型(fallback)和重试是两回事: 重试是"等一会儿再试同一个", 换模型是"马上换一个"。主模型整个不可用时, 重试只会把时间耗完再失败;
   额度用完的 429 不该重试, 但应该换模型(另一个模型有自己的额度)
4. 降级(degradation): 全部失败时给用户一个明确的"现在做不了 + 已经做了什么", 而不是一段报错堆栈
5. 容错要在故障注入(fault injection)下量: 同样的故障序列, 不同的处理方式下成功率、token、耗时各是多少

=== 本任务不需要关心的 ===

- 补偿(把已经做了的副作用撤回): 15a 用幂等键避免了重复; 撤回要看具体业务(把工单标成"已取消"), 这里不实现
- 分布式场景的熔断(多个进程共享熔断状态, 要放进 Redis 一类的存储)-> 本项目单进程
- 重试预算(整个系统每秒最多重试多少次, 防止故障时重试放大流量)-> 只在 notes 里提

=== 练习 ===

Part A 离线(脚本模型, 不花 token): 熔断器的状态变化(用假时钟); 暂时性错误重试、业务错误不重试;
  卡住 30 秒的工具加 3 秒超时; FallbackChat 只在连接错误时换模型; 主模型和备用都不可用时的降级回答
Part B 工具故障(真实模型 SCNet-Max 关思考, hard_tasks 8 题; 故障序列由 (题, 工具, 第几次调用) 的哈希决定, 各配置相同):
  T0 无故障 / T1 30% 的工具调用连不上、不处理 / T2 30% 故障、错误交给模型 / T3 30% 故障、重试 2 次 /
  T4 get_impact 一直坏、重试 2 次 / T5 get_impact 一直坏、重试 2 次 + 熔断(连续 3 次失败, 每次运行一个熔断器) /
  T6 同 T5, 但 8 题共用一个熔断器(服务里熔断器是跨请求共享的)
  交叉验证: 方舟 glm-5.3-flash 跑 T2、T5(模型怎么对待错误结果、会不会绕开坏掉的工具)
Part C 模型故障(SCNet-Max 为主模型, 备用 方舟 doubao-seed-2.1-pro 关思考):
  M1 主模型 30% 的调用连不上、只靠重试(react_graph 的 MODEL_RETRY)/ M2 同上 + 换模型 /
  M3 主模型一直不可用、只靠重试(2 题: 这是机制, 结果确定)/ M4 主模型一直不可用 + 换模型

运行: python 15f_fault_tolerance.py offline
      python 15f_fault_tolerance.py tools [--model M] [--configs T0,T2] [ids]
      python 15f_fault_tolerance.py models [--configs M1,M2] [ids]
结果追加到 devenv_temp/test_results/week15/15f_fault_tolerance.md; 运行记录在 15f_runs.json

=== 实际完成情况(2026-12-14) ===

- 工具故障 30%: 不处理时 8 次崩溃 6 次; 错误交给模型 7/8(错的那次把 retryable: false 读成"不能再试"); 自动重试 8/8、token 少 27%
- get_impact 一直坏: 每次运行一个熔断器时 0 次短路(模型调用 1-2 次就改用 get_callers, 攒不够 3 次失败);
  8 题共用一个熔断器(T6, 补做)才起作用, 重试从 14 次降到 6 次; glm-5.3-flash 交叉验证 T2 / T5 都 8/8
- 模型故障: 30% 连不上时只靠重试 8/8 但每题多等 22 秒, 换模型不用等; 主模型完全不可用时只靠重试等 150 秒后降级, 换到 doubao 8/8
- 本周总结见 docs/notes.md §7
"""

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from framework.resilience import (
    CircuitBreaker,
    FallbackChat,
    FlakyChat,
    TransientToolError,
    inject_tool_faults,
    resilient_tools,
)
from framework.tools import BusinessError
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

ct.DOCS_RERANKER = DOCS_RERANKER
w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week15"
REPORT_PATH = RESULTS_DIR / "15f_fault_tolerance.md"
STORE_PATH = RESULTS_DIR / "15f_runs.json"
MODEL = "scnet/SCNet-Max"
FALLBACK = "ark/doubao-seed-2.1-pro"
MAX_CALLS = 12
FAULT_RATE = 30
DEGRADED = "系统暂时无法完成这个分析(模型服务不可用), 请稍后重试; 任务已保存, 恢复后从中断处继续(15a 的 checkpoint)。"
TOOL_CONFIGS = ["T0", "T1", "T2", "T3", "T4", "T5", "T6"]
MODEL_CONFIGS = ["M1", "M2", "M3", "M4"]


def _hash(*parts) -> int:
    return (
        int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)
        % 100
    )


def fault_plan(task_id: str, config: str):
    def plan(name, n):
        if config in ("T1", "T2", "T3"):
            return "error" if _hash(task_id, name, n) < FAULT_RATE else None
        if config in ("T4", "T5") and name == "get_impact":
            return "error"
        return None

    return plan


_SHARED: dict = {}


def tools_for(task_id: str, config: str, log: list):
    base = to_langchain()
    if config == "T6":
        # one breaker for every task in this process, as a service would have (T5 builds a new one per run)
        if "tools" not in _SHARED:
            _SHARED["log"] = []
            _SHARED["tools"] = resilient_tools(
                inject_tool_faults(base, fault_plan("", "T5")),
                retries=2,
                backoff=0.2,
                breaker_threshold=3,
                cooldown=3600,
                log=_SHARED["log"],
            )
        _SHARED["start"] = len(_SHARED["log"])
        return _SHARED["tools"]
    if config == "T0":
        return base
    faulty = inject_tool_faults(base, fault_plan(task_id, config))
    if config == "T1":
        return faulty
    opts = {
        "T2": {},
        "T3": {"retries": 2, "backoff": 0.2},
        "T4": {"retries": 2, "backoff": 0.2},
        "T5": {"retries": 2, "backoff": 0.2, "breaker_threshold": 3},
    }[config]
    return resilient_tools(faulty, log=log, **opts)


# ---------- Part A ----------
def part_a(lines):
    lines += ["## Part A: offline", ""]
    now = [0.0]
    b = CircuitBreaker(threshold=3, cooldown=60, clock=lambda: now[0])
    states = []
    for ok in (False, False, False):
        b.record(ok)
        states.append(b.state)
    now[0] = 61
    states.append(b.state)
    b.record(False)
    states.append(b.state)
    now[0] = 130
    b.record(True)
    states.append(b.state)
    lines.append(
        f"- breaker: fail x3 -> {states[:3]}; +61 s -> {states[3]}; trial fails -> {states[4]}; +69 s, trial ok -> {states[5]}; trips {b.trips}"
    )

    calls = {"flaky": 0, "biz": 0}

    @tool
    def flaky(x: str) -> str:
        """Fails twice, then works."""
        calls["flaky"] += 1
        if calls["flaky"] <= 2:
            raise TransientToolError("down")
        return "ok"

    @tool
    def biz(x: str) -> str:
        """Business error."""
        calls["biz"] += 1
        raise BusinessError("no such city")

    @tool
    def stuck(x: str) -> str:
        """Takes 30 s."""
        time.sleep(30)
        return "late"

    log: list = []
    f, bz, st = resilient_tools(
        [flaky, biz, stuck], retries=2, backoff=0.1, timeout=3, log=log
    )
    out_f = f.invoke({"x": "a"})
    try:
        bz.invoke({"x": "a"})
        out_b = "returned"
    except BusinessError as e:
        out_b = f"raised BusinessError({e}) for run_tool to report"
    t0 = time.monotonic()
    out_s = st.invoke({"x": "a"})
    lines += [
        f"- transient twice then ok, retries=2: {out_f!r} after {calls['flaky']} calls",
        f"- business error: called {calls['biz']} time(s), {out_b}",
        f"- 30 s tool with a 3 s timeout: returned after {time.monotonic() - t0:.1f} s: {out_s[:90]}",
    ]

    ok_model = ScriptedModel(messages=iter([AIMessage("from fallback")]))
    dead = FlakyChat(
        ScriptedModel(messages=iter([AIMessage("never")])), plan=lambda n: True
    )
    reply = FallbackChat(dead, [ok_model]).invoke([HumanMessage("q")])
    lines.append(f"- FallbackChat with a dead primary: {reply.content!r}")

    class Boom(ScriptedModel):
        def _generate(self, *a, **k):
            raise ValueError("a bug, not an outage")

    try:
        FallbackChat(
            Boom(messages=iter([])), [ScriptedModel(messages=iter([AIMessage("x")]))]
        ).invoke([HumanMessage("q")])
        lines.append("- FallbackChat on a ValueError: fell back (BUG)")
    except ValueError:
        lines.append(
            "- FallbackChat on a ValueError: not handled, raised (a bug should surface, not be hidden by a fallback)"
        )

    both_dead = FallbackChat(
        FlakyChat(ScriptedModel(messages=iter([])), plan=lambda n: True),
        [FlakyChat(ScriptedModel(messages=iter([])), plan=lambda n: True)],
    )
    lines.append(f"- both models down, degraded answer: {degraded_answer(both_dead)!r}")
    lines.append("")
    print("\n".join(lines))


def degraded_answer(llm) -> str:
    graph = build_react_graph(
        llm, to_langchain(["find_symbol"]), system_prompt="s", max_model_calls=2
    )
    try:
        graph.invoke({"messages": [HumanMessage("q")]}, {"recursion_limit": 10})
        return "answered"
    except ModelConnectionError:
        return DEGRADED


# ---------- runs ----------
def load_store():
    return json.loads(STORE_PATH.read_text("utf-8")) if STORE_PATH.exists() else {}


def save_store(store):
    merged = {**load_store(), **store}
    STORE_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=1), "utf-8")


def run_graph(llm, tools, task) -> dict:
    stats = w13e.CallStats()
    graph = build_react_graph(
        llm, tools, system_prompt=w12a.SYSTEM, max_model_calls=MAX_CALLS
    )
    start = time.perf_counter()
    try:
        msgs = graph.invoke(
            {"messages": [HumanMessage(task["question"])]}, {"callbacks": [stats]}
        )["messages"]
        crashed = None
    except (TransientToolError, ModelConnectionError, ModelRateLimitError) as e:
        # the outages this experiment injects (or a real 429); anything else is a bug and should surface
        msgs, crashed = [], f"{type(e).__name__}: {str(e)[:200]}"
    answer = (
        msgs[-1].content
        if msgs and isinstance(msgs[-1], AIMessage) and not msgs[-1].tool_calls
        else ""
    )
    n_tools = sum(len(m.tool_calls) for m in msgs if isinstance(m, AIMessage))
    return {
        "crashed": crashed,
        "answer": answer[:3000] if not crashed else DEGRADED,
        "correct": bool(not crashed and grade_hard(task, answer, n_tools)),
        "tool_calls": n_tools,
        "tool_error_results": sum(
            1
            for m in msgs
            if isinstance(m, ToolMessage) and '"ok": false' in str(m.content)
        ),
        "model_calls": stats.calls,
        "prompt_tokens": stats.input_tokens,
        "completion_tokens": stats.output_tokens,
        "seconds": round(time.perf_counter() - start, 1),
        "mentions_failure": any(
            k in answer
            for k in ("不可用", "失败", "超时", "熔断", "无法调用", "调用出错", "报错")
        ),
    }


def run_tools_job(model, task, config) -> dict:
    from framework.lc import chat_model

    log: list = []
    rec = run_graph(
        chat_model(model, thinking=False), tools_for(task["id"], config, log), task
    )
    if config == "T6":
        log = _SHARED["log"][_SHARED["start"] :]
    rec.update(
        retries=sum(1 for e in log if e["event"] == "retry"),
        short_circuits=sum(1 for e in log if e["event"] == "short_circuit"),
        impact_calls=sum(
            1 for e in log if e["tool"] == "get_impact" and e["event"] != "retry"
        ),
    )
    return rec


def run_model_job(task, config) -> dict:
    from framework.lc import chat_model

    primary = chat_model(MODEL, thinking=False)
    rate = 1.0 if config in ("M3", "M4") else FAULT_RATE / 100
    flaky = FlakyChat(
        primary, plan=lambda n: _hash(task["id"], "model", n) < rate * 100
    )
    llm = (
        FallbackChat(flaky, [chat_model(FALLBACK, thinking=False)])
        if config in ("M2", "M4")
        else flaky
    )
    rec = run_graph(llm, to_langchain(), task)
    rec.update(injected=flaky.injected, primary_calls=flaky.calls)
    return rec


def run_jobs(kind, model, configs, ids):
    from framework.free_models import ensure_quota

    store = load_store()
    tasks = [t for t in build_hard_tasks() if not ids or t["id"] in ids]
    if kind == "models" and "M3" in configs and not ids:
        m3 = [t["id"] for t in tasks[:2]]
    jobs = []
    for c in configs:
        for t in tasks:
            if kind == "models" and c == "M3" and not ids and t["id"] not in m3:
                continue
            key = f"{kind}|{model}|{c}|{t['id']}"
            if key not in store:
                jobs.append((t, c, key))
    if jobs:
        ensure_quota(
            {model: 15_000 * len(jobs)},
            margin=1.15 if model.startswith("ark/") else 1.3,
        )
        if kind == "models":
            fb = sum(
                15_000 if c == "M4" else 5_000 if c == "M2" else 0 for _, c, _ in jobs
            )
            if fb:
                # Ark stops by itself when the free quota is gone (safe mode)
                ensure_quota({FALLBACK: fb}, margin=1.15)
    for task, config, key in jobs:
        print(f"== {key}", flush=True)
        rec = (
            run_tools_job(model, task, config)
            if kind == "tools"
            else run_model_job(task, config)
        )
        rec.update(
            task=task["id"],
            config=config,
            kind=kind,
            model=model,
            provider=model.split("/")[0],
        )
        print(
            {
                k: rec.get(k)
                for k in (
                    "crashed",
                    "correct",
                    "tool_error_results",
                    "retries",
                    "short_circuits",
                    "injected",
                    "prompt_tokens",
                    "seconds",
                )
            },
            flush=True,
        )
        store[key] = rec
        save_store(store)


def report():
    store = load_store()
    lines = [
        f"# 15f fault tolerance ({time.strftime('%Y-%m-%d %H:%M')})",
        "",
        "| kind | model | config | runs | crashed | correct | error results seen by the model | retries | short circuits | get_impact calls | injected model errors | prompt tokens | seconds (mean) | answer mentions the failure |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = {}
    for r in store.values():
        groups.setdefault((r["kind"], r["model"], r["config"]), []).append(r)
    for (kind, m, c), rs in sorted(groups.items()):
        n = len(rs)
        lines.append(
            f"| {kind} | {m} | {c} | {n} | {sum(bool(r['crashed']) for r in rs)} | {sum(r['correct'] for r in rs)}/{n} | "
            f"{sum(r['tool_error_results'] for r in rs)} | {sum(r.get('retries', 0) for r in rs)} | {sum(r.get('short_circuits', 0) for r in rs)} | "
            f"{sum(r.get('impact_calls', 0) for r in rs)} | {sum(r.get('injected', 0) for r in rs)} | {sum(r['prompt_tokens'] for r in rs)} | "
            f"{sum(r['seconds'] for r in rs) / n:.0f} | {sum(r['mentions_failure'] for r in rs)} |"
        )
    lines.append("")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    if args[0] == "offline":
        lines = [f"# 15f fault tolerance ({time.strftime('%Y-%m-%d %H:%M')})", ""]
        part_a(lines)
        with REPORT_PATH.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return
    if args[0] == "report":
        report()
        return
    kind, args = args[0], args[1:]
    model, configs = MODEL, TOOL_CONFIGS if kind == "tools" else MODEL_CONFIGS
    if "--model" in args:
        i = args.index("--model")
        model = args.pop(i + 1)
        args.pop(i)
    if "--configs" in args:
        i = args.index("--configs")
        configs = args.pop(i + 1).split(",")
        args.pop(i)
    run_jobs(kind, model, configs, set(args))


if __name__ == "__main__":
    main()


# === 讲给我听 ===
# 1. 暂时性错误、超时、业务错误、一直失败, 各该怎么处理? 为什么超时不重试?
# 2. 熔断器省了什么? 没有熔断时, 一个一直坏的工具会让 Agent 怎么样?
# 3. 主模型完全不可用时, 只靠重试会发生什么? 换模型时要注意什么(为什么不能对所有异常都换)?
# 4. 降级回答应该包含什么? 为什么不能把异常堆栈直接给用户?
# 5. 为什么故障注入要让各配置看到"相同的故障序列"?
