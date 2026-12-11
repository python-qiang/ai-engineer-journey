"""
第14周 - 任务 d: 成本与延迟监控 —— 从 trace 算指标、设告警, 再看缓存能省多少

基于 14a / 14c 的 trace(framework/tracing.py)扩展。顺带还第 10 周留下的工程欠账:
embedding 缓存从每个模型一个 JSON 文件(qwen3-vl-embedding 的到了 140 MB, 每次新查询整个重写)换成 SQLite(framework/caching.py)。

=== 本任务完成后你需要掌握的 ===

1. 指标从 trace 里算: 每次运行的 token、模型调用次数、总耗时; 每个 span 的耗时; 错误和重试的比例
2. 看分位数不看平均: P50(中位数)说明一般情况, P95 / P99 说明最慢的那 5% / 1% 有多慢; 平均值会被少数极慢的请求拉偏
3. 告警规则要基于基线: 先量出正常情况的分布(比如每次运行 token 的 P95), 再定阈值; 拍脑袋的阈值要么天天响, 要么从来不响。
   两种粒度: 单次模型调用(上下文太长)和一次运行的累计(循环太多次)
4. 缓存: 精确匹配缓存(同样的 messages + 同样的模型参数 -> 直接返回上次的结果)对 Agent 的收益和风险:
   完全相同的请求才命中; 工具结果变了缓存不知道(过期); 会把模型本来的随机性固定住
5. 成本 = token × 单价; 单价按平台账单为准, 本项目用免费额度, 只统计 token

=== 本任务不需要关心的 ===

- 预算超限时自动停止 Agent -> 第 15 周(这里只告警)
- 语义缓存(问题意思相近就命中): 误命中的代价高, 只了解
- 平台的 prompt cache(第 2 周 04d): 是服务端对相同前缀打折, 和这里的客户端缓存是两回事

=== 练习 ===

Part A 新跑一批: hard_tasks 8 道题的 ReAct, SCNet-Max 每题 3 次、百炼 deepseek-v4.1-flash-1017 每题 1 次, 都存 trace
Part B 指标: 每次运行的 token / 耗时 / 模型调用的 P50 / P95 / 最大值, 模型调用和工具调用 span 的耗时分位数, 错误 span; 两个平台对比;
       14a / 14c 的 trace 也一起算(不同设计: ReAct / P&E / 多 Agent)
Part C 告警: 单次模型调用 input token > 5000(大纲原题)、一次运行累计 token > 基线 P95 的 1.5 倍、有错误 span、
       事实性问题一次工具都没调用; 看哪些运行会响, 是不是真有问题
Part D 缓存: D1 embedding 缓存 JSON vs SQLite(加载、查一条、写一条的耗时, 文件大小); D2 LLM 精确缓存: 同一道题跑两次,
       第二次的 token 和耗时; system prompt 改一个字是否还命中

运行: python 14d_cost_latency.py collect   (Part A, 花 token)
      python 14d_cost_latency.py report    (Part B、C, 只读 trace)
      python 14d_cost_latency.py cache     (Part D)
报告追加到 devenv_temp/test_results/week14/14d_cost_latency.md

=== 实际完成情况(2026-12-11) ===

- 32 次 ReAct(SCNet 24、百炼 deepseek 8): 每次运行 input token P50 约 5.2-5.5K、P95 约 12-14K, 同一题 3 次最多差 1.8 倍(h03 8.5K-15.6K);
  单次模型调用 P50 2.4-2.9 s、P95 5.9-6.3 s; 新查询的 search_docs(里面要调重排模型)3.6-7.3 s, 是工具里唯一慢的
- 第一次汇总时所有 trace 的 model 字段都是 None: tracer.save 把 span 自己的 model 写在了运行属性后面、把它覆盖了, 已修(运行属性优先, span 的另存 span_model)
- 告警: "单次调用 > 5000 token" 在 ReAct 上 32 次里响了 0-3 次(两次收集结果不同), 方案 B 6 次响 4 次; 按基线 P95 的 1.5 倍定的累计阈值只在 P&E / 方案 B 上响;
  答错的 5 次里只有 3 次被任一规则抓到 —— 成本 / 延迟告警不是质量检查
- embedding 缓存换 SQLite: 文件 139 MB -> 53 MB, 打开从 2.9 s 到几乎 0, 每加一条从 5.4 s(整个文件重写)到 45 ms; 迁移后所有向量和 JSON 完全一致, 检索结果不变
- LLM 精确缓存在 Agent 里只能命中第一次调用: 命中时 LangChain 给返回的消息加了 usage_metadata.total_cost=0, 这条消息进了历史, 下一次调用的缓存 key 就变了;
  命中的调用仍带着原来的 token 数, 只看 usage 会把没花的钱算进去(tracer 用 total_cost=0 标记命中)
- 详见 docs/notes.md §4

=== 提示 ===

- 一次运行的 token 用 llm span 的 input_tokens 加起来; 嵌套 Agent 的 span 也在同一个 trace 里, 不要漏
- P&E / 多 Agent 的 trace 里有并行的 span, 耗时用根 span 的时间, 不要把子 span 加起来
"""

import importlib
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage

from framework.caching import SqliteLLMCache, VectorCache
from framework.embeddings import CACHE_DIR
from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.tracing import SpanTracer
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week14"
TRACES = RESULTS_DIR / "traces_14d.jsonl"
REPORT_PATH = RESULTS_DIR / "14d_cost_latency.md"
RUNS = {"scnet/SCNet-Max": 3, "deepseek-v4.1-flash-1017": 1}
CALL_TOKEN_ALERT = 5_000


def _pct(values, q):
    return float(np.percentile(values, q)) if values else 0.0


# ---------- loading traces ----------
def load_runs(path: Path, key_fields) -> dict[str, list[dict]]:
    """Spans grouped by run (the run attributes tracer.save wrote on every line)."""
    runs = defaultdict(list)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            runs[tuple(row.get(f) for f in key_fields)].append(row)
    return runs


def run_metrics(spans):
    ids = {s["id"] for s in spans}
    roots = [s for s in spans if s["parent"] not in ids]
    root = max(roots, key=lambda s: (s["end"] or s["start"]) - s["start"])
    llm = [s for s in spans if s["kind"] == "llm"]
    tool = [s for s in spans if s["kind"] == "tool"]
    return {
        "wall": (root["end"] or root["start"]) - root["start"],
        "input_tokens": sum(s["input_tokens"] for s in llm),
        "output_tokens": sum(s["output_tokens"] for s in llm),
        "llm_calls": len(llm),
        "tool_calls": len(tool),
        "llm_latencies": [s["end"] - s["start"] for s in llm if s["end"]],
        "tool_latencies": [s["end"] - s["start"] for s in tool if s["end"]],
        "errors": [
            f"{s['kind']}:{s['name']}: {s['error'][:80]}"
            for s in spans
            if s.get("error")
        ],
        "max_call_tokens": max((s["input_tokens"] for s in llm), default=0),
    }


# ---------- Part A ----------
class BudgetAlert(BaseCallbackHandler):
    """Live alert: one model call above CALL_TOKEN_ALERT input tokens. Only records; stopping the run is week 15."""

    def __init__(self, limit=CALL_TOKEN_ALERT):
        self.limit = limit
        self.alerts = []
        self.calls = 0

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        for gens in response.generations:
            for g in gens:
                usage = (
                    getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                )
                if usage.get("input_tokens", 0) > self.limit:
                    self.alerts.append((self.calls, usage["input_tokens"]))


def collect(lines):
    tasks = build_hard_tasks()
    done = load_runs(TRACES, ("model", "task", "n"))
    jobs = [
        (m, t, n)
        for m, r in RUNS.items()
        for t in tasks
        for n in range(1, r + 1)
        if (m, t["id"], n) not in done
    ]
    if jobs:
        est = defaultdict(int)
        for m, _, _ in jobs:
            est[m] += 8_000
        ensure_quota(dict(est), margin=1.5)
    alerts = []
    for model, task, n in jobs:
        print(f"== {model} {task['id']} {n}")
        tracer, budget = SpanTracer(), BudgetAlert()
        graph = build_react_graph(
            chat_model(model, thinking=False),
            to_langchain(),
            system_prompt=w12a.SYSTEM,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        out = graph.invoke(
            {"messages": [HumanMessage(task["question"])]},
            {"callbacks": [tracer, budget]},
        )
        tools = sum(1 for s in tracer.spans.values() if s.kind == "tool")
        correct = grade_hard(task, out["messages"][-1].content, tools)
        tracer.save(
            TRACES, model=model, task=task["id"], n=n, correct=correct, design="react"
        )
        if budget.alerts:
            alerts.append((model, task["id"], n, budget.alerts))
    lines += [
        "## Part A: collected",
        "",
        f"- new runs {len(jobs)}; live budget alerts (call #, input tokens): {alerts}",
        "",
    ]


# ---------- Part B / C ----------
def summary_rows(groups):
    rows = []
    for name, runs in groups.items():
        ms = [run_metrics(spans) for spans in runs]
        if not ms:
            continue
        tok = [m["input_tokens"] for m in ms]
        wall = [m["wall"] for m in ms]
        calls = [m["llm_calls"] for m in ms]
        llm_lat = [x for m in ms for x in m["llm_latencies"]]
        tool_lat = [x for m in ms for x in m["tool_latencies"]]
        rows.append(
            (
                name,
                len(ms),
                f"{_pct(tok, 50):.0f} / {_pct(tok, 95):.0f} / {max(tok)}",
                f"{_pct(calls, 50):.0f} / {_pct(calls, 95):.0f} / {max(calls)}",
                f"{_pct(wall, 50):.1f} / {_pct(wall, 95):.1f} / {max(wall):.1f}",
                f"{_pct(llm_lat, 50):.1f} / {_pct(llm_lat, 95):.1f} / {_pct(llm_lat, 99):.1f} / {max(llm_lat, default=0):.1f}",
                f"{_pct(tool_lat, 50) * 1000:.0f} / {_pct(tool_lat, 95) * 1000:.0f} / {max(tool_lat, default=0) * 1000:.0f}",
                sum(1 for m in ms if m["errors"]),
                f"{np.mean(wall):.1f}",
            )
        )
    return rows


def report(lines):
    d14 = load_runs(TRACES, ("model", "task", "n"))
    groups = defaultdict(list)
    for (model, _, _), spans in d14.items():
        groups[f"14d ReAct / {model}"].append(spans)
    # 14a / 14c traces were saved before the tracer.save fix: their `model` field is the span's own model,
    # so group by the other run attributes (14c's key already contains the model)
    runs_14c = json.loads((RESULTS_DIR / "14c_runs.json").read_text(encoding="utf-8"))
    for (key,), spans in load_runs(RESULTS_DIR / "traces_14c.jsonl", ("key",)).items():
        design, model = key.split(":")[0], ":".join(key.split(":")[1:-2])
        spans[0]["correct"] = runs_14c.get(key, {}).get("correct")
        groups[f"14c {design} / {model}"].append(spans)
    for (design, task, at), spans in load_runs(
        RESULTS_DIR / "traces_14a.jsonl", ("design", "task", "at")
    ).items():
        groups[f"14a {design} / scnet/SCNet-Max"].append(spans)
    lines += [
        "## Part B: metrics from traces",
        "",
        "| group | runs | input tok per run P50 / P95 / max | model calls P50 / P95 / max | run seconds P50 / P95 / max | model call s P50 / P95 / P99 / max | tool call ms P50 / P95 / max | runs with error spans | mean run s |",
        "|---|---|---|---|---|---|---|---|---|",
        *[f"| {' | '.join(map(str, r))} |" for r in summary_rows(groups)],
        "",
    ]
    # ---- Part C ----
    scnet = [run_metrics(s) for (m, _, _), s in d14.items() if m == "scnet/SCNet-Max"]
    baseline = _pct([m["input_tokens"] for m in scnet], 95)
    run_limit = 1.5 * baseline
    tasks = {t["id"]: t for t in build_hard_tasks()}
    lines += [
        "## Part C: alert rules over all traced runs",
        "",
        f"- rule 1: one model call > {CALL_TOKEN_ALERT} input tokens",
        f"- rule 2: run total > 1.5 × P95 of the 14d SCNet ReAct runs = {run_limit:.0f} input tokens",
        "- rule 3: any span with an error",
        "- rule 4: no tool call at all (every hard task needs tools)",
        "",
        "| group | runs | rule 1 | rule 2 | rule 3 | rule 4 | wrong answers | wrong answers caught by any rule |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, runs in groups.items():
        ms = [run_metrics(s) for s in runs]
        flags = []
        for spans, m in zip(runs, ms):
            correct = spans[0].get("correct")
            r = (
                m["max_call_tokens"] > CALL_TOKEN_ALERT,
                m["input_tokens"] > run_limit,
                bool(m["errors"]),
                m["tool_calls"] == 0,
            )
            flags.append((r, correct))
        wrong = [f for f in flags if f[1] is False]
        lines.append(
            f"| {name} | {len(ms)} | {sum(f[0][0] for f in flags)} | {sum(f[0][1] for f in flags)} | {sum(f[0][2] for f in flags)} | "
            f"{sum(f[0][3] for f in flags)} | {len(wrong) if any(f[1] is not None for f in flags) else '-'} | "
            f"{sum(1 for f in wrong if any(f[0]))} |"
        )
    lines.append("")
    by_task = defaultdict(list)
    for (m, t, _), s in d14.items():
        if m == "scnet/SCNet-Max":
            by_task[t].append(run_metrics(s)["input_tokens"])
    lines += [
        "14d SCNet ReAct input tokens per run, by task (3 runs each):",
        "",
        *[
            f"- {t} ({tasks[t]['kind']}): {sorted(v)}"
            for t, v in sorted(by_task.items())
        ],
        "",
    ]
    errors = [
        (k, run_metrics(s)["errors"])
        for k, s in d14.items()
        if run_metrics(s)["errors"]
    ]
    lines += [f"- error spans in 14d runs: {errors or 'none'}", ""]


# ---------- Part D ----------
def bench_json(path: Path):
    t = time.perf_counter()
    data = json.loads(path.read_text(encoding="utf-8"))
    load = time.perf_counter() - t
    key = next(iter(data))
    t = time.perf_counter()
    _ = data[key]
    get = time.perf_counter() - t
    data["14d-bench|x"] = data[key]
    tmp = Path("/tmp/14d_bench.json")
    t = time.perf_counter()
    tmp.write_text(json.dumps(data), encoding="utf-8")
    write = time.perf_counter() - t
    tmp.unlink()
    return load, get, write, key, len(data) - 1


def bench_sqlite(path: Path, key):
    tmp = Path("/tmp/14d_bench.sqlite")
    shutil.copy(path, tmp)
    t = time.perf_counter()
    cache = VectorCache(tmp)
    load = time.perf_counter() - t
    t = time.perf_counter()
    vec = cache[key]
    get = time.perf_counter() - t
    t = time.perf_counter()
    cache.update({"14d-bench|x": vec})
    write = time.perf_counter() - t
    tmp.unlink()
    return load, get, write


def cache_part(lines):
    json_path = CACHE_DIR / "qwen3-vl-embedding.json"
    sqlite_path = CACHE_DIR / "qwen3-vl-embedding.sqlite"
    jl, jg, jw, key, n = bench_json(json_path)
    sl, sg, sw = bench_sqlite(sqlite_path, key)
    lines += [
        "## Part D1: embedding cache, JSON vs SQLite (qwen3-vl-embedding)",
        "",
        "| | entries | file MB | open / load s | one lookup ms | add one vector ms |",
        "|---|---|---|---|---|---|",
        f"| JSON (weeks 5-13) | {n} | {json_path.stat().st_size / 1e6:.0f} | {jl:.2f} | {jg * 1000:.3f} | {jw * 1000:.0f} (rewrite the whole file) |",
        f"| SQLite (14d) | {n} | {sqlite_path.stat().st_size / 1e6:.0f} | {sl:.3f} | {sg * 1000:.3f} | {sw * 1000:.1f} |",
        "",
    ]
    # ---- D2: exact-match LLM cache ----
    db = RESULTS_DIR / "14d_llm_cache.sqlite"
    if db.exists():
        db.unlink()
    cache = SqliteLLMCache(db)
    task = next(t for t in build_hard_tasks() if t["id"] == "h04")
    ensure_quota({"scnet/SCNet-Max": 20_000}, margin=1.5)
    rows = []
    for label, system in [
        ("first run", w12a.SYSTEM),
        ("same request again", w12a.SYSTEM),
        ("system prompt + one char", w12a.SYSTEM + "。"),
    ]:
        tracer = SpanTracer()
        llm = chat_model("scnet/SCNet-Max", thinking=False, cache=cache)
        graph = build_react_graph(
            llm,
            to_langchain(),
            system_prompt=system,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        hits, misses = cache.hits, cache.misses
        start = time.perf_counter()
        out = graph.invoke(
            {"messages": [HumanMessage(task["question"])]}, {"callbacks": [tracer]}
        )
        seconds = time.perf_counter() - start
        llm_spans = [s for s in tracer.spans.values() if s.kind == "llm"]
        rows.append(
            f"| {label} | {cache.hits - hits} / {cache.misses - misses} | "
            f"{sum(1 for s in llm_spans if s.attrs.get('cache_hit'))} | {sum(s.input_tokens for s in llm_spans)} | "
            f"{sum(s.input_tokens for s in llm_spans if not s.attrs.get('cache_hit'))} | "
            f"{sum(1 for s in tracer.spans.values() if s.kind == 'tool')} | {seconds:.1f} | {out['messages'][-1].content[:60]!r} |"
        )
    lines += [
        "## Part D2: exact-match LLM cache (SCNet-Max, h04, ReAct)",
        "",
        "| run | cache hits / misses | spans flagged as hits (total_cost=0) | input tokens recorded | input tokens actually sent | tool calls executed | seconds | answer |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "report"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 14d cost and latency — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    {"collect": collect, "report": report, "cache": cache_part}[mode](lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §4) ===
# 1. 为什么延迟要看 P95 / P99 而不是平均? 你的数据里平均和 P50 差多少?
# 2. "单次模型调用 > 5000 token" 这条告警在这批数据上响了几次? 它抓到真正的问题了吗? 阈值应该怎么定?
# 3. 告警规则抓到了多少次答错? 为什么成本 / 延迟类告警抓不到"答错"?
# 4. LLM 精确缓存对 Agent 为什么命中率低? 命中了又有什么风险?
# 5. 把 embedding 缓存从 JSON 换成 SQLite, 省下的是什么? 为什么第 10 周没有发现这个问题?
