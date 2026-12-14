"""
16d RAG 评估: Ragas 的指标和我们自己的检查对不对得上

基于: 第 10 周 10e 已经生成好的回答(naive / advanced 两条流水线, qwen4-max 生成, 带检索到的 5 个 chunk), 不重新生成;
第 8 周的 RAG Triad(三项检查: 资料相关、回答有据、回答切题)prompt; 10e 的 kimi 评委; 16a 的关键词判分。
只用 dev 的 28 道题(和 16c 一样, test 留到 16g)。

为什么做:
Ragas 是最常用的 RAG 评估库, 它的分数看起来很权威(0.83 的 faithfulness)。但每个指标背后都是一段 prompt + 一个 LLM 裁判。
用之前要知道: 它到底在量什么, 和我们能确定性算出来的东西(证据有没有被检索到)对不对得上, 哪些情况它会给出误导的分数。

需要掌握的:
1. Ragas 0.4 的四个核心指标各自量什么、需要什么输入:
   - Faithfulness(忠实度): 把回答拆成一条条论断(statement), 逐条判断能否从检索内容推出; 不需要参考答案
   - Context Recall(上下文召回): 把参考答案拆成论断, 看有多少能在检索内容里找到; 需要参考答案
   - Context Precision(上下文精确度): 逐个 chunk 判断"对回答问题有没有用", 按排名算平均精确度(有用的排得越前分越高)
   - Answer / Response Relevancy(回答相关性): 让 LLM 从回答反推几个问题, 和原问题算 embedding 相似度; 不判断对错
2. 检索指标可以不用 LLM: 第 10 周给每道题标了证据原文, "证据在不在检索结果里"能直接算出来, 用它检验 Ragas 的 LLM 版本
3. "忠实"不等于"正确": 回答忠实于过时的资料仍然是错的; 回答用了正确的常识补充, 忠实度反而下降
4. 每个指标的成本(一个样本要调用几次 LLM)

不需要关心的:
- Ragas 的测试集自动生成(testset)、旧版 evaluate() 接口、和 LangSmith / 其他平台的集成

练习(都已实现, 读代码 + 看报告):
- Part A 确定性基准: 每个样本的证据召回(参考证据有几组出现在检索结果里)和证据 AP(含证据的 chunk 排在第几)
- Part B Ragas: 4 个指标用 SCNet-Max 当裁判跑 56 个样本; Faithfulness 记录拆出来的论断和逐条判断
- Part C 对照: Ragas Context Recall / Precision vs 确定性基准; Faithfulness vs Triad 的 groundedness、vs 答案对错(关键词、kimi 评委);
  Answer Relevancy 在拒答题上给多少分
- Part D 逐条看: Faithfulness < 1 的样本, 被判"无依据"的论断是不是真的无依据
- Part E 交叉验证: Faithfulness 用 doubao-seed-2.0-mini 再跑一遍, 两个裁判对同一个样本差多少
- 运行: python 16d_ragas.py pilot | run <judge> | report
- 结果(notes §4): Context Recall 和确定性证据召回几乎一样(相关 0.90); Context Precision 量的是"有用的 chunk 是否都排在前面";
  正确的拒答 Faithfulness 和 Answer Relevancy 都是 0; 冲突题答错了 Faithfulness 也是 1.0; 换裁判后去掉拒答, 两个裁判的相关只有 0.48

提示:
- Ragas 的使用统计默认上报, 已在 .env.dev 设 RAGAS_DO_NOT_TRACK=true(复审时确认)
- 结果 devenv_temp/test_results/week16/16d_ragas_<judge>.json, 每个裁判一个文件(可以并行跑)
"""

import asyncio
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from langchain_core.messages import HumanMessage
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from framework.embeddings import embed_many
from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.providers import split, thinking_body
from framework.rag_eval import TRIAD_PROMPT
from week10_advanced_rag.corpus import build_chunks
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week16"
REPORT_PATH = RESULTS_DIR / "16d_ragas.md"
W10_ANSWERS = ROOT / "devenv_temp" / "test_results" / "week10" / "10e_answers.json"
MAIN_JUDGE = "scnet/SCNet-Max"
XVAL_JUDGE = "ark/doubao-seed-2.0-mini"
PIPELINES = ("naive", "advanced")
CONCURRENCY = 4
# LLM calls per sample: faithfulness 2, recall 1, precision 5 (one per chunk), relevancy 1, triad 1; ~1.6K tokens each
EST_PER_SAMPLE = {MAIN_JUDGE: 10 * 1_600, XVAL_JUDGE: 2 * 1_600}


def reference_text(item: dict) -> str:
    facts = "、".join(item["answer"])
    evidence = " / ".join(" ... ".join(g) for g in item["evidence"])
    return f"关键事实：{facts}。原文证据：{evidence}"


def samples() -> list[dict]:
    chunks = build_chunks()
    week10 = json.loads(W10_ANSWERS.read_text(encoding="utf-8"))
    out = []
    for item in load_eval_set("dev"):
        if item["kind"] != "doc_qa":
            continue
        for pipe in PIPELINES:
            r = week10[f"{pipe}:{item['id']}"]
            ids = (
                json.loads(r["chunks"]) if isinstance(r["chunks"], str) else r["chunks"]
            )
            judge = week10.get(f"judge:{pipe}:{item['id']}", {}).get("verdict", {})
            out.append(
                {
                    "key": f"{pipe}:{item['id']}",
                    "item": item,
                    "answer": r["answer"],
                    "contexts": [chunks[i].text for i in ids],
                    "kimi_correct": judge.get("correct"),
                }
            )
    return out


# ---------- Part A ----------
def evidence_flags(sample) -> list[bool]:
    """Per retrieved chunk: does it contain every fragment of some evidence group?"""
    groups = sample["item"]["evidence"]
    return [any(all(f in c for f in g) for g in groups) for c in sample["contexts"]]


def det_recall(sample) -> float | None:
    groups = sample["item"]["evidence"]
    if not groups:
        return None
    return sum(
        any(all(f in c for f in g) for c in sample["contexts"]) for g in groups
    ) / len(groups)


def det_ap(sample) -> float | None:
    """Average precision over the evidence chunks, the same formula Ragas uses with LLM verdicts."""
    flags = evidence_flags(sample)
    if not sample["item"]["evidence"]:
        return None
    hits, total = 0, 0.0
    for rank, flag in enumerate(flags, 1):
        if flag:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


# ---------- Part B ----------
class LocalEmbeddings(BaseRagasEmbedding):
    """Ragas embedding interface over the project's cached embed_many (qwen3-vl-embedding)."""

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return embed_many([text])[0]

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)

    def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return embed_many(texts)

    async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, texts)


def _safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model)


def store_path(judge: str) -> Path:
    return RESULTS_DIR / f"16d_ragas_{_safe(judge)}.json"


def load_store(judge: str) -> dict:
    path = store_path(judge)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ragas_llm(judge: str):
    provider, model_id = split(judge)
    client = AsyncOpenAI(base_url=provider.base_url, api_key=provider.api_key)
    # Ragas defaults to max_tokens=1024; long answers split into many statements and the NLI step was cut off (16d)
    return llm_factory(
        model_id,
        client=client,
        extra_body=thinking_body(provider, False),
        max_tokens=4096,
    )


async def faithfulness_detail(metric: Faithfulness, s) -> dict:
    """Faithfulness's own two steps, called one by one so the statements and verdicts are kept (Part D)."""
    statements = await metric._create_statements(s["item"]["question"], s["answer"])
    if not statements:
        return {"value": None, "statements": []}
    verdicts = await metric._create_verdicts(statements, "\n".join(s["contexts"]))
    rows = [
        {"statement": v.statement, "verdict": v.verdict, "reason": v.reason}
        for v in verdicts.statements
    ]
    return {
        "value": sum(r["verdict"] for r in rows) / len(rows) if rows else None,
        "statements": rows,
    }


def triad(llm, s) -> dict:
    context = "\n\n".join(f"[{n}] {c}" for n, c in enumerate(s["contexts"], 1))
    prompt = TRIAD_PROMPT.format(
        question=s["item"]["question"], context=context, answer=s["answer"]
    )
    reply = llm.invoke([HumanMessage(prompt)])
    match = re.search(r"\{.*\}", reply.content, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return {
        k: data.get(k)
        for k in (
            "context_relevance",
            "groundedness",
            "answer_relevance",
            "unsupported_claims",
        )
    }


async def run_async(judge: str, todo: list[tuple[str, dict]]):
    llm = ragas_llm(judge)
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=LocalEmbeddings()),
    }
    lc_llm = chat_model(judge, thinking=False, temperature=0)
    store = load_store(judge)
    sem = asyncio.Semaphore(CONCURRENCY)
    lock = asyncio.Lock()

    async def one(metric_name, s):
        async with sem:
            try:
                if metric_name == "faithfulness":
                    result = await faithfulness_detail(metrics[metric_name], s)
                elif metric_name == "triad":
                    result = await asyncio.to_thread(triad, lc_llm, s)
                elif metric_name == "answer_relevancy":
                    r = await metrics[metric_name].ascore(
                        user_input=s["item"]["question"], response=s["answer"]
                    )
                    result = {"value": float(r.value)}
                else:
                    r = await metrics[metric_name].ascore(
                        user_input=s["item"]["question"],
                        reference=reference_text(s["item"]),
                        retrieved_contexts=s["contexts"],
                    )
                    result = {"value": float(r.value)}
            except Exception as exc:  # noqa: BLE001 - one failed sample is recorded, the run goes on
                result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        result["model"] = judge
        async with lock:
            store[f"{metric_name}:{s['key']}"] = result
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            store_path(judge).write_text(
                json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        if result.get("error"):
            print(
                f"  {metric_name} {s['key']} ERROR {result['error'][:120]}", flush=True
            )

    await asyncio.gather(*(one(m, s) for m, s in todo))


def plan(judge: str, pilot: bool = False) -> list[tuple[str, dict]]:
    names = (
        [
            "faithfulness",
            "context_recall",
            "context_precision",
            "answer_relevancy",
            "triad",
        ]
        if judge == MAIN_JUDGE
        else ["faithfulness"]
    )
    store = load_store(judge)
    todo = []
    for s in samples():
        for name in names:
            if (
                name in ("context_recall", "context_precision")
                and not s["item"]["evidence"]
            ):
                continue  # no reference answer to compare against
            if f"{name}:{s['key']}" not in store or store[f"{name}:{s['key']}"].get(
                "error"
            ):
                todo.append((name, s))
    if pilot:
        key = todo[0][1]["key"] if todo else None
        todo = [t for t in todo if t[1]["key"] == key]
    return todo


def run(judge: str, pilot: bool = False):
    assert os.environ.get("RAGAS_DO_NOT_TRACK") == "true", (
        "set RAGAS_DO_NOT_TRACK=true first"
    )
    todo = plan(judge, pilot)
    if not todo:
        print("all cached")
        return
    n_samples = len({s["key"] for _, s in todo})
    ensure_quota({judge: n_samples * EST_PER_SAMPLE[judge]}, margin=1.3)
    asyncio.run(run_async(judge, todo))
    print(f"{judge}: {len(todo)} metric calls on {n_samples} samples")


# ---------- Part C-E ----------
def _v(store, name, s):
    r = store.get(f"{name}:{s['key']}") or {}
    v = r.get("value")
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def _corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    a, b = np.array(pairs, dtype=float).T
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _mean(values):
    values = [v for v in values if v is not None]
    return f"{statistics.mean(values):.2f}" if values else "-"


def report():
    ss = samples()
    main, xval = load_store(MAIN_JUDGE), load_store(XVAL_JUDGE)
    keyword = {s["key"]: grade(s["item"], s["answer"], 1)["keyword"] for s in ss}
    lines = [
        f"# 16d Ragas vs 自己的检查(dev 28 题 × naive / advanced = {len(ss)} 个样本, 裁判 {MAIN_JUDGE})\n"
    ]

    lines += [
        "## 检索: Ragas(LLM 判断) vs 证据原文是否在检索结果里(确定性)\n",
        "| | 样本 | 均值: Ragas | 均值: 确定性 | 相关系数 | 确定性满分时 Ragas < 1 | 确定性为 0 时 Ragas > 0 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, det in (("context_recall", det_recall), ("context_precision", det_ap)):
        rows = [(s, _v(main, name, s), det(s)) for s in ss if s["item"]["evidence"]]
        rows = [(s, r, d) for s, r, d in rows if r is not None]
        under = [s["key"] for s, r, d in rows if d == 1 and r < 1]
        over = [s["key"] for s, r, d in rows if d == 0 and r > 0]
        lines.append(
            f"| {name} | {len(rows)} | {_mean([r for _, r, _ in rows])} | {_mean([d for _, _, d in rows])} "
            f"| {_corr([r for _, r, _ in rows], [d for _, _, d in rows]) or '-'} "
            f"| {len(under)} {under[:8]} | {len(over)} {over[:8]} |"
        )

    lines += [
        "\n## 生成: Faithfulness vs Triad groundedness vs 答案对错\n",
        "| 分组 | 样本 | Faithfulness 均值 | Faithfulness = 1 | Triad groundedness = 1 | 关键词判对 | kimi 判对 |",
        "|---|---|---|---|---|---|---|",
    ]
    groups = {
        "全部": ss,
        "naive": [s for s in ss if s["key"].startswith("naive")],
        "advanced": [s for s in ss if s["key"].startswith("advanced")],
        "关键词判对": [s for s in ss if keyword[s["key"]]],
        "关键词判错": [s for s in ss if not keyword[s["key"]]],
        "无答案题": [s for s in ss if not s["item"]["evidence"]],
        "冲突题": [s for s in ss if s["item"]["subkind"] == "conflict"],
    }
    for label, group in groups.items():
        faith = [_v(main, "faithfulness", s) for s in group]
        tri = [(main.get(f"triad:{s['key']}") or {}).get("groundedness") for s in group]
        lines.append(
            f"| {label} | {len(group)} | {_mean(faith)} | {sum(f == 1 for f in faith if f is not None)} "
            f"| {sum(t == 1 for t in tri)} | {sum(keyword[s['key']] for s in group)} "
            f"| {sum(bool(s['kimi_correct']) for s in group)} |"
        )
    wrong_but_faithful = [
        s["key"]
        for s in ss
        if not keyword[s["key"]]
        and s["item"]["evidence"]
        and _v(main, "faithfulness", s) == 1
    ]
    right_not_faithful = [
        (s["key"], round(_v(main, "faithfulness", s), 2))
        for s in ss
        if keyword[s["key"]]
        and _v(main, "faithfulness", s) is not None
        and _v(main, "faithfulness", s) < 0.8
    ]
    faith_all = [_v(main, "faithfulness", s) for s in ss]
    tri_all = [(main.get(f"triad:{s['key']}") or {}).get("groundedness") for s in ss]
    lines += [
        f"\n- 答错了但 Faithfulness = 1: {wrong_but_faithful}",
        f"- 答对了但 Faithfulness < 0.8: {right_not_faithful}",
        f"- Faithfulness 和 Triad groundedness 的相关系数: {_corr(faith_all, tri_all)}",
    ]

    rel = defaultdict(list)
    for s in ss:
        v = _v(main, "answer_relevancy", s)
        if v is None:
            continue
        refused = not s["item"]["evidence"] and keyword[s["key"]]
        rel[
            "正确拒答(无答案题)"
            if refused
            else ("答对" if keyword[s["key"]] else "答错")
        ].append(v)
    lines += [
        "\n## Answer Relevancy 按回答类型\n",
        "| 类型 | 样本 | 均值 | 最低 |",
        "|---|---|---|---|",
    ]
    for label, values in rel.items():
        lines.append(
            f"| {label} | {len(values)} | {statistics.mean(values):.2f} | {min(values):.2f} |"
        )

    lines += ["\n## Faithfulness < 1 的样本里被判无依据的论断(逐条看)\n"]
    for s in ss:
        r = main.get(f"faithfulness:{s['key']}") or {}
        bad = [st for st in r.get("statements", []) if st["verdict"] == 0]
        if bad:
            lines.append(
                f"- **{s['key']}** ({r['value']:.2f}, 关键词{'对' if keyword[s['key']] else '错'})"
            )
            for st in bad[:4]:
                lines.append(f"  - {st['statement'][:120]} —— {st['reason'][:100]}")

    if xval:
        a = [_v(main, "faithfulness", s) for s in ss]
        b = [_v(xval, "faithfulness", s) for s in ss]
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        diffs = [abs(x - y) for x, y in pairs]
        n_statements = [
            (
                len((main.get(f"faithfulness:{s['key']}") or {}).get("statements", [])),
                len((xval.get(f"faithfulness:{s['key']}") or {}).get("statements", [])),
            )
            for s in ss
        ]
        lines += [
            f"\n## 交叉验证: Faithfulness, {MAIN_JUDGE} vs {XVAL_JUDGE}\n",
            f"- 样本 {len(pairs)}; 均值 {_mean([x for x, _ in pairs])} vs {_mean([y for _, y in pairs])}; 相关系数 {_corr(*zip(*pairs)) if pairs else '-'}",
            f"- 同一样本差值: 平均 {statistics.mean(diffs):.2f}, 超过 0.2 的 {sum(d > 0.2 for d in diffs)} 个, 一个 = 1 另一个 < 1 的 {sum((x == 1) != (y == 1) for x, y in pairs)} 个",
            f"- 拆出的论断条数: 平均 {statistics.mean(n for n, _ in n_statements):.1f} vs {statistics.mean(m for _, m in n_statements):.1f}",
        ]
    errors = {
        j: sum(1 for r in st.values() if r.get("error"))
        for j, st in ((MAIN_JUDGE, main), (XVAL_JUDGE, xval))
    }
    lines.append(f"\n出错的调用: {errors}")
    text = "\n".join(lines)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "pilot":
        run(sys.argv[2] if len(sys.argv) > 2 else MAIN_JUDGE, pilot=True)
    elif cmd == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else MAIN_JUDGE)
    else:
        report()


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. naive:k01 答错了, Faithfulness 却是 1.0。为什么? 这种情况说明问题出在哪一环?
# 2. 8 个正确拒答的 Faithfulness 都是 0, 原因是什么? 用 Ragas 评估时该怎么处理无答案题?
# 3. Ragas 的 Context Precision 和"含证据的 chunk 排第几"有什么不同? 为什么多找到一个有用的 chunk 反而可能扣分?
# 4. 两个裁判的 Faithfulness 相关系数 0.84, 去掉拒答后只剩 0.48。为什么差这么多? 看相关系数时要注意什么?
# 5. 一个答对的回答 Faithfulness 只有 0.69, 被判无依据的是示例代码里的 URL。这是 Ragas 的错还是回答的错? 你会怎么改评估?
