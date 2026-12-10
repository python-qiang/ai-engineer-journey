"""
第10周 - 任务 d: Query Rewrite(查询改写)—— 检索之前先让 LLM 改一改问题

基于 10c 扩展: 基线是 10c 选出的 "dense top-20 -> qwen3-vl-rerank"; 改写只换第一段(召回)用的查询,
rerank 仍然用用户的原问题打分。改写函数在 framework/query_rewrite.py(带缓存, 10e 复用)。

=== 本任务完成后你需要掌握的 ===

1. 五种改写各解决什么问题:
   - translate(翻译式改写): 中文问题翻成英文再检索英文文档, 专治跨语言
   - HyDE(Hypothetical Document Embeddings 假设文档嵌入): 让 LLM 先写一段"假答案", 用假答案的向量去检索,
     因为"答案和答案"比"问题和答案"在向量空间里更近; 变体: 原问题 + 假答案拼在一起检索
   - Multi-Query(多查询): 一个问题改写成 3 个不同说法, 分别检索再用 RRF 合并, 提高召回
   - Query Decomposition(问题分解): "A 和 B 有什么区别" 拆成两个子问题分别检索, 专治对比 / 多跳
   - Iterative Retrieval(迭代检索): 先检索一次, 让 LLM 读结果、找出还缺什么, 再检索一次; 第二跳的查询依赖第一跳读到的内容
     (q08: 先查到"研发部报销要总监审批", 才知道要去查"研发部总监是谁")。这是 GraphRAG 思路的轻量版
2. 改写的代价: 每个问题多 1-2 次 LLM 调用(延迟 + token), Multi-Query 还要多检索几次; 改写也可能把问题改坏
3. HyDE 依赖 LLM 本来就懂这个领域: httpx 是公开库, 模型写的假答案很像真文档; 换成公司内部资料, 假答案可能完全不沾边(notes §0 的数据污染问题)
4. 评估要分两层看: 改写对召回(hit@20, 送进 rerank 的候选里有没有证据)的影响, 和 rerank 之后对 hit@5 / MRR 的影响

=== 本任务不需要关心的 ===

- Step-back Prompting(先问一个更抽象的问题再检索): 思路和 Multi-Query 相近, 本任务不单独做
- 用小模型 / 微调模型做改写: 成本优化, 第 16 周以后再考虑
- Agentic RAG(让 Agent 自己决定检索几次、用什么工具): 第 12-13 周; 本任务的迭代检索固定最多 2 跳

=== 练习 ===

Part A 召回(第一段, dev): original / translate / HyDE / HyDE+原问题 / Multi-Query / 分解 / 迭代, 比 hit@5 / hit@20 / MRR,
       按 kind / lang 分组; 打印每种技术送进 rerank 后需要新打分的 (问题, chunk) 对数, 用来估算额度
Part B rerank 之后(dev): 每种技术的 top-20 用原问题 rerank, 和 10c 基线比
Part C 成本: 每种技术每题的 LLM 调用数、token、延迟
Part D test: dev 上选出的 CHOSEN 和基线, 在 test 上报一次
Part E 回归集: 第 8 周中文语料上的迭代检索和分解, 重点看 q08 / h03(多跳)

运行: python 10d_query_rewrite.py dev    (Part A-C; Part B 开跑前按未打分的对数检查 rerank 额度)
      python 10d_query_rewrite.py test   (Part D-E, 先定好 CHOSEN)
结果追加到 devenv_temp/test_results/week10/10d_query_rewrite.md

=== 实际完成情况(2026-12-10) ===

- 只看召回(第一段): HyDE / Multi-Query / 分解都能把 dev hit@5 从 0.79 提到 0.88, 中文题和多跳题受益; test 上 HyDE 0.79 -> 0.88、MRR 0.63 -> 0.73
- 但 rerank 之后没有一种改写超过不改写的基线(dev hit@5 0.96, test 1.00): 基线 top-20 召回已经 0.96-1.00, 改写没有可补的空间
- HyDE / Multi-Query 在冲突题上反而变差(k01 dev、k02 test 掉出前 5): 假答案按模型记忆写, 把和记忆相反的 CHANGELOG 挤出了候选
- 迭代检索只在 2/24 题触发第二跳; q08 在 rerank 后第一跳就够了(第 2 名), 模型判断"够了"是对的
- 唯一一道没召回的 m06 是切分问题: CHANGELOG 一个 chunk 混着好几条不相关的版本说明, 改写救不了
- Multi-Query 有 13/24 次返回裸 JSON 数组(不是要求的对象), 已在 queries_from 里兼容; embed_many 加了内存缓存(70 MB 的缓存文件每次都重读, 第一次跑了 21 分钟)
- 详见 docs/notes.md §4

=== 提示 ===

- 改写用 qwen4-max(关思考, JSON Mode); 改写结果缓存在 .cache/rewrite/, 重跑不花钱, 输出里的延迟是第一次调用时记下的
- rerank 只为没打过分的 (原问题, chunk) 对付费: 改写召回的 chunk 大多和基线重合, 所以 framework/rerank.py 加了 uncached_pairs 估算
- 迭代检索第一跳读的是基线 rerank 之后的前 5 段, 第二跳的结果和第一跳用 RRF 合并
"""

import contextlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from corpus import build_chunks, load_questions

from framework import query_rewrite as qr
from framework import rerank as rerank_module
from framework.embeddings import embed_many
from framework.free_models import ensure_quota
from framework.hybrid import rrf, top_indices
from framework.query_rewrite import REWRITE_MODEL, queries_from, rewrite
from framework.rerank import RERANK_MODEL, rerank_scores, uncached_pairs
from framework.retrieval import evidence_rank, retrieval_metrics
from framework.retrieval import load_questions as load_regression_questions
from framework.vector_store import ChromaVectorStore

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week10"
DEPTH = 20
K = 10
KS = (1, 3, 5, 10, 20)
TECHNIQUES = (
    "original",
    "translate",
    "hyde",
    "hyde+original",
    "multi_query",
    "decompose",
    "iterative",
)
TOKENS_PER_PAIR = 220  # measured in 10c
FOLLOW_UPS: dict[str, str] = {}
# dev: after rerank no technique beats "original" (no rewrite), so the pipeline keeps the original question.
# HyDE is reported on test because it had the largest first-stage gain on dev (hit@5 0.79 -> 0.88).
CHOSEN = "hyde"
REGRESSION_CORPUS = {
    "lang": "中文",
    "corpus": "一家虚构公司的中文内部制度文档(报销、差旅、考勤、组织架构等)",
}


def fmt(m, keys=("hit@1", "hit@3", "hit@5", "hit@20", "mrr")):
    return " | ".join(f"{m[k]:.2f}" for k in keys)


class Searcher:
    """Dense retrieval over a fixed chunk list; query strings are embedded in one batch (cache-friendly)."""

    def __init__(self, texts):
        self.texts = texts
        matrix = np.array(embed_many(texts))
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self.vectors = {}

    def prepare(self, queries):
        missing = [q for q in dict.fromkeys(queries) if q not in self.vectors]
        if missing:
            vectors = np.array(embed_many(missing))
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            self.vectors.update(zip(missing, vectors))

    def search(self, query, k=50):
        self.prepare([query])
        return top_indices(self.matrix @ self.vectors[query], k)

    def fused(self, queries, k=50):
        if len(queries) == 1:
            return self.search(queries[0], k)
        return rrf([self.search(q, k) for q in queries])[:k]


def rerank_top(question, texts, candidates, depth=DEPTH):
    cands = candidates[:depth]
    scores = rerank_scores(question, [texts[i] for i in cands])
    return [i for _, i in sorted(zip(scores, cands), key=lambda p: -p[0])]


def first_stage(searcher, q, technique, corpus=qr.HTTPX_CORPUS, hop_depth=DEPTH):
    """Candidate chunk indices (up to 50) for one question under one technique."""
    text = q["question"]
    if technique == "original":
        return searcher.search(text)
    if technique == "iterative":
        hop1 = rerank_top(text, searcher.texts, searcher.search(text), hop_depth)
        context = "\n\n".join(
            f"[{n + 1}] {searcher.texts[i]}" for n, i in enumerate(hop1[:5])
        )
        result = rewrite("follow_up", text, context=context, corpus=corpus)
        follow = result.get("query") if not result.get("enough", True) else ""
        if not isinstance(follow, str) or not follow.strip():
            return searcher.search(text)
        FOLLOW_UPS[q["id"]] = follow
        return rrf([searcher.search(text), searcher.search(follow)])[:50]
    base = "hyde" if technique == "hyde+original" else technique
    queries = queries_from(base, rewrite(base, text, corpus=corpus), text)
    if technique == "hyde+original":
        return searcher.search(f"{text}\n{queries[0]}")
    if technique == "multi_query":
        return searcher.fused([text] + queries)
    return searcher.fused(queries)


def ranked_texts(texts, rankings):
    return {qid: [texts[i] for i in idx[:DEPTH]] for qid, idx in rankings.items()}


def table(rows, questions, keys=("hit@1", "hit@3", "hit@5", "hit@20", "mrr")):
    print("| technique | " + " | ".join(keys) + " | misses@5 |")
    print("|---|" + "---|" * (len(keys) + 1))
    for name, ranked in rows.items():
        m = retrieval_metrics(questions, ranked, ks=KS)
        print(f"| {name} | {fmt(m, keys)} | {', '.join(m['misses@5'])} |")


def grouped(rows, questions, field, metric):
    names = list(rows)
    print(f"\n| {field} ({metric}) | n | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for value in sorted({q[field] for q in questions}):
        subset = [q for q in questions if q[field] == value and q["evidence"]]
        if subset:
            cells = [
                f"{retrieval_metrics(subset, rows[n], ks=KS)[metric]:.2f}"
                for n in names
            ]
            print(f"| {value} | {len(subset)} | " + " | ".join(cells) + " |")


def all_first_stage(searcher, questions, techniques):
    stats = {}
    out = {}
    for t in techniques:
        before = dict(qr.stats)
        out[t] = {q["id"]: first_stage(searcher, q, t) for q in questions}
        stats[t] = {k: qr.stats[k] - before[k] for k in before}
    return out, stats


def part_a(searcher, dev, first):
    print("\n## Part A: first stage only (dense, dev)\n")
    rows = {t: ranked_texts(searcher.texts, first[t]) for t in first}
    table(rows, dev)
    grouped(rows, dev, "lang", "hit@5")
    grouped(rows, dev, "kind", "hit@5")
    grouped(rows, dev, "kind", "hit@20")
    print(
        f"\n- iterative: second hop triggered on {len(FOLLOW_UPS)}/{len(dev)} questions: {FOLLOW_UPS}"
    )
    print("\n### rerank pairs not yet scored (question, chunk) per technique, top-20\n")
    for t, rankings in first.items():
        pairs = [
            (q["question"], searcher.texts[i])
            for q in dev
            for i in rankings[q["id"]][:DEPTH]
        ]
        n = uncached_pairs(pairs)
        print(f"- {t}: {n} pairs ~ {n * TOKENS_PER_PAIR} tokens")


def part_b(searcher, dev, first):
    print(
        f"\n## Part B: technique top-{DEPTH} -> {RERANK_MODEL} with the original question (dev)\n"
    )
    rows = {
        t: ranked_texts(
            searcher.texts,
            {
                q["id"]: rerank_top(q["question"], searcher.texts, first[t][q["id"]])
                for q in dev
            },
        )
        for t in first
    }
    table(rows, dev)
    grouped(rows, dev, "lang", "mrr")
    grouped(rows, dev, "kind", "hit@5")
    print("\n### cheaper variant: technique top-10 -> rerank (half the rerank pairs)\n")
    shallow = {
        t: ranked_texts(
            searcher.texts,
            {
                q["id"]: rerank_top(
                    q["question"], searcher.texts, first[t][q["id"]], depth=10
                )
                for q in dev
            },
        )
        for t in first
    }
    table(shallow, dev)
    print("\n### per question: evidence rank after rerank (None = not in top-20)\n")
    print("| id | lang | kind | " + " | ".join(rows) + " |")
    print("|---|---|---|" + "---|" * len(rows))
    for q in dev:
        if q["evidence"]:
            ranks = [str(evidence_rank(q, rows[t][q["id"]])) for t in rows]
            print(
                f"| {q['id']} | {q['lang']} | {q['kind']} | " + " | ".join(ranks) + " |"
            )
    return rows


def part_c(stats, n):
    print(f"\n## Part C: rewrite cost per question ({REWRITE_MODEL}, thinking off)\n")
    print(
        "| technique | LLM calls | wrong-shape outputs | prompt tokens | completion tokens | LLM seconds |"
    )
    print("|---|---|---|---|---|---|")
    for t, s in stats.items():
        print(
            f"| {t} | {s['calls'] / n:.1f} | {s['errors']} | {s['prompt_tokens'] / n:.0f} | "
            f"{s['completion_tokens'] / n:.0f} | {s['seconds'] / n:.2f} |"
        )


def show_rewrites(dev, ids=("p07", "m01", "m08", "c01", "k01", "m06")):
    print("\n### sample rewrites\n")
    for q in dev:
        if q["id"] not in ids:
            continue
        print(f"- **{q['id']}** {q['question']}")
        for t in ("translate", "hyde", "multi_query", "decompose"):
            print(
                f"  - {t}: {queries_from(t, rewrite(t, q['question']), q['question'])}"
            )


def part_d(searcher, test):
    if CHOSEN is None:
        raise SystemExit("set CHOSEN from the dev results first")
    print(f"\n## Part D: test, chosen on dev = {CHOSEN}\n")
    first, stats = all_first_stage(searcher, test, ("original", CHOSEN))
    rows = {}
    for t in first:
        rows[f"{t} (first stage)"] = ranked_texts(searcher.texts, first[t])
        rows[f"{t} -> rerank"] = ranked_texts(
            searcher.texts,
            {
                q["id"]: rerank_top(q["question"], searcher.texts, first[t][q["id"]])
                for q in test
            },
        )
    table(rows, test)
    grouped(rows, test, "kind", "hit@5")
    grouped(rows, test, "lang", "mrr")
    part_c(stats, len(test))


def part_e():
    print(
        "\n## Part E: regression set (week 8 Chinese docs, iterative / decompose, dense top-10 -> rerank)\n"
    )
    store = ChromaVectorStore("sample_docs")
    texts = store.collection.get(include=["documents"])["documents"]
    hard = json.loads(
        (ROOT / "src" / "week08_naive_rag" / "data" / "hard_questions.json").read_text(
            encoding="utf-8"
        )
    )
    questions = load_regression_questions() + hard["questions"]
    searcher = Searcher(texts)
    searcher.prepare([q["question"] for q in questions])
    rows = {}
    for t in ("original", "decompose", "iterative"):
        first = {
            q["id"]: first_stage(searcher, q, t, corpus=REGRESSION_CORPUS, hop_depth=10)
            for q in questions
        }
        rows[t] = ranked_texts(texts, first)
        rows[f"{t} -> rerank"] = ranked_texts(
            texts,
            {
                q["id"]: rerank_top(q["question"], texts, first[q["id"]], 10)
                for q in questions
            },
        )
    table(rows, questions, keys=("hit@1", "hit@3", "hit@5", "mrr"))
    for qid in ("q08", "h03", "h01"):
        q = next(q for q in questions if q["id"] == qid)
        ranks = {n: evidence_rank(q, rows[n][qid]) for n in rows}
        print(f"- {qid}: {ranks}")
        result = rewrite(
            "follow_up",
            q["question"],
            context="\n\n".join(
                f"[{n + 1}] {texts[i]}"
                for n, i in enumerate(
                    rerank_top(
                        q["question"], texts, searcher.search(q["question"]), 10
                    )[:5]
                )
            ),
            corpus=REGRESSION_CORPUS,
        )
        print(
            f"  - follow_up: enough={result.get('enough')}, query={result.get('query')!r}"
        )


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    chunks = build_chunks()
    texts = [c.text for c in chunks]
    subset = load_questions(split)
    ensure_quota({REWRITE_MODEL: len(subset) * 5 * 1500}, margin=1.3)
    searcher = Searcher(texts)
    searcher.prepare([q["question"] for q in subset])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "10d_query_rewrite.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(
            f"\n\n# RUN ({split}): {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}"
        )
        print(
            f"- rewrite: {REWRITE_MODEL} (thinking off, JSON Mode); dense: qwen3-vl-embedding; rerank: {RERANK_MODEL}"
        )
        if split == "dev":
            answerable = [q for q in subset if q["evidence"]]
            first, stats = all_first_stage(searcher, answerable, TECHNIQUES)
            part_a(searcher, answerable, first)
            show_rewrites(answerable)
            part_c(stats, len(answerable))
            pairs = [
                (q["question"], texts[i])
                for t in first
                for q in answerable
                for i in first[t][q["id"]][:DEPTH]
            ]
            ensure_quota(
                {RERANK_MODEL: uncached_pairs(pairs) * TOKENS_PER_PAIR}, margin=1.2
            )
            part_b(searcher, answerable, first)
        else:
            part_d(searcher, [q for q in subset if q["evidence"]])
            part_e()
        print(f"\n- rerank usage this run: {rerank_module.usage_tokens}")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. HyDE 为什么用"假答案"去检索, 而不是直接用问题? 假答案里的细节是编的, 为什么不影响检索?
2. 在公司内部文档上, HyDE 的效果可能和在 httpx 上不一样, 为什么?
3. 改写后的查询用来召回, 但 rerank 仍然用用户的原问题打分, 为什么不用改写后的?
4. 问题分解和迭代检索都能处理多跳题, 区别在哪? q08 适合哪一种?
5. 改写在生产环境里有哪些代价和风险?
"""
