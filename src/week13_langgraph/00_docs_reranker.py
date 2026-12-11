"""
第13周 - 准备: search_docs 的 rerank 换成 LLM listwise(列表式重排), 先验证效果

不是正式任务。第 12 周的代码库工具 search_docs = dense top-10 -> qwen3-vl-rerank -> top-k,
qwen3-vl-rerank 的免费额度只剩约 6.6 万(每次新查询约 2.2K token, 约 30 次), 撑不过第 13 周的 agent 实验。
第 10 周 10c Part D 测过 LLM listwise rerank(qwen4-max: dev MRR 0.76 vs 专用 reranker 0.74, 但更慢、5/24 次漏编号),
这里换成额度多的方舟小模型, 用 10a 的评测集按 search_docs 的实际配置(dense top-10)再测一次, 选一个替代。

=== 本任务完成后你需要掌握的 ===

1. 换掉流水线里的一个组件之前, 先在固定评测集上比"换之前 / 换之后", 不凭印象
2. 只重排前 10 时, hit@10 就是上限: 重排只改变顺序, 召回不到的救不回来
3. LLM listwise 的失败方式: 漏编号、重复编号(parse_ranking 按第一阶段顺序补齐), 位置偏差

=== 本任务不需要关心的 ===

- 重新调 SEARCH_DEPTH(第 12 周定的 10, 保持不变, 结果才能和第 12 周比)

=== 练习 ===

dev 和 test 各自报 hit@1 / hit@3 / hit@5 / MRR: dense 不重排 / qwen3-vl-rerank(只用缓存, 没缓存的对不花钱) /
方舟 doubao-seed-2.1-lite / 方舟 deepseek-v4-flash(都关思考)。dev 上选模型, test 只用来确认

运行: python 00_docs_reranker.py
结果追加到 devenv_temp/test_results/week13/00_docs_reranker.md

=== 实际完成情况(2026-12-10) ===

- 两个方舟小模型的 listwise 都不比 qwen3-vl-rerank 差: doubao-seed-2.1-lite dev MRR 0.77 vs 0.70, test 0.76 vs 0.75;
  hit@5 三者相同(dev 0.88、test 0.92, 等于 hit@10 上限), 差别只在前 3 名的顺序
- 每次约 1.7K 输入 + 35 输出 token、2.2 s; 56 次里只有 deepseek-v4-flash 漏过 1 次编号(10c 的 qwen4-max 是 5/24)
- 选 ark/doubao-seed-2.1-lite: 第 13 周 search_docs 都用它(DOCS_RERANKER), 和第 12 周的工具结果不完全一样, 第 13 周内部互相比较不受影响
- 详见 docs/notes.md §0
"""

import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from framework import rerank as rr
from framework.embeddings import embed_many
from framework.free_models import ensure_quota
from framework.hybrid import top_indices
from framework.retrieval import retrieval_metrics
from week10_advanced_rag.corpus import load_questions
from week12_agent_mcp import codebase_tools as ct

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
REPORT = RESULTS_DIR / "00_docs_reranker.md"
LLMS = ["ark/doubao-seed-2.1-lite", "ark/deepseek-v4-flash", "scnet/SCNet-Max"]
# scnet/SCNet-Max added in 13f: doubao-seed-2.1-lite's free quota ran out (Ark safe mode paused it)
EST_TOKENS_PER_QUERY = 3_500


def first_stage(questions):
    chunks, matrix = ct._doc_index()
    vectors = np.array(embed_many([q["question"] for q in questions]))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    texts = [c.text for c in chunks]
    return {
        q["id"]: [texts[i] for i in top_indices(matrix @ v, ct.SEARCH_DEPTH)]
        for q, v in zip(questions, vectors)
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 00 docs reranker ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    for split in ["dev", "test"]:
        questions = load_questions(split)
        pools = first_stage(questions)
        rows = {"dense top-10 (no rerank)": pools}

        pairs = [(q["question"], d) for q in questions for d in pools[q["id"]]]
        missing = rr.uncached_pairs(pairs)
        if missing == 0:
            rows["qwen3-vl-rerank (cache)"] = {
                q["id"]: [
                    d
                    for _, d in sorted(
                        zip(
                            rr.rerank_scores(q["question"], pools[q["id"]]),
                            pools[q["id"]],
                        ),
                        key=lambda p: -p[0],
                    )
                ]
                for q in questions
            }
        else:
            lines.append(
                f"- {split}: qwen3-vl-rerank skipped, {missing} pairs not cached"
            )

        pairs_l = [(q["question"], pools[q["id"]]) for q in questions]
        estimates = {
            m: EST_TOKENS_PER_QUERY * n
            for m in LLMS
            if (n := rr.listwise_uncached(pairs_l, m))
        }
        if estimates:
            ensure_quota(estimates)
        timing = {}
        for model in LLMS:
            before = dict(rr.listwise_stats)
            start = time.perf_counter()
            rows[f"{model} listwise"] = {
                q["id"]: [
                    pools[q["id"]][i]
                    for i in rr.listwise_rerank(q["question"], pools[q["id"]], model)
                ]
                for q in questions
            }
            calls = rr.listwise_stats["calls"] - before["calls"]
            timing[model] = (
                calls,
                (time.perf_counter() - start) / max(calls, 1),
                rr.listwise_stats["incomplete"] - before["incomplete"],
                (rr.listwise_stats["input_tokens"] - before["input_tokens"])
                / max(calls, 1),
                (rr.listwise_stats["output_tokens"] - before["output_tokens"])
                / max(calls, 1),
            )

        n = sum(1 for q in questions if q["evidence"])
        lines += [
            f"## {split} ({n} answerable questions)",
            "",
            "| method | hit@1 | hit@3 | hit@5 | hit@10 | MRR | misses@5 |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, ranked in rows.items():
            m = retrieval_metrics(questions, ranked, ks=(1, 3, 5, 10))
            lines.append(
                f"| {name} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['hit@5']:.2f} | "
                f"{m['hit@10']:.2f} | {m['mrr']:.2f} | {', '.join(m['misses@5'])} |"
            )
        lines.append("")
        for model, (calls, secs, bad, tin, tout) in timing.items():
            lines.append(
                f"- {model}: {calls} new calls, {secs:.1f}s / call, incomplete rankings {bad}/{len(questions)}, "
                f"{tin:.0f} in + {tout:.0f} out tokens / call (cached calls are not counted)"
            )
        lines.append("")
    with REPORT.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(参考答案在 docs/notes.md §0) ===
# 1. 为什么这里的 hit@10 对所有方法都一样? 它说明了重排的什么上限?
# 2. 换 reranker 会影响第 12 周的结论吗? 第 13 周的实验之间还能互相比较吗?
# 3. LLM listwise 漏了编号时, 补齐的顺序为什么用第一阶段的顺序, 而不是随便放到最后?
