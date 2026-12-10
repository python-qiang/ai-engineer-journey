"""
第8周 - 任务3: 简单优化尝试 + 第一版 RAG 评估报告

> 基于 08b 的失败案例。Month 1 交付期的临时分工: 代码由教练写好。
> 你的任务: 看每个"旋钮"对检索和回答的影响、回答文末检查题(答案在 docs/notes.md §4); notes §4 就是第一版 RAG 评估报告。

=== 本任务完成后你需要掌握的 ===

1. 手动可调的几个旋钮, 以及它们各自修得了哪类失败:
   - top-k: 多跳和冲突需要更多资料; k 越大噪声和 token 越多
   - chunk_size: 大块上下文完整但向量被稀释, 小块精准但信息不全
   - prompt: 拒答规则、冲突规则; 模型越弱, prompt 的作用越明显
   - 时效加权(recency boost): 新旧规定冲突时让新文档排前面——业务规则, 不是语义
   - 手动改写问题(query rewrite): 否定、措辞差异大时, 换一种问法去检索
   - 手动拆分多跳问题(query decomposition)
2. 这些手动做法在第 10 周会被系统化: Query Rewrite / Multi-Query / Hybrid / Rerank / GraphRAG
3. 每次优化都要在同一套问题上回归测试(regression test), 防止"按下葫芦浮起瓢"(04a 的教训)

=== 练习 ===

运行: python 08c_simple_optimizations.py [e1 e2 e3 e4 e5]
- e1: top-k = 1 / 3 / 5 / 10: 检索命中、回答正确率、平均 prompt token
- e2: chunk_size = 120 / 240 / 480(k=3): 重新入库后的效果
- e3: basic vs strict prompt, 用本地弱模型 qwen2.5:1.5b 在 8 个难题上对比(纯 CPU, 约 10 分钟)
- e4: 冲突问题: k=1 时加"时效加权"能否把 2025 年的规定排到第 1
- e5: 08b 里检索失败的问题(k=1 时), 手动改写 / 拆分之后能否找到
"""

# ============================================================
# 代码
# ============================================================

import json
import statistics
import sys
from pathlib import Path

from framework.consts import LOCAL_WEAK_MODEL
from framework.indexing import chunks_for_file
from framework.parsing import PARSERS
from framework.rag import rag_query
from framework.rag_eval import answer_correct
from framework.retrieval import evidence_rank, load_questions
from framework.vector_store import ChromaVectorStore, SearchResult

HERE = Path(__file__).parent
DOCS = HERE.parents[0] / "week06_chunking" / "data" / "docs"
OLLAMA_CHAT = "http://localhost:11434/v1/chat/completions"


def all_questions() -> list[dict]:
    hard = json.loads(
        (HERE / "data" / "hard_questions.json").read_text(encoding="utf-8")
    )["questions"]
    return load_questions() + hard


def store_with_size(size: int) -> ChromaVectorStore:
    name = "sample_docs" if size == 240 else f"sample_docs_{size}"
    store = ChromaVectorStore(name)
    files = [p for p in sorted(DOCS.iterdir()) if p.suffix.lower() in PARSERS]
    store.sync_files(
        {p: chunks_for_file(p, size=size, overlap=size // 5) for p in files}
    )
    return store


def evaluate(store, questions, **params) -> tuple[int, int, float]:
    hits = correct = 0
    prompt_tokens = []
    for q in questions:
        result = rag_query(q["question"], store, **params)
        if (
            q["evidence"]
            and evidence_rank(q, [r.chunk.text for r in result.retrieved]) is not None
        ):
            hits += 1
        correct += answer_correct(q, result.answer)
        if result.usage:
            prompt_tokens.append(result.usage.get("prompt_tokens", 0))
    return hits, correct, statistics.mean(prompt_tokens) if prompt_tokens else 0.0


def e1():
    print("\n=== e1: top-k ===")
    questions = all_questions()
    answerable = sum(1 for q in questions if q["evidence"])
    store = store_with_size(240)
    print(
        f"{'k':>3}{'evidence in context':>22}{'correct':>10}{'avg prompt tokens':>20}"
    )
    for k in [1, 3, 5, 10]:
        hits, correct, tokens = evaluate(store, questions, k=k)
        print(
            f"{k:>3}{hits:>16}/{answerable:<5}{correct:>6}/{len(questions):<3}{tokens:>18.0f}"
        )


def e2():
    print("\n=== e2: chunk size (k=3) ===")
    questions = all_questions()
    answerable = sum(1 for q in questions if q["evidence"])
    print(
        f"{'size':>5}{'chunks':>8}{'evidence in context':>22}{'correct':>10}{'avg prompt tokens':>20}"
    )
    for size in [120, 240, 480]:
        store = store_with_size(size)
        hits, correct, tokens = evaluate(store, questions, k=3)
        print(
            f"{size:>5}{store.count():>8}{hits:>16}/{answerable:<5}{correct:>6}/{len(questions):<3}{tokens:>18.0f}"
        )


HARD_IDS = ["q08", "q09", "q10", "q22", "h02", "h03", "h08", "h11"]


def e3():
    print(
        f"\n=== e3: basic vs strict prompt with a weak local model ({LOCAL_WEAK_MODEL}), k=5 ==="
    )
    questions = [q for q in all_questions() if q["id"] in HARD_IDS]
    store = store_with_size(240)
    for prompt in ["basic", "strict"]:
        correct = 0
        for q in questions:
            result = rag_query(
                q["question"],
                store,
                k=5,
                prompt=prompt,
                model=LOCAL_WEAK_MODEL,
                url=OLLAMA_CHAT,
            )
            ok = answer_correct(q, result.answer)
            correct += ok
            print(
                f"  [{prompt}] {q['id']} {'ok' if ok else 'X '} {result.answer.strip().replace(chr(10), ' ')[:70]}"
            )
        print(f"  [{prompt}] correct {correct}/{len(questions)}\n")


def recency_boost(
    results: list[SearchResult], per_year: float = 0.1
) -> list[SearchResult]:
    """Business rule, not semantics: newer documents get a small score bonus so a newer rule outranks an older one."""
    newest = max((r.chunk.metadata.get("year", 0) for r in results), default=0)
    boosted = [
        SearchResult(
            r.score - per_year * (newest - r.chunk.metadata.get("year", newest)),
            r.chunk,
        )
        for r in results
    ]
    return sorted(boosted, key=lambda r: r.score, reverse=True)


def e4():
    print("\n=== e4: conflicts at k=1, with and without recency boost ===")
    store = store_with_size(240)
    for question in [
        "出差去上海, 住宿每晚最多能报多少钱?",
        "去深圳出差, 一晚 550 元的酒店能全额报销吗?",
        "现在每周最多可以远程办公几天?",
    ]:
        plain = store.search(question, k=5)
        boosted = recency_boost(plain)
        print(f"  {question}")
        print(
            f"    plain top-1:   {plain[0].chunk.metadata['source']} ({plain[0].score:.3f})"
        )
        print(
            f"    boosted top-1: {boosted[0].chunk.metadata['source']} ({boosted[0].score:.3f})"
        )


REWRITES = [
    (
        "哪些费用报销的时候不需要发票?",
        ["无需发票的费用", "餐补 说明 无需发票"],
        [["无需发票"]],
    ),
    (
        "研发部报销 6 万元, 需要哪几位领导审批? 请说出名字。",
        ["报销 50000 元以上需要谁审批", "研发部总监是谁", "财务总监是谁"],
        [["50000元及以上的", "财务总监审批"], ["研发部总监是周明", "财务总监是陈静"]],
    ),
]


def e5(k: int = 1):
    print(
        f"\n=== e5: manual rewrite / decomposition for retrieval failures (k={k} per query) ==="
    )
    store = store_with_size(240)
    for original, rewrites, evidence in REWRITES:
        q = {"evidence": evidence}
        merged = [r.chunk.text for r in store.search(original, k=k)]
        print(
            f"  original: {original} -> evidence found: {evidence_rank(q, merged) is not None}"
        )
        for rewrite in rewrites:
            hits = [r.chunk.text for r in store.search(rewrite, k=k)]
            merged += [t for t in hits if t not in merged]
            print(
                f"    + {rewrite:<26} -> cumulative evidence found: {evidence_rank(q, merged) is not None}"
            )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]:
        globals()[name]()


"""
=== 检查题(参考答案在 docs/notes.md §4) ===

1. e1 里 k 从 5 加到 10, 正确率和 token 各变化了多少? 你会给 Demo 选多大的 k?
2. e2 里 chunk 变大, 检索命中和 token 怎么变? 为什么不能一味加大 chunk?
3. e3 里弱模型在 basic 和 strict prompt 下的差别是什么? 和 08b 里 qwen-plus 的结果对比说明了什么?
4. e4 的时效加权有什么风险? 什么时候它会帮倒忙?
5. e5 的手动改写说明了什么? 自动化它需要什么(第 10 周)?
"""
