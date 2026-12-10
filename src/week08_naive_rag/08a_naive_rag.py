"""
第8周 - 任务1: 组装 Naive RAG —— 检索 + 拼上下文 + 生成 + 来源引用

> 把第 5-7 周的组件串起来。Month 1 交付期的临时分工: 代码由教练写好。
> 流程在 framework/rag.py, 评测工具在 framework/rag_eval.py; 本文件跑实验。
> 你的任务: 读懂 rag_query 和两个 prompt 版本、跑通、回答文末检查题(答案在 docs/notes.md §2)。

=== 本任务完成后你需要掌握的 ===

1. RAG(Retrieval-Augmented Generation, 检索增强生成)的完整流程:
   用户提问 -> 问题转向量 -> 查向量库召回 top-k chunk -> 编号拼进 prompt -> LLM 依据资料回答 -> 附上来源
   离线部分(ingestion, 入库): 解析 -> 切分 -> embedding -> 存入向量库(第 6、7 周)
2. RAG prompt 的要点: 资料和问题用分隔符隔开; 要求"只依据资料"; 规定资料不足时的固定回答; 要求用 [编号] 引用来源;
   规定资料互相矛盾时怎么办(以生效日期更新的为准)
3. 来源引用(citation): 每个 chunk 带 source / section / page / year, 编号后放进 prompt, 模型用编号引用, 程序再把编号还原成出处
4. 有 RAG vs 无 RAG: 公司内部的规定, 模型训练时没见过, 不给资料只能编(幻觉, hallucination)
5. 评测分两层: 检索有没有找对(evidence 是否在 top-k 里)、回答对不对(关键事实是否都出现)

=== 本任务不需要关心的 ===

- 失败案例的系统分析 -> 08b
- 调参优化 -> 08c
- LangChain 重写 -> 第 9 周; Rerank / Hybrid -> 第 10 周

=== 练习 ===

运行: python 08a_naive_rag.py [e1 e2 e3](生成模型 RAG_MODEL, 默认 qwen-plus; 全部跑完约 50 次调用, 花费很低)
- e1: 一个问题完整走一遍, 打印检索结果、发给模型的完整 prompt、流式回答和来源
- e2: 24 个问题, 有 RAG vs 无 RAG 的正确率对比
- e3: 无 RAG 时模型对"公司内部规定"回答了什么(看幻觉长什么样)

=== 提示 ===

- 向量库沿用第 7 周的 .cache/chroma/ 里的 sample_docs; 不存在时会自动入库
- 正确判断是自动的: 回答里包含所有关键事实即算对; 不可回答的问题必须拒答。这个判断比较粗, 08b 会用 LLM 裁判补充
"""

# ============================================================
# 代码
# ============================================================

import sys
from pathlib import Path

from framework.indexing import index_directory
from framework.rag import PROMPTS, build_context, direct_query, rag_query
from framework.rag_eval import answer_correct
from framework.retrieval import evidence_rank, load_questions
from framework.vector_store import ChromaVectorStore

DOCS = Path(__file__).resolve().parents[1] / "week06_chunking" / "data" / "docs"


def get_store() -> ChromaVectorStore:
    store = ChromaVectorStore("sample_docs")
    index_directory(store, DOCS)
    return store


def e1(question: str = "出差去上海, 住宿每晚最多能报多少钱?"):
    print("\n=== e1: one question end to end ===")
    store = get_store()
    results = store.search(question, k=5)
    print("retrieved:")
    for i, r in enumerate(results, start=1):
        print(
            f"  [{i}] {r.score:.3f} {r.chunk.metadata['source']} | {r.chunk.metadata.get('section')}"
        )
    print("\n--- prompt sent to the model ---")
    print(PROMPTS["strict"].format(context=build_context(results), question=question))
    print("--- streamed answer ---")
    answer = rag_query(question, store, k=5, print_answer=True)
    print("\nsources:")
    for line in answer.sources():
        print("  " + line)
    print("usage:", answer.usage)


def e2():
    print("\n=== e2: RAG vs no RAG on 24 questions ===")
    store = get_store()
    questions = load_questions()
    rows, rag_ok, direct_ok, retrieved_ok, tokens = [], 0, 0, 0, 0
    for q in questions:
        result = rag_query(q["question"], store, k=5)
        direct = direct_query(q["question"])
        r_ok, d_ok = answer_correct(q, result.answer), answer_correct(q, direct)
        rank = (
            evidence_rank(q, [r.chunk.text for r in result.retrieved])
            if q["evidence"]
            else None
        )
        rag_ok += r_ok
        direct_ok += d_ok
        retrieved_ok += rank is not None
        tokens += (result.usage or {}).get("total_tokens", 0)
        rows.append(
            (
                q["id"],
                q["kind"],
                rank,
                r_ok,
                d_ok,
                result.answer.replace("\n", " ")[:50],
            )
        )
    print(
        f"{'id':<5}{'kind':<14}{'evidence rank':>14}{'RAG':>6}{'no RAG':>8}  RAG answer (first 50 chars)"
    )
    for qid, kind, rank, r_ok, d_ok, text in rows:
        print(
            f"{qid:<5}{kind:<14}{str(rank):>14}{'ok' if r_ok else 'X':>6}{'ok' if d_ok else 'X':>8}  {text}"
        )
    answerable = sum(1 for q in questions if q["evidence"])
    print(f"\nretrieval hit@5: {retrieved_ok}/{answerable}")
    print(
        f"answer accuracy: RAG {rag_ok}/{len(questions)}, no RAG {direct_ok}/{len(questions)}"
    )
    print(
        f"RAG generation tokens total: {tokens} (avg {tokens // len(questions)} per question)"
    )


def e3():
    print("\n=== e3: what does the model say WITHOUT retrieval? ===")
    for question in [
        "研发部的同事报销 8000 元, 具体要找谁审批?",
        "青鸾是什么?",
        "现在每周最多可以远程办公几天?",
    ]:
        print(f"\nQ: {question}\nA: {direct_query(question)[:200]}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3"]:
        globals()[name]()


"""
=== 检查题(参考答案在 docs/notes.md §2) ===

1. e1 里发给模型的 prompt 由哪几部分组成? 每条资料前面的"[1] 文件 | 章节 | 年份"有什么用?
2. strict prompt 的 5 条规则各自防的是什么问题? 规则 4(以年份新的为准)有什么风险?
3. e2 里无 RAG 的正确率是多少? 它答对的是哪类问题, 为什么?
4. "检索命中了但答案错了"和"检索没命中所以答错了", 你会分别去改哪一环?
5. 自动判断"回答里包含关键事实"有什么漏洞? 举一个会误判的例子。
"""
