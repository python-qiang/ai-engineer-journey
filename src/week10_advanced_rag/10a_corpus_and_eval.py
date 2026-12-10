"""
第10周 - 任务 a: 语料与评测集 —— 先有"考卷", 再谈优化

基于第 6 周的解析 / 切分(framework/parsing.py、chunking.py)和第 8 周的 evidence 评测(framework/retrieval.py)扩展。

=== 本任务完成后你需要掌握的 ===

1. 为什么 Advanced RAG 之前要先换语料、扩题目:
   - 第 6-8 周的样例语料只有 6 份文档、23 个 chunk, 几乎什么配置都能命中, Hybrid / Rerank 拉不开差距
   - 优化必须有"能失败的考卷": 题目要覆盖不同的失败类型, 才知道每种技术到底修好了哪一类
2. 评测集(evaluation set)怎么设计:
   - 按失败类型分类(kind): paraphrase(同义改写) / identifier(精确标识符: 类名、环境变量、报错原文) /
     negation(否定) / multi_hop(多跳: 答案在两个 chunk 里) / comparison(对比: 测问题分解) /
     conflict(文档之间互相矛盾或已过时) / unanswerable(资料里没有答案)
   - 中英各一半: 语料是英文, 中文问题就是跨语言检索(cross-lingual retrieval)
   - dev / test 分开: 只看 dev 的失败案例做决定, test 只用来报告(避免 evaluation leakage)
   - evidence 标到原文片段, 和切分方式无关, 所以能横向比较不同 chunk 大小
   - 题目要用自己的话写, 不能抄原文的词, 否则会偏向关键词匹配, 高估后面 10b 的 BM25
3. dense(稠密向量)检索基线: 后面每个优化都要和它比
4. 回归集(regression set): 第 8 周的中文样例语料和 36 题保留, 先确认换 embedding 模型后的基线(q08 多跳)

=== 本任务不需要关心的 ===

- BM25 / 混合检索 -> 10b;  Rerank -> 10c;  Query Rewrite -> 10d
- 生成质量(答案对不对)-> 10e 端到端评估时再测, 本任务只测检索
- 代码切分和调用图 -> 10f

=== 练习 ===

Part A 语料: 下载 httpx 0.29.0(和本项目 venv 里装的一致), 解析 23 篇文档 + CHANGELOG, 统计 section / chunk 数量。
       解析时修了一个第 6 周的 bug: Markdown 代码块里的 "# 注释" 曾被当成标题
Part B 评测集: data/httpx_questions.json 共 56 题, 检查每条 evidence 在语料里都能找到(找不到说明题目或标注写错了);
       再算英文题和证据 chunk 共享多少实词, 找出照抄原文措辞的题
Part C dense 基线: qwen3-vl-embedding, chunk 400 / 800 / 1200 字符(overlap 15%), 只在 dev 上比 hit@k / MRR,
       选定一个大小后, 再按 kind / lang 分组看 dev 和 test
Part D 回归集: 第 8 周的中文语料 36 题, 用第 7 周的 Chroma collection 重跑检索, 确认 q08 第二跳有没有召回

运行: python 10a_corpus_and_eval.py
结果追加到 devenv_temp/test_results/week10/10a_corpus_and_eval.md

=== 实际完成情况(2026-12-09) ===

- 334 个 section; chunk 400 / 800 / 1200 在 dev 上只差 1-2 题, 选 800(428 个 chunk)
- Part B 加了"问题和证据共享多少词"的检查, 查出 4 道英文题贴着原文写(m06 / m08 / k02 / k04), 已改写;
  改写后 dense 基线也掉了约 1 成 —— 照抄让 dense 检索同样虚高
- dense 基线(改写后) hit@5: dev 0.79 / test 0.79, hit@10 0.88 / 0.92; 标识符题 hit@5 = 1.00(错误码类失败仍没复现)
- 弱点: 多跳(dev hit@5 0.00)、冲突(CHANGELOG 那条进不了前 10), 其次是中文问题(比英文低 5-12 个百分点)
- 回归集: h01 已能召回(第 2 名), q08 第二跳排第 8。详见 notes §1

=== 提示 ===

- embed_many 有磁盘缓存, 重跑不花钱; 但缓存是一个 JSON, 每次调用都会整体读一遍, 所以查询要一次批量 embed, 不要一条条调
- 题目和 evidence 是教练写的初稿, 你可以抽查几条: 打开对应文档, 看问题措辞是不是真的没有照抄原文
"""

import collections
import contextlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from corpus import CHUNK_SIZE, build_chunks, doc_files, load_questions, load_sections

from framework.consts import DEFAULT_EMBEDDING_MODEL
from framework.embeddings import embed_many
from framework.free_models import ensure_quota
from framework.indexing import index_directory
from framework.retrieval import _compact, evidence_rank, retrieval_metrics
from framework.retrieval import load_questions as load_regression_questions
from framework.vector_store import ChromaVectorStore

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week10"
SIZES = (400, 800, 1200)
K = 10
_STOPWORDS_TEXT = (
    "a an the i my me do does how can what which is are to of in on for and or with from when it its be by "
    "not no than then into there their this that why isn't still now"
)
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def dense_rank(chunks, questions, model=DEFAULT_EMBEDDING_MODEL, k=K):
    """Brute-force cosine ranking; chunk and query vectors are embedded in one batch each (cache-friendly)."""
    matrix = np.array(embed_many([c.text for c in chunks], model=model))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    queries = np.array(embed_many([q["question"] for q in questions], model=model))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    scores = queries @ matrix.T
    return {
        q["id"]: [chunks[i].text for i in np.argsort(-row)[:k]]
        for q, row in zip(questions, scores)
    }


def fmt(metrics):
    return " | ".join(
        f"{metrics[key]:.2f}" for key in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr")
    )


def grouped_table(questions, ranked, field):
    print(f"\n| {field} | n | hit@1 | hit@3 | hit@5 | hit@10 | MRR |")
    print("|---|---|---|---|---|---|---|")
    for value in sorted({q[field] for q in questions}):
        subset = [q for q in questions if q[field] == value and q["evidence"]]
        if subset:
            print(
                f"| {value} | {len(subset)} | {fmt(retrieval_metrics(subset, ranked, ks=(1, 3, 5, 10)))} |"
            )


def part_a():
    print("\n## Part A: corpus\n")
    files, sections = doc_files(), load_sections()
    print(
        f"- files: {len(files)} (docs + CHANGELOG), sections: {len(sections)}, "
        f"characters: {sum(len(s.text) for s in sections)}"
    )
    print("\n| chunk size | overlap | chunks | avg chars |")
    print("|---|---|---|---|")
    for size in SIZES:
        chunks = build_chunks(size, size * 15 // 100)
        print(
            f"| {size} | {size * 15 // 100} | {len(chunks)} | {sum(len(c.text) for c in chunks) // len(chunks)} |"
        )


def lexical_overlap(questions, chunks):
    """English, non-identifier questions: which question words also appear in the first evidence chunk.

    Topic nouns (proxy, timeout) are unavoidable; shared verbs / phrasing mean the question copies the docs
    and will favour keyword search (BM25) in 10b.
    """
    print(
        "\n### lexical overlap: question words also in the evidence chunk (en, non-identifier)\n"
    )
    print("| id | kind | shared / content words | shared |")
    print("|---|---|---|---|")
    for q in questions:
        if q["lang"] != "en" or q["kind"] == "identifier" or not q["evidence"]:
            continue
        needles = [_compact(s) for s in q["evidence"][0]]
        chunk = next(
            c.text.lower()
            for c in chunks
            if all(n in _compact(c.text) for n in needles)
        )
        words = [
            w
            for w in re.findall(r"[a-z0-9_]+", q["question"].lower())
            if w not in STOPWORDS
        ]
        shared = [w for w in words if re.search(rf"\b{re.escape(w)}\b", chunk)]
        print(
            f"| {q['id']} | {q['kind']} | {len(shared)}/{len(words)} | {' '.join(shared)} |"
        )


def part_b(questions):
    print("\n## Part B: evaluation set\n")
    for field in ("kind", "lang", "split"):
        print(f"- {field}: {dict(collections.Counter(q[field] for q in questions))}")
    chunks = build_chunks()
    texts = [_compact(c.text) for c in chunks]
    missing = [
        (q["id"], group)
        for q in questions
        for group in q["evidence"]
        if not any(all(_compact(s) in t for s in group) for t in texts)
    ]
    print(
        f"- evidence groups not found in any chunk (size {CHUNK_SIZE}): {missing or 'none'}"
    )
    lexical_overlap(questions, chunks)


def part_c(questions):
    print(f"\n## Part C: dense baseline ({DEFAULT_EMBEDDING_MODEL}, top-{K})\n")
    dev = [q for q in questions if q["split"] == "dev"]
    print("### chunk size on dev\n")
    print("| size | hit@1 | hit@3 | hit@5 | hit@10 | MRR | misses@5 |")
    print("|---|---|---|---|---|---|---|")
    ranked_by_size = {}
    for size in SIZES:
        ranked_by_size[size] = dense_rank(
            build_chunks(size, size * 15 // 100), questions
        )
        m = retrieval_metrics(dev, ranked_by_size[size], ks=(1, 3, 5, 10))
        print(f"| {size} | {fmt(m)} | {', '.join(m['misses@5'])} |")

    ranked = ranked_by_size[CHUNK_SIZE]
    for split in ("dev", "test"):
        subset = [q for q in questions if q["split"] == split]
        print(
            f"\n### size {CHUNK_SIZE}, {split}: overall {fmt(retrieval_metrics(subset, ranked, ks=(1, 3, 5, 10)))}"
        )
        grouped_table(subset, ranked, "kind")
        grouped_table(subset, ranked, "lang")

    print(f"\n### per-question rank (size {CHUNK_SIZE}; None = not in top-{K})\n")
    for q in questions:
        if q["evidence"]:
            print(
                f"- {q['id']} [{q['split']}/{q['lang']}/{q['kind']}] rank={evidence_rank(q, ranked[q['id']])}"
            )
    return ranked


def part_d():
    print("\n## Part D: regression set (week 8 Chinese sample docs, 36 questions)\n")
    store = ChromaVectorStore("sample_docs")
    index_directory(store, ROOT / "src" / "week06_chunking" / "data" / "docs")
    hard = json.loads(
        (ROOT / "src" / "week08_naive_rag" / "data" / "hard_questions.json").read_text(
            encoding="utf-8"
        )
    )
    questions = load_regression_questions() + hard["questions"]
    ranked = {
        q["id"]: [r.chunk.text for r in store.search(q["question"], k=K)]
        for q in questions
    }
    print(
        f"- {store.count()} chunks, overall: {fmt(retrieval_metrics(questions, ranked, ks=(1, 3, 5, 10)))}"
    )
    for qid in ("q08", "h01", "h03"):
        q = next(q for q in questions if q["id"] == qid)
        found = [
            any(all(_compact(s) in _compact(t) for s in group) for t in ranked[qid][:5])
            for group in q["evidence"]
        ]
        print(
            f"- {qid} ({q['kind']}): rank={evidence_rank(q, ranked[qid])}, evidence groups in top-5: {found}"
        )


if __name__ == "__main__":
    questions = load_questions()
    chars = sum(
        len(c.text) for size in SIZES for c in build_chunks(size, size * 15 // 100)
    )
    ensure_quota({DEFAULT_EMBEDDING_MODEL: chars // 3})
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "10a_corpus_and_eval.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n# RUN: {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        part_a()
        part_b(questions)
        part_c(questions)
        part_d()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. 为什么不直接沿用第 8 周那 36 道题来评估 Hybrid / Rerank? 换成 httpx 语料解决了什么问题?
2. 题目为什么要用自己的话写, 而不能直接从文档里抄一句话改成问句? 抄了会让哪种检索方法占便宜?
3. chunk 大小为什么只在 dev 上比? 如果看着 test 的结果去挑大小, 会出什么问题?
4. Markdown 代码块里的 "# 注释" 被当成标题, 会让检索结果出什么错?
5. unanswerable 题没有 evidence, 检索指标里不算它; 那它在哪一步才有意义?
"""
