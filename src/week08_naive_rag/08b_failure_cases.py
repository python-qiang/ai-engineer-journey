"""
第8周 - 任务2: Naive RAG 的失败案例集 —— 失败归因 + RAG Triad

> 基于 08a 扩展。Month 1 交付期的临时分工: 代码由教练写好。本文件的输出(docs/failure_cases.md)是 Month 1 分享
> "遇到的问题和解决方案"的素材。你的任务: 读懂归因规则和 Triad 裁判、跑通、看失败案例、回答文末检查题(答案在 docs/notes.md §3)。

=== 本任务完成后你需要掌握的 ===

1. 失败归因(failure attribution): 一个错误答案, 先判断最早坏在哪一环——
   解析 / 切分(答案根本不在任何一个 chunk 里) -> 检索(在库里但没召回) -> 生成(召回了但答错 / 编造)
   只有先归因, 才知道该改哪里(改 prompt 修不好解析问题)
2. 检索和生成分开评估: 检索看 evidence 是否在 top-k 里(不用 LLM, 便宜、确定); 生成看答案是否正确、是否有依据
3. RAG Triad(RAG 三角), 三个检查点:
   - context relevance(上下文相关性): 召回的资料里有没有回答所需的信息
   - groundedness(有据性): 回答里的每个说法能否在资料里找到依据, 找不到就是幻觉
   - answer relevance(回答相关性): 回答是否切题
   本文件用 LLM 当裁判(LLM-as-judge)打 0/1 分; 裁判本身也会出错, 第 16 周再系统学评估
4. Naive RAG 的典型失败: 检索失败(问法和原文差异大)、噪声干扰、信息分散(答案跨多个 chunk / 多跳)、
   文档冲突(新旧规定)、幻觉(资料没有答案却硬答)、解析丢内容(扫描件没 OCR、页眉页脚 / 换行打断句子)

=== 本任务不需要关心的 ===

- 怎么修 -> 08c 做简单优化; 系统性的方法(Rewrite / Hybrid / Rerank / GraphRAG) -> 第 10 周
- 裁判模型的偏差分析 -> 第 16 周

=== 练习 ===

运行: python 08b_failure_cases.py(约 36 个问题 x 4 种配置的生成 + 失败案例的裁判调用; RAG_MODEL 默认 qwen-plus)
- 4 种配置: baseline(第 7 周的索引 + strict prompt, k=5)、k=1、basic prompt(没有冲突规则和拒答规则)、
  naive pipeline(不做 OCR、PDF 不清洗、固定 120 字切分、basic prompt、k=3)
- 输出: 每种配置的检索命中率和答案正确率、按环节统计的失败数、全部失败案例写入 docs/failure_cases.md
"""

# ============================================================
# 代码
# ============================================================

import json
from collections import Counter
from pathlib import Path

from framework.chunking import chunk_sections
from framework.indexing import index_directory
from framework.parsing import PARSERS, parse_file, parse_pdf
from framework.rag import rag_query
from framework.rag_eval import answer_correct, attribute_failure, judge_triad
from framework.retrieval import evidence_rank, load_questions
from framework.vector_store import ChromaVectorStore

HERE = Path(__file__).parent
DOCS = HERE.parents[0] / "week06_chunking" / "data" / "docs"
REPORT = HERE / "docs" / "failure_cases.md"


def load_all_questions() -> list[dict]:
    hard = json.loads(
        (HERE / "data" / "hard_questions.json").read_text(encoding="utf-8")
    )["questions"]
    return load_questions() + hard


def naive_store() -> ChromaVectorStore:
    """What a first-attempt pipeline looks like: no OCR, raw PDF text, fixed-size chunks, no headers."""
    store = ChromaVectorStore("naive_pipeline")
    chunks_by_file = {}
    for path in sorted(DOCS.iterdir()):
        if path.suffix.lower() not in PARSERS:
            continue
        sections = (
            parse_pdf(path, clean=False, ocr=False)
            if path.suffix == ".pdf"
            else parse_file(path)
        )
        chunks_by_file[path] = chunk_sections(
            sections, "fixed", 120, 0, with_header=False
        )
    store.sync_files(chunks_by_file)
    return store


def baseline_store() -> ChromaVectorStore:
    store = ChromaVectorStore("sample_docs")
    index_directory(store, DOCS)
    return store


CONFIGS = [
    ("baseline", baseline_store, {"k": 5, "prompt": "strict"}),
    ("k=1", baseline_store, {"k": 1, "prompt": "strict"}),
    ("basic prompt", baseline_store, {"k": 5, "prompt": "basic"}),
    ("naive pipeline", naive_store, {"k": 3, "prompt": "basic", "dedup": False}),
]


def run_config(name, make_store, params, questions):
    store = make_store()
    indexed = store.collection.get(include=["documents"])["documents"]
    records = []
    for q in questions:
        result = rag_query(q["question"], store, **params)
        retrieved = [r.chunk.text for r in result.retrieved]
        record = {
            "config": name,
            "question": q,
            "rank": evidence_rank(q, retrieved) if q["evidence"] else None,
            "correct": answer_correct(q, result.answer),
            "stage": attribute_failure(q, result, indexed),
            "answer": result.answer.strip(),
            "sources": result.sources(),
        }
        if record["stage"] != "ok":
            record["triad"] = judge_triad(result)
        records.append(record)
    return records


def write_report(all_records: list[dict]) -> None:
    lines = [
        "# Naive RAG 失败案例集(自动生成)",
        "",
        "> 由 `08b_failure_cases.py` 生成, 单次运行。生成模型 qwen-plus, embedding qwen3.7-text-embedding-flash, 语料是第 6 周的虚构公司文档。",
        "> 归因规则: parse_or_chunk = 答案片段不在任何一个 chunk 里; retrieval = 在库里但没召回; generation = 召回了(或问题无答案)但回答错。",
        "> Triad 是 LLM 裁判给的 0/1 分(context relevance / groundedness / answer relevance), 裁判也可能出错。人工分析见 notes.md §3。",
        "",
    ]
    failures = [r for r in all_records if r["stage"] != "ok"]
    for i, r in enumerate(failures, start=1):
        q, triad = r["question"], r.get("triad", {})
        lines += [
            f"## 案例 {i}: {q['question']}",
            "",
            f"- 配置: {r['config']} | 问题类型: {q['kind']} | 归因: **{r['stage']}** | evidence 排名: {r['rank']}",
            f"- 期望答案包含: {q['answer'] or '(应当拒答)'}",
            f"- Triad: context={triad.get('context_relevance')} grounded={triad.get('groundedness')} answer={triad.get('answer_relevance')}"
            + (
                f" | 无依据的说法: {triad.get('unsupported_claims')}"
                if triad.get("unsupported_claims")
                else ""
            ),
            f"- 召回: {'; '.join(s.split(' (')[0] for s in r['sources'][:3]) or '(无)'}",
            f"- 回答: {r['answer'][:300]}",
            "",
        ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    questions = load_all_questions()
    answerable = [q for q in questions if q["evidence"]]
    all_records = []
    print(f"{len(questions)} questions ({len(answerable)} answerable)\n")
    print(
        f"{'config':<16}{'hit (evidence in context)':>27}{'answer correct':>16}  failures by stage"
    )
    for name, make_store, params in CONFIGS:
        records = run_config(name, make_store, params, questions)
        all_records += records
        hits = sum(
            1 for r in records if r["question"]["evidence"] and r["rank"] is not None
        )
        correct = sum(r["correct"] for r in records)
        stages = Counter(r["stage"] for r in records if r["stage"] != "ok")
        print(
            f"{name:<16}{hits:>21}/{len(answerable):<5}{correct:>10}/{len(questions):<5}  {dict(stages)}"
        )
    write_report(all_records)
    failures = [r for r in all_records if r["stage"] != "ok"]
    print(
        f"\n{len(failures)} failure cases written to {REPORT.relative_to(HERE.parents[1])}"
    )
    print("by kind:", dict(Counter(r["question"]["kind"] for r in failures)))
    print("by stage:", dict(Counter(r["stage"] for r in failures)))
    for r in failures:
        t = r.get("triad", {})
        print(
            f"  [{r['config']}] {r['question']['id']} {r['stage']:<15} triad={t.get('context_relevance')}{t.get('groundedness')}{t.get('answer_relevance')}  {r['answer'][:60]!r}"
        )


if __name__ == "__main__":
    main()


"""
=== 检查题(参考答案在 docs/notes.md §3) ===

1. baseline 和 naive pipeline 的差距主要来自哪一环? 哪些失败是改 prompt 修不好的?
2. k=1 时失败的是哪类问题? 为什么?
3. basic prompt 和 strict prompt 的差别体现在哪些问题上? 无答案的问题(h08、h11)发生了什么?
4. 对一个 generation 失败, Triad 三个分数分别是什么样的组合? groundedness=0 意味着什么?
5. 归因规则的局限: 有没有案例被归错了环节? (提示: 多跳问题、裁判出错、自动判对错的规则太粗)
"""
