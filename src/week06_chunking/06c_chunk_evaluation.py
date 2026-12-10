"""
第6周 - 第3节 - 任务3: 分块质量评估 —— 用检索指标比较切分配置

> 基于 06a(解析)、06b(切分) 和 05c(hit@k / MRR) 扩展。Month 1 交付期的临时分工: 代码由教练写好。
> 你的任务: 读懂"用 evidence 判断命中"的评测方法、跑通、回答文末检查题(答案在 docs/notes.md §4)。

=== 本任务完成后你需要掌握的 ===

1. 怎么评估分块好不好: 人工抽检(chunk 能否独立看懂) + 检索测试(已知问题能否命中正确内容)
2. 和切分方式无关的命中判断: 每个问题标注"答案所在的原文片段"(evidence), 检索出的 chunk 里包含这些片段就算命中;
   这样不同切法(chunk 边界不同)也能用同一套标注比较
3. 影响检索效果的分块因素(本任务逐个实测): chunk 大小、是否尊重文档结构、overlap、contextual header、
   页眉页脚清洗、OCR、父子分块
4. 多跳问题(multi-hop)的检索评测: 需要两个 evidence 都被召回, 单个 chunk 里不可能同时包含

=== 本任务不需要关心的 ===

- 生成答案的质量 -> 第 8 周(本任务只评检索)
- 向量数据库 -> 第 7 周(这里仍用 05b 那种内存暴力搜索, 封装在 framework/retrieval.py 的 InMemoryIndex)

=== 练习 ===

运行: python 06c_chunk_evaluation.py(云端 flash, 一次完整运行约 0.01 元, 有缓存)
- 24 个问题(data/questions.json, 其中 1 个无法回答、1 个多跳、2 个需要 OCR、2 个涉及文档间冲突)
- 比较 12 种配置的 hit@1 / hit@3 / hit@5 / MRR, 以及每种配置的 chunk 数
- 看 misses@5 列: 哪些问题在前 5 名里都没找到, 回到 06a/06b 找原因
- 写一份"分块策略速查表"到 notes

=== 提示 ===

- 样例文档很短(每节 30~190 字), 所以 chunk_size 的差异比真实文档小; 结论只代表这份语料
"""

# ============================================================
# 代码
# ============================================================

from collections import defaultdict
from pathlib import Path

from framework.chunking import (
    Chunk,
    chunk_sections,
    fixed_size_split,
    parent_child_chunks,
    recursive_split,
)
from framework.parsing import Section, parse_directory, parse_pdf
from framework.retrieval import InMemoryIndex, load_questions, retrieval_metrics

DOCS = Path(__file__).parent / "data" / "docs"
TOP_N = 10


def whole_document_chunks(sections: list[Section], splitter) -> list[Chunk]:
    """Naive pipeline: ignore section structure, join each file into one string and cut it."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for s in sections:
        if s.text:
            by_source[s.metadata["source"]].append(s.text)
    chunks = []
    for source, texts in by_source.items():
        for i, piece in enumerate(splitter("\n".join(texts))):
            chunks.append(
                Chunk(f"{source}-{i}", piece, {"source": source, "chunk_index": i})
            )
    return chunks


def ranked_texts(
    index: InMemoryIndex, questions: list[dict], parents: dict[str, str] | None = None
) -> dict[str, list[str]]:
    result = {}
    for q in questions:
        hits = index.search(q["question"], k=TOP_N * (3 if parents else 1))
        if parents is None:
            result[q["id"]] = [c.text for _, c in hits]
            continue
        seen, texts = set(), []
        for _, child in hits:
            parent_id = child.metadata["parent_id"]
            if parent_id not in seen:
                seen.add(parent_id)
                texts.append(parents[parent_id])
        result[q["id"]] = texts[:TOP_N]
    return result


def main():
    questions = load_questions()
    with_ocr = parse_directory(DOCS, ocr=True)
    without_ocr = parse_directory(DOCS, ocr=False)
    raw_pdf = [
        s for s in with_ocr if s.metadata["source"] != "employee_handbook_2024.pdf"
    ] + parse_pdf(DOCS / "employee_handbook_2024.pdf", clean=False)

    configs: list[tuple[str, list[Chunk], dict | None]] = []
    for size in [60, 120, 240]:
        configs.append(
            (
                f"whole-doc fixed {size}",
                whole_document_chunks(
                    with_ocr, lambda t, s=size: fixed_size_split(t, s)
                ),
                None,
            )
        )
    for size in [60, 120, 240]:
        configs.append(
            (
                f"whole-doc recursive {size}/20%",
                whole_document_chunks(
                    with_ocr, lambda t, s=size: recursive_split(t, s, s // 5)
                ),
                None,
            )
        )
    for size in [60, 120, 240]:
        configs.append(
            (
                f"sections recursive {size}+header",
                chunk_sections(with_ocr, "recursive", size, size // 5),
                None,
            )
        )
    configs.append(
        (
            "sections recursive 120 no header",
            chunk_sections(with_ocr, "recursive", 120, 24, with_header=False),
            None,
        )
    )
    configs.append(
        (
            "raw PDF (no cleaning) 120",
            chunk_sections(raw_pdf, "recursive", 120, 24),
            None,
        )
    )
    configs.append(
        ("no OCR 120", chunk_sections(without_ocr, "recursive", 120, 24), None)
    )
    children, parents = parent_child_chunks(with_ocr, child_size=60, parent_size=400)
    configs.append(("parent-child 60 -> 400", children, parents))

    print(
        f"{len(questions)} questions ({sum(1 for q in questions if q['evidence'])} answerable)\n"
    )
    print(
        f"{'config':<34}{'chunks':>7}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'MRR':>7}  misses@5"
    )
    for name, chunks, parent_map in configs:
        index = InMemoryIndex(chunks)
        m = retrieval_metrics(questions, ranked_texts(index, questions, parent_map))
        print(
            f"{name:<34}{len(chunks):>7}{m['hit@1']:>7.2f}{m['hit@3']:>7.2f}{m['hit@5']:>7.2f}{m['mrr']:>7.3f}  {m['misses@5']}"
        )


if __name__ == "__main__":
    main()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §4) ===

1. 为什么用 evidence(原文片段)判断命中, 而不是用 chunk id? 这个方法有什么漏洞?
2. "whole-doc fixed" 和 "sections recursive" 哪个好? 差距主要出在哪类问题上?
3. contextual header 和页眉页脚清洗, 实测各带来了什么变化? 和你在 06b 检查题里的预期一致吗?
4. "no OCR" 配置漏掉了哪些问题? 这个失败属于解析、切分、检索中的哪一环?
5. 多跳问题 q08 在哪些配置下能在前 5 名里同时找到两段证据? 为什么它特别难?
6. 只有 23 个可回答的问题, 你能从这张表得出多强的结论?
"""
