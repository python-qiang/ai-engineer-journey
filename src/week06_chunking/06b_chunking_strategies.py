"""
第6周 - 第2节 - 任务2: 分块策略(chunking) —— 固定长度 / 按段落 / 递归, overlap(重叠), metadata

> 基于 06a 的 Section 扩展。Month 1 交付期的临时分工: 代码由教练写好。切分函数在 framework/chunking.py,
> 本文件跑实验。你的任务: 读懂 recursive_split 和 chunk_sections、跑通、回答文末检查题(答案在 docs/notes.md §3)。

=== 本任务完成后你需要掌握的 ===

1. 为什么要分块: embedding 模型有输入上限(nomic 512 token), 而且一段文本只有一个向量, 太长会被稀释(05d 实测);
   生成阶段也只能塞进有限的上下文
2. 三种基本切法:
   - fixed(固定长度): 每 N 个字符切一刀, 简单但会把句子、表格从中间切断
   - paragraph(按段落): 尊重原文结构, 但段落长短不一(太短没信息, 太长超上限)
   - recursive(递归): 先按段落切, 太长再按句号切, 还太长再按逗号切……然后把小片段合并到接近 size。目前最常用的默认方案
3. overlap(重叠): 相邻 chunk 共享一部分内容, 防止关键信息正好被切在边界上; 代价是冗余和重复召回
4. 结构感知(structure-aware)分块: 先按 06a 的章节切成 Section, 再在 Section 内部切, chunk 不会跨章节;
   表格整块保留(太长则按行切并重复表头)
5. chunk 的 metadata: source / page / section / chunk_index, 以及 contextual header(在 chunk 开头加一行"[文件 | 章节]")
6. 长度单位: 中文按字符和按 token 差别很大, 要用模型的 tokenizer 检查 chunk 不超过 embedding 模型上限

=== 本任务不需要关心的 ===

- 语义分块(semantic chunking, 用 embedding 找话题断点)、LLM 分块: 只了解概念, 本节不实现
- 哪种配置检索效果最好 -> 06c 用数据回答
- 代码文件按函数切分 -> 06d

=== 练习 ===

运行: python 06b_chunking_strategies.py [e1 e2 e3 e4 e5]
- e1: 同一份员工手册(拼成整篇, 不看章节), 三种切法的 chunk 数、长度分布、首尾样子
- e2: overlap=0 vs overlap=30: 找出一个句子被切断的边界, 看 overlap 是否把它补全
- e3: 字符数 vs Qwen token 数, chunk 的最大 token 数是否在 nomic 的 512 以内
- e4: 结构感知分块: 全部 6 个文档 -> chunk 列表(带 metadata 和 contextual header)
- e5: 父子分块(parent-child): 小 chunk 用来检索, 命中后返回它所属的大 chunk
"""

# ============================================================
# 代码
# ============================================================

import statistics
import sys
from pathlib import Path

from framework.chunking import (
    chunk_sections,
    fixed_size_split,
    paragraph_split,
    parent_child_chunks,
    recursive_split,
)
from framework.parsing import parse_directory, parse_pdf
from framework.tokens import _resolve_tokenizer

DOCS = Path(__file__).parent / "data" / "docs"
HANDBOOK = DOCS / "employee_handbook_2024.pdf"


def handbook_text() -> str:
    """The whole handbook as one string, ignoring section structure (what a naive pipeline would do)."""
    return "\n".join(s.text for s in parse_pdf(HANDBOOK))


def describe(name: str, chunks: list[str]) -> None:
    lengths = [len(c) for c in chunks]
    print(
        f"{name:<24} n={len(chunks):<3} len min/median/max = {min(lengths)}/{int(statistics.median(lengths))}/{max(lengths)}"
    )


def e1(size: int = 150):
    print(f"\n=== e1: three strategies on the whole handbook (size={size} chars) ===")
    text = handbook_text()
    print(f"handbook: {len(text)} chars")
    results = {
        "fixed": fixed_size_split(text, size),
        "paragraph": paragraph_split(text),
        "recursive": recursive_split(text, size),
    }
    for name, chunks in results.items():
        describe(name, chunks)
    print("\nwhere does each strategy cut? (end of chunk 0 | start of chunk 1)")
    for name, chunks in results.items():
        print(f"  {name:<10} ...{chunks[0][-18:]!r} | {chunks[1][:18]!r}...")


def e2(size: int = 120):
    print(f"\n=== e2: overlap 0 vs 30 (fixed, size={size}) ===")
    text = handbook_text()
    sentences = [s + "。" for s in text.replace("\n", "").split("。") if len(s) > 8]

    def broken(chunks: list[str]) -> list[str]:
        return [s for s in sentences if not any(s in c for c in chunks)]

    for overlap in [0, 30]:
        chunks = fixed_size_split(text.replace("\n", ""), size, overlap)
        cut = broken(chunks)
        print(
            f"overlap={overlap:<3} chunks={len(chunks):<3} sentences not complete in any chunk: {len(cut)}/{len(sentences)}"
        )
        for s in cut[:3]:
            print(f"    cut: {s[:40]}")
    chunks = recursive_split(text.replace("\n", ""), size, 30)
    print(
        f"recursive overlap=30: chunks={len(chunks)}, sentences not complete in any chunk: {len(broken(chunks))}/{len(sentences)}"
    )
    print("\noverlap cost: total chars stored vs original")
    for overlap in [0, 12, 24, 36]:
        chunks = fixed_size_split(text, size, overlap)
        print(
            f"  overlap={overlap:<3} ({overlap / size:.0%}) chunks={len(chunks):<3} stored={sum(map(len, chunks))} (original {len(text)})"
        )


def e3():
    print("\n=== e3: characters vs Qwen tokens ===")
    tokenizer = _resolve_tokenizer("qwen3.7-plus")
    chunks = chunk_sections(parse_directory(DOCS), "recursive", 300, 50)
    ratios = [len(tokenizer.encode(c.text)) / len(c.text) for c in chunks]
    tokens = [len(tokenizer.encode(c.text)) for c in chunks]
    print(
        f"{len(chunks)} chunks, tokens per char: min {min(ratios):.2f} median {statistics.median(ratios):.2f} max {max(ratios):.2f}"
    )
    print(
        f"largest chunk: {max(tokens)} tokens (nomic limit 512, cloud flash limit 128K)"
    )
    for size in [300, 600, 1000]:
        biggest = max(
            len(tokenizer.encode(t)) for t in recursive_split(handbook_text() * 3, size)
        )
        print(f"  recursive size={size} chars -> largest chunk {biggest} tokens")


def e4():
    print("\n=== e4: structure-aware chunks over all documents ===")
    sections = parse_directory(DOCS)
    chunks = chunk_sections(sections, "recursive", 200, 30)
    skipped = [s.metadata["source"] for s in sections if s.metadata.get("needs_ocr")]
    print(
        f"{len(sections)} sections -> {len(chunks)} chunks; skipped (needs OCR): {skipped}"
    )
    text_chunks = [c for c in chunks if c.metadata["kind"] == "text"]
    for chunk in (
        text_chunks[:2] + [c for c in chunks if c.metadata["kind"] == "table"][:1]
    ):
        print(
            f"\nid={chunk.id} metadata={ {k: chunk.metadata.get(k) for k in ('source', 'page', 'section', 'kind', 'chunk_index')} }"
        )
        print(chunk.text)


def e5():
    print("\n=== e5: parent-child chunks ===")
    children, parents = parent_child_chunks(
        parse_directory(DOCS), child_size=60, parent_size=400
    )
    print(f"{len(children)} children -> {len(parents)} parents")
    child = next(c for c in children if "远程办公 1 天" in c.text)
    print(f"child ({len(child.text)} chars): {child.text}")
    print(
        f"its parent ({len(parents[child.metadata['parent_id']])} chars):\n{parents[child.metadata['parent_id']]}"
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]:
        globals()[name]()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §3) ===

1. e1 里固定长度切分在哪里切断了? 递归切分为什么能避开? 按段落切分的问题是什么?
2. e2 里 overlap 补全了被切断的句子吗? overlap 设成 chunk_size 的多少比较合适? 设太大有什么代价?
3. 中文 1 个字大约多少个 Qwen token? 如果用本地 nomic(512 token 上限), chunk_size 用字符数最多能设多大? 为什么要留余量?
4. contextual header("[文件 | 章节]")有什么用? 它会不会有副作用?
5. 父子分块解决什么问题? 它和"直接用大 chunk"相比好在哪里?
"""
