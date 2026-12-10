"""
第6周 - 第4节 - 任务4(北极星): 代码按函数 / 类切分(AST chunking)

> 对应大纲第 6 周"北极星对齐"块: 为最终产品 AI Codebase Copilot 打基础。Month 1 交付期由教练写好代码,
> 你的任务: 读懂 ast 怎么拿到函数的行号范围、跑通、回答文末检查题(答案在 docs/notes.md §5)。

=== 本任务完成后你需要掌握的 ===

1. 代码不能按字符数切: 一个函数被切成两半, 前半块没有返回值, 后半块没有函数名, 两块都答不了"这个函数做什么"
2. AST(Abstract Syntax Tree, 抽象语法树): 解析器把源码变成一棵树, 每个函数 / 类节点都知道自己的起止行号;
   Python 自带 ast 模块。多语言场景常用 tree-sitter(只了解)
3. 代码 chunk 的 metadata: 文件路径、符号名(function / class / method)、起止行号、语言 -> 检索结果能直接定位到代码
4. 代码检索的一个技巧: 把"文件路径 + 符号名 + docstring"放在 chunk 开头, 让自然语言问题更容易匹配到代码

=== 本任务不需要关心的 ===

- 调用关系 / 依赖图(改这里会影响哪里) -> 第 10 周北极星块
- 选择目标代码库 -> 第 8 周北极星块(D2)

=== 练习 ===

运行: python 06d_code_chunking.py, 对本仓库的 src/framework 做实验:
- e1: AST 切分出多少个函数 / 类, 每个 chunk 的 metadata
- e2: 同一批文件用固定 400 字符切分, 有多少个函数被切断
- e3: 用自然语言问 4 个问题("哪个函数负责去掉 PDF 页眉页脚"), 比较两种切法能否把正确的函数排第 1
"""

# ============================================================
# 代码
# ============================================================

import ast
import sys
from pathlib import Path

from framework.chunking import Chunk, fixed_size_split
from framework.retrieval import InMemoryIndex

SOURCE_DIR = Path(__file__).resolve().parents[1] / "framework"
QUESTIONS = [
    ("哪个函数负责识别并去掉 PDF 的页眉页脚?", "_find_repeated_edge_lines"),
    ("embedding 的结果是在哪里按 index 排序的?", "embed"),
    ("表格太长的时候是怎么切开并保留表头的?", "split_table"),
    ("扫描件的 OCR 结果缓存在哪里?", "_ocr_page"),
]


def ast_chunks(directory: Path) -> list[Chunk]:
    """One chunk per top-level function / class (methods stay inside their class)."""
    chunks = []
    for path in sorted(directory.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        for node in ast.parse(source).body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            start = (
                node.decorator_list[0].lineno if node.decorator_list else node.lineno
            )
            code = "\n".join(lines[start - 1 : node.end_lineno])
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            header = f"# file: {path.name} | {kind}: {node.name} | lines {start}-{node.end_lineno}\n"
            metadata = {
                "source": path.name,
                "symbol": node.name,
                "kind": kind,
                "start_line": start,
                "end_line": node.end_lineno,
                "language": "python",
            }
            chunks.append(Chunk(f"{path.name}:{node.name}", header + code, metadata))
    return chunks


def fixed_chunks(directory: Path, size: int = 400) -> list[Chunk]:
    chunks = []
    for path in sorted(directory.glob("*.py")):
        for i, piece in enumerate(
            fixed_size_split(path.read_text(encoding="utf-8"), size)
        ):
            chunks.append(
                Chunk(
                    f"{path.name}#{i}", piece, {"source": path.name, "chunk_index": i}
                )
            )
    return chunks


def e1():
    print("\n=== e1: AST chunks of src/framework ===")
    chunks = ast_chunks(SOURCE_DIR)
    print(
        f"{len(chunks)} chunks; sizes (chars) min {min(len(c.text) for c in chunks)}, max {max(len(c.text) for c in chunks)}"
    )
    for c in chunks[:6]:
        print(f"  {c.metadata}")


def e2():
    print("\n=== e2: how many functions does fixed-size (400 chars) cutting break? ===")
    symbols = ast_chunks(SOURCE_DIR)
    pieces = fixed_chunks(SOURCE_DIR)
    broken = []
    for symbol in symbols:
        body = symbol.text.split("\n", 1)[1]
        if not any(
            body in p.text
            for p in pieces
            if p.metadata["source"] == symbol.metadata["source"]
        ):
            broken.append(symbol.metadata["symbol"])
    print(
        f"{len(broken)}/{len(symbols)} functions/classes are not contained whole in any fixed chunk"
    )
    print(f"  e.g. {broken[:8]}")


def e3():
    print("\n=== e3: natural-language questions -> code (cloud embedding) ===")
    for name, chunks in [
        ("AST", ast_chunks(SOURCE_DIR)),
        ("fixed 400", fixed_chunks(SOURCE_DIR)),
    ]:
        index = InMemoryIndex(chunks)
        correct = 0
        for question, symbol in QUESTIONS:
            top = index.search(question, k=1)[0][1]
            ok = f"def {symbol}(" in top.text or top.metadata.get("symbol") == symbol
            correct += ok
            label = (
                top.metadata.get("symbol")
                or f"{top.metadata['source']}#{top.metadata['chunk_index']}"
            )
            print(f"  [{name}] {question} -> {label} {'ok' if ok else 'MISS'}")
        print(f"  [{name}] top-1 correct: {correct}/{len(QUESTIONS)}\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3"]:
        globals()[name]()


"""
=== 检查题(参考答案在 docs/notes.md §5) ===

1. e2 里固定长度切断了多少个函数? 被切断的函数在检索时会有什么问题?
2. 为什么在 chunk 开头加"文件 | 符号名 | 行号"? 对用户和对检索各有什么好处?
3. 一个很长的类(几百行)整个作为一个 chunk 合适吗? 你会怎么处理?
4. 只靠向量检索能回答"改了 split_table 会影响哪些地方"吗? 缺什么?
"""
