"""
Month 1 RAG Demo: 命令行问答, 流式输出 + 来源引用

运行:
    python src/week08_naive_rag/rag_demo.py                # 交互式问答
    python src/week08_naive_rag/rag_demo.py "婚假有几天?"   # 只问一个问题
    python src/week08_naive_rag/rag_demo.py --docs <目录>  # 换成自己的文档目录(PDF/Word/Excel/Markdown/HTML)

命令: 输入问题回车; /k 3 修改 top-k; /show 显示上一次召回的原文; /quit 退出。
第一次运行会解析、切分、embedding 并写入 .cache/chroma/; 之后只处理新增或修改过的文件。
"""

import argparse
import hashlib
from pathlib import Path

from framework.indexing import index_directory
from framework.rag import rag_query
from framework.vector_store import ChromaVectorStore

DEFAULT_DOCS = Path(__file__).resolve().parents[1] / "week06_chunking" / "data" / "docs"


def build_store(docs: Path) -> ChromaVectorStore:
    digest = hashlib.sha1(str(docs.resolve()).encode()).hexdigest()[:10]
    collection = (
        "sample_docs" if docs.resolve() == DEFAULT_DOCS.resolve() else f"docs_{digest}"
    )
    store = ChromaVectorStore(collection)
    report = index_directory(store, docs)
    changed = report["added"] + report["updated"] + report["removed"]
    print(
        f"index ready: {store.count()} chunks from {docs} ({'changed: ' + ', '.join(changed) if changed else 'no changes'})"
    )
    return store


def ask(store: ChromaVectorStore, question: str, k: int):
    print("\n答: ", end="", flush=True)
    answer = rag_query(question, store, k=k, print_answer=True)
    if answer.retrieved:
        print("\n来源:")
        for line in answer.sources():
            print("  " + line)
    return answer


def main():
    parser = argparse.ArgumentParser(
        description="Naive RAG demo over a folder of documents"
    )
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    store = build_store(args.docs)
    if args.question:
        ask(store, args.question, args.k)
        return

    k, last = args.k, None
    print("输入问题开始提问(/k N 修改 top-k, /show 查看召回原文, /quit 退出)")
    while True:
        try:
            line = input("\n问: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line.startswith("/k "):
            k = int(line.split()[1])
            print(f"top-k = {k}")
            continue
        if line == "/show":
            for r in last.retrieved if last else []:
                print(
                    f"\n--- {r.chunk.metadata.get('source')} ({r.score:.2f})\n{r.chunk.text}"
                )
            continue
        last = ask(store, line, k)


if __name__ == "__main__":
    main()
