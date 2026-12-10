"""
第9周 - 第3节 - 任务1: Retriever 与 RAG Chain —— 用 LCEL 重写第 8 周的 Naive RAG

基于 01a / 02a 扩展: 第 8 周 framework/rag.py 的 rag_query(检索 -> 去重 -> 拼编号资料 -> strict prompt -> 生成)
用 LangChain 重写, 在第 8 周的 36 个问题上和手写版对比。目标不是"更短", 而是"行为完全一样", 再看省了什么、多了什么。

=== 本任务完成后你需要掌握的 ===

1. BaseRetriever: 实现 _get_relevant_documents(query) -> list[Document], 就成了一个 Runnable, 能接在 | 里
   - 本任务包装的是第 7 周的 ChromaVectorStore: 保留它的 embedding 模型检查和去重, 只是换个接口
   - Document = page_content + metadata, 相似度分数放进 metadata(LangChain 没有统一的分数字段)
2. LCEL 版 RAG 的标准形状:
       {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | model | parser
   - 第一个 dict 是 RunnableParallel: 同一个输入同时喂给两条分支
   - 要同时返回答案和来源: RunnablePassthrough.assign(docs=...) 一步步往 dict 里加字段, 而不是只留最后的字符串
3. 条件分支: 检索结果为空就不调模型直接返回"没找到"(rag_query 的短路), 用 RunnableBranch 写
4. langchain_chroma.Chroma 也能直接打开第 7 周建好的 collection, 但要自己提供 Embeddings 适配器,
   并且会绕过 ChromaVectorStore 的"模型和维度必须一致"检查 —— 框架给的现成类不知道你的项目约束
5. 0.x 教程里的 create_retrieval_chain / create_stuff_documents_chain 在 1.x 已移到 langchain-classic(见 notes §0),
   它们做的就是第 2 点那几行
6. callbacks: 给链传一个 handler, 不改链本身就能看到每一步(检索了什么、prompt 多长) —— 第 14 周可观测性的雏形

=== 本任务不需要关心的 ===

- Query Rewrite、Hybrid Search、Rerank -> 第 10 周(本任务刻意保持和第 8 周一样的 Naive RAG)
- LangSmith -> 第 14 周
- 用 LangChain 的 loader / text splitter 重做解析和切分: 第 6 周的解析更贴合样例文档(表格整块、OCR), 不换

=== 练习 ===

Part A 一致性: 36 题(第 6 周 24 题 + 第 8 周 12 道难题), 手写 rag_query 和 LCEL 链各跑一遍(同一个生成模型 qwen4-35b-a3b):
   检索到的 chunk id 是否完全相同 / prompt token 是否相同 / answer_correct 各多少
Part B langchain_chroma.Chroma 直接打开同一个 collection, top-5 的 chunk id 和 ChromaVectorStore 是否一致; 分数是什么含义
Part C callbacks: 一个最小的 handler 打印检索结果和每次模型调用的 token
Part D 代码量: rag_query 一套 vs LCEL 一套各多少行

   运行: python 03a_rag_chain.py [A|B|C|D]   (默认全跑)
   结果追加到 devenv_temp/test_results/week09/03a_rag_chain.md

=== 提示 ===

- 拼资料直接复用 framework/rag.py 的 build_context(把 Document 转回 SearchResult), 保证 prompt 逐字相同
- 第 8 周的数字是 qwen-plus + qwen3.7-text-embedding-flash 跑的; 现在默认 embedding 是 qwen3-vl-embedding,
  所以和第 8 周的分数不能直接比, 只比当天的手写版 vs LCEL 版
- 两版各自调用模型, 回答文字不会一样(采样随机性); 比的是 answer_correct 和检索/prompt 是否一致
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import inspect
import json
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from pydantic import ConfigDict

from framework.chunking import Chunk
from framework.consts import (
    LOCAL_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
    ollama_embedding_url,
)
from framework.embeddings import embed_many
from framework.indexing import index_directory
from framework.lc import chat_model
from framework.rag import NOT_FOUND, PROMPTS, build_context, rag_query
from framework.rag_eval import answer_correct
from framework.retrieval import load_questions
from framework.vector_store import ChromaVectorStore, SearchResult, dedup_results

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "src" / "week06_chunking" / "data" / "docs"
HARD = ROOT / "src" / "week08_naive_rag" / "data" / "hard_questions.json"
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week09"
MODEL = "qwen4-35b-a3b"
K = 5


class StoreRetriever(BaseRetriever):
    """Our ChromaVectorStore behind the LangChain retriever interface, with rag_query's over-fetch + dedup."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    store: ChromaVectorStore
    k: int = K
    dedup: bool = True

    def _get_relevant_documents(self, query, *, run_manager=None):
        results = self.store.search(query, k=self.k * 2 if self.dedup else self.k)
        results = (dedup_results(results) if self.dedup else results)[: self.k]
        return [
            Document(
                page_content=r.chunk.text,
                id=r.chunk.id,
                metadata={**r.chunk.metadata, "score": r.score},
            )
            for r in results
        ]


def to_results(docs):
    return [
        SearchResult(
            d.metadata["score"],
            Chunk(
                d.id,
                d.page_content,
                {k: v for k, v in d.metadata.items() if k != "score"},
            ),
        )
        for d in docs
    ]


def build_lcel_rag(retriever, model=MODEL):
    """{"question"} -> {"question", "docs", "message", "answer"}; no docs -> NOT_FOUND without calling the model."""
    prompt = ChatPromptTemplate.from_messages([("user", PROMPTS["strict"])])
    generate = (
        RunnableLambda(
            lambda x: {
                "context": build_context(to_results(x["docs"])),
                "question": x["question"],
            }
        )
        | prompt
        | chat_model(model)
    )
    return (
        RunnablePassthrough.assign(
            docs=RunnableLambda(lambda x: x["question"]) | retriever
        )
        .assign(
            message=RunnableBranch(
                (lambda x: not x["docs"], RunnableLambda(lambda _: None)), generate
            )
        )
        .assign(
            answer=lambda x: (
                NOT_FOUND
                if x["message"] is None
                else StrOutputParser().invoke(x["message"])
            )
        )
    )


def get_store():
    store = ChromaVectorStore("sample_docs")
    index_directory(store, DOCS)
    return store


def questions():
    hard = json.loads(HARD.read_text(encoding="utf-8"))["questions"]
    return load_questions() + hard


def part_a(store):
    print(
        f"\n## Part A: hand-written rag_query vs LCEL chain on 36 questions ({MODEL}, k={K})\n"
    )
    chain = build_lcel_rag(StoreRetriever(store=store))
    rows = []
    for q in questions():
        hand = rag_query(q["question"], store, k=K, model=MODEL)
        lcel = chain.invoke({"question": q["question"]})
        usage = (
            (lcel["message"].usage_metadata or {})
            if lcel["message"] is not None
            else {}
        )
        rows.append(
            {
                "id": q["id"],
                "same_chunks": [r.chunk.id for r in hand.retrieved]
                == [d.id for d in lcel["docs"]],
                "hand_prompt": (hand.usage or {}).get("prompt_tokens"),
                "lcel_prompt": usage.get("input_tokens"),
                "hand_ok": answer_correct(q, hand.answer),
                "lcel_ok": answer_correct(q, lcel["answer"]),
                "hand": hand.answer,
                "lcel": lcel["answer"],
            }
        )
        print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    n = len(rows)
    print("| metric | result |")
    print("|---|---|")
    print(
        f"| same retrieved chunk ids (in order) | {sum(r['same_chunks'] for r in rows)}/{n} |"
    )
    print(
        f"| same prompt tokens | {sum(r['hand_prompt'] == r['lcel_prompt'] for r in rows)}/{n} |"
    )
    print(f"| answer_correct, hand-written | {sum(r['hand_ok'] for r in rows)}/{n} |")
    print(f"| answer_correct, LCEL | {sum(r['lcel_ok'] for r in rows)}/{n} |")
    print("\nrows where anything differs:")
    for r in rows:
        if not (
            r["same_chunks"]
            and r["hand_prompt"] == r["lcel_prompt"]
            and r["hand_ok"] == r["lcel_ok"]
            and r["hand_ok"]
        ):
            print(
                f"- {r['id']}: chunks_same={r['same_chunks']} prompt {r['hand_prompt']} vs {r['lcel_prompt']} "
                f"ok {r['hand_ok']} vs {r['lcel_ok']}\n  hand: {r['hand'][:110]!r}\n  lcel: {r['lcel'][:110]!r}"
            )
    return rows


class FrameworkEmbeddings(Embeddings):
    """framework.embeddings.embed_many behind the LangChain Embeddings interface."""

    def __init__(self, model, url=beijing_openai_embedding_http_api_url):
        self.model, self.url = model, url

    def embed_documents(self, texts):
        return embed_many(texts, model=self.model, url=self.url)

    def embed_query(self, text):
        return embed_many([text], model=self.model, url=self.url)[0]


def part_b(store):
    print("\n## Part B: langchain_chroma.Chroma on the same collection\n")
    lc_store = Chroma(
        collection_name=store.collection.name,
        client=store.client,
        embedding_function=FrameworkEmbeddings(store.model),
    )
    print(
        f"collection {store.collection.name!r}: {lc_store._collection.count()} chunks, "
        f"metadata {store.collection.metadata}"
    )
    same = 0
    qs = questions()[:10]
    for q in qs:
        ours = store.search(q["question"], k=K)
        theirs = lc_store.similarity_search_with_score(q["question"], k=K)
        same += [r.chunk.id for r in ours] == [d.id for d, _ in theirs]
    print(f"top-{K} ids identical (no dedup on either side): {same}/{len(qs)}")
    ours = store.search(qs[0]["question"], k=3)
    theirs = lc_store.similarity_search_with_score(qs[0]["question"], k=3)
    print(
        f"scores for {qs[0]['question']!r}: ChromaVectorStore similarity {[round(r.score, 3) for r in ours]}, "
        f"Chroma.similarity_search_with_score {[round(s, 3) for _, s in theirs]}"
    )
    relevance = lc_store.similarity_search_with_relevance_scores(qs[0]["question"], k=3)
    print(
        f"similarity_search_with_relevance_scores {[round(s, 3) for _, s in relevance]}"
    )
    retriever = lc_store.as_retriever(search_kwargs={"k": 3, "filter": {"year": 2024}})
    print(
        f"as_retriever with filter year=2024 -> {[d.metadata.get('source') for d in retriever.invoke('住宿标准')]}"
    )
    try:
        Chroma(
            collection_name=store.collection.name,
            client=store.client,
            embedding_function=FrameworkEmbeddings(
                LOCAL_EMBEDDING_MODEL, ollama_embedding_url
            ),
        ).similarity_search("住宿标准", k=1)
        print(
            f"wrong embedding model ({LOCAL_EMBEDDING_MODEL}): no error raised by langchain_chroma"
        )
    except Exception as e:  # noqa: BLE001 - we want to see what happens
        print(
            f"wrong embedding model ({LOCAL_EMBEDDING_MODEL}): {type(e).__name__}: {str(e)[:120]}"
        )


class TraceHandler(BaseCallbackHandler):
    def on_retriever_end(self, documents, **kwargs):
        print(
            f"  [retriever] {len(documents)} docs: "
            f"{[(d.metadata.get('source'), round(d.metadata.get('score', 0), 2)) for d in documents]}"
        )

    def on_chat_model_start(self, serialized, messages, **kwargs):
        print(
            f"  [model start] {sum(len(m.content) for m in messages[0])} chars of prompt"
        )

    def on_llm_end(self, response, **kwargs):
        message = response.generations[0][0].message
        print(f"  [model end] usage={message.usage_metadata}")


def part_c(store):
    print("\n## Part C: callbacks\n")
    chain = build_lcel_rag(StoreRetriever(store=store))
    for question in ("出差去上海, 住宿每晚最多能报多少钱?", "公司年会在哪里举办?"):
        print(f"question: {question}")
        out = chain.invoke(
            {"question": question}, config={"callbacks": [TraceHandler()]}
        )
        print(f"  answer: {out['answer'][:80]!r}")


def part_d():
    print("\n## Part D: lines of code\n")
    hand = sum(
        len(inspect.getsource(f).splitlines()) for f in (rag_query, build_context)
    )
    lcel = sum(
        len(inspect.getsource(o).splitlines())
        for o in (StoreRetriever, to_results, build_lcel_rag)
    )
    print(
        f"- hand-written rag_query + build_context: {hand} lines (plus stream_chat in framework/chat.py)"
    )
    print(
        f"- LCEL: StoreRetriever + to_results + build_lcel_rag: {lcel} lines (and it reuses build_context)"
    )


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    parts = sys.argv[1:] or ["A", "B", "C", "D"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "03a_rag_chain.md"
    store = get_store()
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(
            f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}, parts={parts}, "
            f"embedding={store.model}, {store.count()} chunks"
        )
        print(f"{'#' * 70}")
        if "A" in parts:
            rows = part_a(store)
            (RESULTS_DIR / "03a_records.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=1)
            )
        if "B" in parts:
            part_b(store)
        if "C" in parts:
            part_c(store)
        if "D" in parts:
            part_d()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §3.4) ===

1. {"context": retriever | format_docs, "question": RunnablePassthrough()} 这个 dict 在链里起什么作用? 去掉 question 那一项会怎样?
2. 只返回答案字符串的链, 为什么没法做"来源引用"? 本任务是怎么把检索到的文档一路带到输出里的?
3. 直接用 langchain_chroma.Chroma 打开第 7 周的 collection, 丢掉了 ChromaVectorStore 的哪些保护?
4. Chroma.similarity_search_with_score 返回的分数和 ChromaVectorStore.search 的 score 含义一样吗? 设阈值时要注意什么?
5. callbacks 和在链里插一个 RunnableLambda(print) 有什么区别? 为什么可观测性更适合用前者?
"""
