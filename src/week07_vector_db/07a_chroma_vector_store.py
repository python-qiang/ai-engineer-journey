"""
第7周 - 任务1: 向量数据库 —— ChromaDB 存储、检索、metadata 过滤、增量更新

> 基于第 6 周的解析和切分扩展。Month 1 交付期的临时分工: 代码由教练写好。
> 接口和实现在 framework/vector_store.py, 入库流水线在 framework/indexing.py; 本文件跑实验。
> 你的任务: 读懂 VectorStore 接口和 ChromaVectorStore、跑通、回答文末检查题(答案在 docs/notes.md)。

=== 本任务完成后你需要掌握的 ===

1. 为什么需要向量数据库: Python list 不持久(程序一关就没了)、数据量大时暴力搜索太慢、没有过滤和增删改
2. ANN(Approximate Nearest Neighbor, 近似最近邻)索引: 用"可能漏掉极少数结果"换"快很多"
   - HNSW(Hierarchical Navigable Small World, 分层可导航小世界图): 把向量连成多层的图, 从上层粗跳到下层细找; Chroma 默认用它
   - IVF(Inverted File, 倒排文件): 先把向量聚成很多簇, 查询时只搜最近的几个簇
   - 数据量小(几万条以内)时, 暴力搜索和 ANN 结果几乎一样
3. 向量库 vs 传统数据库: 传统库按"值相等 / 范围"查, 向量库按"向量距离最近"查; 大多数向量库也支持 metadata 过滤(where 条件)
4. 选型(只了解): Chroma(轻量、本地、适合学习和原型)、Qdrant / Milvus(生产级、可集群)、pgvector(PostgreSQL 插件)、
   MongoDB Atlas Vector Search(组长倾向的方案, 用聚合管道里的 $vectorSearch 查询)、Pinecone(全托管云服务)
5. 工程要点: 距离度量要和 embedding 一致(cosine)、距离和相似度的换算(Chroma 返回 distance = 1 - cos)、
   记录建库用的 embedding 模型和维度(换模型必须重建)、增量更新(只重新处理变化了的文件)、结果去重、相似度阈值

=== 本任务不需要关心的 ===

- HNSW 参数调优(M、ef_construction、ef_search)、分布式部署 -> 生产再学
- MongoDB 的具体写法 -> 组长分享(我们的接口留好了替换位置)
- 混合检索(BM25 + 向量) -> 第 10 周

=== 练习 ===

运行: python 07a_chroma_vector_store.py [e1 ... e7]
- e1: 把第 6 周的 6 个样例文档入库(增量同步), 看 chunk 数和一次查询的结果
- e2: 持久化: 新建一个客户端重新打开同一个目录, 数据还在
- e3: metadata 过滤: 只搜某种格式 / 某个年份之后的文档
- e4: n_results(top-k)和相似度阈值: 23 个可回答问题 + 5 个无关问题的分数分布, 阈值该设多少
- e5: 去重: 用重叠很大的切分入库, 看前 5 名里的重复内容, 去重后的效果
- e6: 增量更新: 修改一个文件 / 删除一个文件后再同步, 只处理变化的部分
- e7: 用另一个 embedding 模型打开同一个库 -> 拒绝(防止混用向量空间); 以及 Chroma(HNSW)和暴力搜索的结果是否一致

=== 提示 ===

- 依赖: chromadb==1.5.9(pipenv 已安装); 数据库存在 .cache/chroma/(已被 git 忽略, 可以随时删掉重建)
- Chroma 的 metadata 值只能是 str / int / float / bool, 不能是 None(_clean_metadata 处理了)
"""

# ============================================================
# 代码
# ============================================================

import shutil
import statistics
import sys
import tempfile
from pathlib import Path

from framework.chunking import chunk_sections
from framework.indexing import chunks_for_file, index_directory
from framework.parsing import parse_directory
from framework.retrieval import InMemoryIndex, evidence_rank, load_questions
from framework.vector_store import ChromaVectorStore, dedup_results

DOCS = Path(__file__).resolve().parents[1] / "week06_chunking" / "data" / "docs"
OFF_TOPIC = [
    "今天天气怎么样",
    "红烧肉怎么做才好吃",
    "推荐几部好看的电影",
    "Python 的 GIL 是什么",
    "公司股票期权怎么行权",
]


def store() -> ChromaVectorStore:
    return ChromaVectorStore("sample_docs")


def e1():
    print("\n=== e1: index the sample documents ===")
    s = store()
    report = index_directory(s, DOCS)
    print("sync report:", report)
    print("chunks in store:", s.count())
    for r in s.search("出差住宿每晚能报多少", k=3):
        print(
            f"  {r.score:.3f}  {r.chunk.metadata['source']} | {r.chunk.metadata.get('section')}"
        )


def e2():
    print("\n=== e2: persistence ===")
    first = store()
    count = first.count()
    del first
    reopened = store()
    print(f"count before={count}, after reopening a new client={reopened.count()}")
    print(
        "top-1 after reopen:",
        reopened.search("年假要提前几天申请", k=1)[0].chunk.text[:60],
    )


def e3():
    print("\n=== e3: metadata filters ===")
    s = store()
    query = "出差住宿每晚能报多少"
    for label, where in [
        ("no filter", None),
        ("only xlsx", {"format": "xlsx"}),
        ("only docx", {"format": "docx"}),
        ("year >= 2025", {"year": {"$gte": 2025}}),
    ]:
        hits = s.search(query, k=2, where=where)
        print(
            f"  {label:<14} -> {[(round(h.score, 3), h.chunk.metadata['source']) for h in hits]}"
        )


def e4():
    print("\n=== e4: top-k and similarity threshold ===")
    s = store()
    questions = [q for q in load_questions() if q["evidence"]]
    print(
        f"{'k':>3}{'hit rate':>10}{'avg chunks returned that contain no evidence':>48}"
    )
    for k in [1, 3, 5, 10]:
        hits, noise = 0, []
        for q in questions:
            texts = [r.chunk.text for r in s.search(q["question"], k=k)]
            rank = evidence_rank(q, texts)
            hits += rank is not None
            noise.append(k - (1 if rank is not None else 0))
        print(f"{k:>3}{hits / len(questions):>10.2f}{statistics.mean(noise):>48.2f}")
    relevant = [s.search(q["question"], k=1)[0].score for q in questions]
    irrelevant = [s.search(q, k=1)[0].score for q in OFF_TOPIC]
    print(
        f"\ntop-1 score, answerable questions: min {min(relevant):.3f} median {statistics.median(relevant):.3f} max {max(relevant):.3f}"
    )
    print(f"top-1 score, off-topic questions:  {[round(x, 3) for x in irrelevant]}")
    for threshold in [0.4, 0.5, 0.6]:
        kept = sum(x >= threshold for x in relevant)
        leaked = sum(x >= threshold for x in irrelevant)
        print(
            f"  threshold {threshold}: keeps {kept}/{len(relevant)} answerable, lets through {leaked}/{len(irrelevant)} off-topic"
        )


def e5():
    print("\n=== e5: duplicate content in top-k (heavy overlap) ===")
    s = ChromaVectorStore("overlap_demo")
    s.add_chunks(
        chunk_sections(parse_directory(DOCS), "fixed", 40, 30, with_header=False)
    )
    results = s.search("迟到几次会被谈话", k=5)
    for label, items in [
        ("raw top-5", results),
        ("after dedup", dedup_results(results)),
    ]:
        print(f"  {label}:")
        for r in items:
            print(f"    {r.score:.3f}  {r.chunk.text[:46]}")
    s.drop()


def e6():
    print("\n=== e6: incremental update ===")
    workdir = Path(tempfile.mkdtemp())
    for p in DOCS.iterdir():
        shutil.copy(p, workdir / p.name)
    s = ChromaVectorStore("incremental_demo")
    print("first sync:", index_directory(s, workdir, ocr=True))
    print("second sync (nothing changed):", index_directory(s, workdir))
    faq = workdir / "it_support_faq.md"
    faq.write_text(
        faq.read_text(encoding="utf-8")
        + "\n## 打印机\n\n彩色打印需要部门审批, 黑白打印不限。\n",
        encoding="utf-8",
    )
    (workdir / "remote_work_notice_2025.html").unlink()
    print("after editing the FAQ and deleting the notice:", index_directory(s, workdir))
    print(
        "new content searchable:",
        s.search("彩色打印需要审批吗", k=1)[0].chunk.text[-30:],
    )
    print(
        "deleted file still in store:",
        any(
            r.chunk.metadata["source"].startswith("remote_work")
            for r in s.search("远程办公", k=10)
        ),
    )
    s.drop()
    shutil.rmtree(workdir)


def e7():
    print("\n=== e7: model guard, and HNSW vs brute force ===")
    try:
        ChromaVectorStore(
            store().collection.name, model="nomic-embed-text-v2-moe", suffix_model=False
        )
    except ValueError as e:
        print("opening with another model ->", e)
    s = store()
    chunks = [c for p in sorted(DOCS.iterdir()) for c in chunks_for_file(p)]
    exact = InMemoryIndex(chunks)
    same_top1 = same_top5 = 0
    questions = load_questions()
    for q in questions:
        approx_ids = [r.chunk.id for r in s.search(q["question"], k=5)]
        exact_ids = [c.id for _, c in exact.search(q["question"], k=5)]
        same_top1 += approx_ids[0] == exact_ids[0]
        same_top5 += approx_ids == exact_ids
    print(
        f"Chroma vs brute force on {len(questions)} questions: same top-1 {same_top1}, identical top-5 order {same_top5}"
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]:
        globals()[name]()


"""
=== 检查题(参考答案在 docs/notes.md) ===

1. Chroma 返回的是 distance, 我们换算成 score = 1 - distance。为什么建 collection 时要指定 cosine? 如果用默认的 L2 距离会怎样?
2. e4 里 k 从 3 增加到 10, 命中率和噪声各有什么变化? 第 8 周要把这些 chunk 交给 LLM, k 该怎么选?
3. e4 的阈值实验: 有没有一个阈值能完美分开"可回答"和"无关"问题? 为什么"公司股票期权怎么行权"的分数特别高?
4. e6 的增量更新是怎么判断"文件变了"的? 如果只改了切分参数(chunk_size), 这个机制能发现吗? 应该怎么办?
5. 为什么要把 embedding 模型名和维度存进 collection 的 metadata? e7 拒绝打开说明了什么?
6. 如果把 Chroma 换成 MongoDB, framework 里哪些代码要改, 哪些不用改?
"""
