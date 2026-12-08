"""
第5周 - 第1节 - 任务2: 余弦相似度(cosine similarity) 与纯内存语义搜索

> 基于 05a 的 embed() 扩展。Month 1 交付期的临时分工(见 coaching-rules.md):
> 本任务代码全部由教练写好(cosine_similarity 原本留给你写, 你不熟悉 numpy, 经你同意改由教练写)。
> 你的任务: 读懂每一行(尤其是 np.asarray / np.linalg.norm / np.dot 各做什么)、跑通、回答文末检查题。

=== 本任务完成后你需要掌握的 ===

1. 余弦相似度:
   - cos(A, B) = (A·B) / (|A| × |B|), 衡量两个向量的"方向"有多接近, 和长度无关
   - 取值范围 -1 ~ 1: 1 方向相同, 0 无关(垂直), -1 相反
   - 归一化(normalize, 把向量长度缩成 1)之后, 余弦相似度 = 点积(05a 已验证云端向量已归一化)
   - 余弦相似度 vs 欧氏距离(Euclidean distance, 两点之间的直线距离): 向量归一化后两者给出的排序一致

2. 纯内存语义搜索(暴力搜索 brute force):
   - 文档向量化一次 -> 存在内存 list 里; 查询时把 query 向量化, 和每个文档算相似度, 排序取前 K
   - Top-K(取相似度最高的 K 条) 和 相似度阈值(threshold, 低于它的不返回) 各解决什么问题
   - 这就是后面向量数据库(第7周)要替你做的事, 先体验"没有数据库时怎么做"

3. 一个重要认知: 不同模型的余弦分数不能直接比大小(分布不同), 只能比同一个模型内部的排序

=== 本任务不需要关心的 ===

- hit@k / MRR 这类检索评测指标 -> 05c(你自己写)
- 哪个 embedding 模型更好 -> 05c
- 关键词匹配失败、否定词等局限案例 -> 05d
- 向量数据库 / ANN(近似最近邻) 索引 -> 第7周

=== 练习 ===

1. cosine_similarity(a, b) 已实现(numpy, 10 行)。run_cosine_tests() 里的 6 个测试必须全部通过。
   (零向量约定抛出 ValueError)

2. 跑通下面 5 个实验(代码已写好), 把输出贴到 notes 里并写下你的观察:
   - 实验1: 4 个句子两两算相似度, 验证"语义越近分数越高"
   - 实验2: 点积 / 余弦 / 欧氏距离三种度量在归一化向量上的关系
   - 实验3: 对 24 篇 FAQ 做语义搜索, 看几条查询的 Top-3
   - 实验4: 24 条查询的 Top-1 / Top-3 命中率, 按查询类型(kind)分组
   - 实验5: 和 FAQ 无关的查询也会返回"最相似"结果 -> 为什么需要阈值

3. 把观察到的事实记进 src/week05_embedding/docs/notes.md

=== 提示 ===

- 语料是自造的 Python FAQ(data/faq_corpus.json), 不含任何真实公司数据
- embed_many() 带磁盘缓存(.cache/embeddings/): 第一次运行会请求 API, 之后重跑不再花钱
- numpy 已通过 pipenv 安装(numpy==2.5.5)
- 默认用云端 flash 模型; 想试本地模型, 改 MODEL 常量即可(本地第一次会慢)
"""

# ============================================================
# 代码
# ============================================================

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
)
from framework.embeddings import embed_many

CORPUS_PATH = Path(__file__).parent / "data" / "faq_corpus.json"
MODEL, URL = DEFAULT_EMBEDDING_MODEL, beijing_openai_embedding_http_api_url
# MODEL, URL = LOCAL_EMBEDDING_MODEL, ollama_embedding_url


# ---------- YOUR CODE ----------


def cosine_similarity(a, b) -> float:
    """Return the cosine similarity of two vectors (lists or numpy arrays).

    Raises:
        ValueError: if either vector has zero length (norm == 0).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return float(np.dot(a, b) / (norm_a * norm_b))


def run_cosine_tests() -> None:
    assert abs(cosine_similarity([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-9, (
        "identical vectors -> 1"
    )
    assert abs(cosine_similarity([1, 0], [0, 1])) < 1e-9, "orthogonal vectors -> 0"
    assert abs(cosine_similarity([1, 2], [-1, -2]) + 1.0) < 1e-9, (
        "opposite vectors -> -1"
    )
    assert abs(cosine_similarity([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-9, "scale invariant"
    assert abs(cosine_similarity(np.array([3.0, 4.0]), [4.0, 3.0]) - 0.96) < 1e-9, (
        "mixed list/ndarray"
    )
    try:
        cosine_similarity([0, 0], [1, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("zero vector should raise ValueError")
    print("cosine_similarity: all 6 tests passed")


# ---------- Provided code ----------


def load_corpus() -> tuple[list[dict], list[dict]]:
    data = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    return data["docs"], data["queries"]


def doc_text(doc: dict) -> str:
    return f"{doc['title']}\n{doc['text']}"


def build_index(docs: list[dict]) -> list[list[float]]:
    """Embed every document once; the 'index' is just a list of vectors in memory."""
    return embed_many([doc_text(d) for d in docs], model=MODEL, url=URL)


def search(
    query: str,
    docs: list[dict],
    doc_vectors: list[list[float]],
    top_k: int = 3,
    threshold: float | None = None,
) -> list[tuple[float, dict]]:
    """Brute-force semantic search: score every doc, sort, keep top_k above threshold."""
    query_vector = embed_many([query], model=MODEL, url=URL)[0]
    scored = [
        (cosine_similarity(query_vector, v), d) for v, d in zip(doc_vectors, docs)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if threshold is not None:
        scored = [pair for pair in scored if pair[0] >= threshold]
    return scored[:top_k]


def experiment_1():
    print("\n=== Experiment 1: sentence similarity ===")
    sentences = [
        "我喜欢吃苹果",
        "我爱吃水果",
        "苹果公司股价上涨",
        "量子力学的基本原理",
    ]
    vectors = embed_many(sentences, model=MODEL, url=URL)
    pairs = []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            pairs.append(
                (cosine_similarity(vectors[i], vectors[j]), sentences[i], sentences[j])
            )
    for score, a, b in sorted(pairs, reverse=True):
        print(f"{score:.4f}  {a}  <->  {b}")


def experiment_2():
    print("\n=== Experiment 2: dot product vs cosine vs Euclidean distance ===")
    sentences = ["我喜欢吃苹果", "我爱吃水果", "苹果公司股价上涨", "量子力学的基本原理"]
    vectors = np.array(embed_many(sentences, model=MODEL, url=URL))
    base = vectors[0]
    print(f"{'other sentence':<14}{'dot':>9}{'cosine':>9}{'euclid':>9}{'norm':>8}")
    for sentence, v in zip(sentences[1:], vectors[1:]):
        print(
            f"{sentence:<14}{np.dot(base, v):>9.4f}{cosine_similarity(base, v):>9.4f}"
            f"{np.linalg.norm(base - v):>9.4f}{np.linalg.norm(v):>8.4f}"
        )


def experiment_3():
    print("\n=== Experiment 3: semantic search top-3 ===")
    docs, queries = load_corpus()
    doc_vectors = build_index(docs)
    for q in [queries[0], queries[7], queries[8], queries[16]]:
        print(f"\nquery [{q['kind']}]: {q['text']}  (expected {q['expected']})")
        for score, doc in search(q["text"], docs, doc_vectors):
            mark = "  <-- expected" if doc["id"] == q["expected"] else ""
            print(f"  {score:.4f}  {doc['id']} {doc['title']}{mark}")


def experiment_4():
    print("\n=== Experiment 4: top-1 / top-3 accuracy by query kind ===")
    docs, queries = load_corpus()
    doc_vectors = build_index(docs)
    stats = defaultdict(lambda: [0, 0, 0])  # total, top1, top3
    misses = []
    for q in queries:
        ids = [d["id"] for _, d in search(q["text"], docs, doc_vectors, top_k=3)]
        s = stats[q["kind"]]
        s[0] += 1
        s[1] += ids[0] == q["expected"]
        s[2] += q["expected"] in ids
        if ids[0] != q["expected"]:
            misses.append((q["text"], q["expected"], ids))
    total = [sum(col) for col in zip(*stats.values())]
    for kind, (n, t1, t3) in {**stats, "ALL": total}.items():
        print(f"{kind:<14} n={n:<3} top-1={t1}/{n}  top-3={t3}/{n}")
    for text, expected, ids in misses:
        print(f"  miss: {text}  expected={expected}  got={ids}")


def experiment_5():
    print("\n=== Experiment 5: off-topic queries still get a 'most similar' result ===")
    docs, _ = load_corpus()
    doc_vectors = build_index(docs)
    for text in [
        "今天天气怎么样",
        "红烧肉怎么做才好吃",
        "怎么用列表和元组",
        "模块找不到",
    ]:
        score, doc = search(text, docs, doc_vectors, top_k=1)[0]
        print(f"{score:.4f}  {text}  ->  {doc['id']} {doc['title']}")


if __name__ == "__main__":
    run_cosine_tests()
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    experiment_5()

"""
=== 检查题(用自己的话回答, 答不出的我来补讲) ===

1. 05a 里我们验证了云端向量的长度≈1。那么为什么这时"点积 = 余弦相似度"?
   实验2 的三列(dot / cosine / euclid)里, 哪两列的数值应该几乎一样?欧氏距离的大小顺序和余弦相反, 为什么?
2. 余弦相似度为什么不受向量长度影响? 如果改用"点积"来排序、但向量没有归一化, 会出什么问题?
3. search() 里 top_k 和 threshold 分别解决什么问题? 实验5 里无关查询的最高分是多少? 阈值该怎么定?
   (提示: 能不能直接设 0.5? 为什么这个数字换一个模型就不一定适用?)
4. embed_many() 的磁盘缓存让重复实验结果稳定、也省钱。缓存的 key 里为什么必须包含 model 和 dimensions?
   如果你改了文档内容但没改 id, 缓存会出问题吗? (看一下它是用什么做 key 的)
5. 实验4 里, 哪一类 kind 的命中率最低? 你觉得是什么原因? (先猜, 05d 会专门验证)
6. build_index() 把 title 和 text 拼在一起做 embedding。如果只用 text, 你觉得命中率会升还是降? 为什么?
"""
