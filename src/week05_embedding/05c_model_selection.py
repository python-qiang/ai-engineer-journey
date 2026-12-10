"""
第5周 - 第1节 - 任务3: Embedding 模型选型实验(hit@k / MRR)

> 基于 05b 的余弦检索扩展。Month 1 交付期的临时分工: 本文件代码全部由教练写好,
> 你的任务是读懂指标的定义、跑通实验、回答文末检查题(答案在 docs/notes.md §9)。

=== 本任务完成后你需要掌握的 ===

1. 检索评测指标(retrieval metrics):
   - hit@k: 前 k 条结果里是否包含正确文档(命中=1, 没命中=0), 对所有问题取平均
   - MRR(Mean Reciprocal Rank, 平均倒数排名): 正确文档排第 r 位就记 1/r(排第1得1, 第2得0.5, 没出现得0), 再取平均;
     比 hit@k 更看重"排得靠前"
   - 为什么选型不能只比句子对的余弦分数: 不同模型的分数分布不同(不可直接比大小), 只有"排序结果"才可比

2. 实验设计的几个要点:
   - 语料要有干扰文档(distractor, 主题相近但答案不同), 否则所有模型都接近满分, 看不出差别
   - 评测集分成 dev(开发集, 用来观察失败案例、做决策)和 test(测试集, 只用来报告最终数字),
     避免 evaluation leakage(评测泄漏: 一边看答案一边调参, 数字就虚高了)
   - 样本量小(48 条)时, 差一两条就是 2~4 个百分点, 不能把小差异当结论

3. 影响检索质量的几个旋钮(本任务逐个实测):
   - query / document 指令前缀(instruction prefix), 例如 nomic 的 `search_query: ` / `search_document: `
   - 文档是否带标题(title + text 还是只用 text)
   - 输出维度(dimensions): 维度越小越省存储, 但会不会掉点
   - query 和 document 必须使用同一个模型编码(否则不在同一个向量空间)

=== 本任务不需要关心的 ===

- 关键词匹配失败、否定词的专项分析 -> 05d
- 混合检索、重排序(rerank) -> 第10周
- 向量数据库 -> 第7周

=== 练习 ===

1. 读懂 hit_at_k / reciprocal_rank 的实现, 并跑通 run_metric_tests()
2. 跑通 5 个实验(用法: python 05c_model_selection.py e1 e2 ..., 不带参数则全跑; 本地模型第一次要几分钟):
   - e1: 三个模型的基线对比(hit@1/3/5, MRR, dev / test 分开, 按查询类型分组)
   - e2: nomic 加 / 不加指令前缀
   - e3: 文档带标题 vs 只用正文(云端)
   - e4: 云端输出维度 1024 / 768 / 512 / 256
   - e5: query 和 document 用不同模型编码(同为 768 维的 gemma / nomic), 以及维度不同时会发生什么
3. 把结果和你的观察记进 notes.md; 写一段"选型结论"(注明: 仅限这份 48 篇自造语料, 单次运行)

=== 提示 ===

- 语料: data/faq_corpus.json(24 篇) + data/faq_corpus_hard.json(24 篇干扰文档), 共 48 篇文档 / 48 条查询
- 向量有磁盘缓存(.cache/embeddings/), 重跑不再花钱; 云端的费用估算会打印出来
- 余弦相似度用矩阵乘法一次算完: 向量先做 L2 归一化, 再 Q @ D.T 就得到所有 (查询, 文档) 对的余弦值
"""

# ============================================================
# 代码
# ============================================================

import json
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from framework.consts import (
    DEFAULT_EMBEDDING_MODEL,
    LOCAL_EMBEDDING_MODEL,
    beijing_openai_embedding_http_api_url,
    ollama_embedding_url,
)
from framework.embeddings import embed_many
from framework.tokens import _resolve_tokenizer

DATA_DIR = Path(__file__).parent / "data"
CLOUD_PRICE_CNY_PER_MILLION_TOKENS = (
    0.125  # qwen3.7-text-embedding-flash, Beijing, per official docs
)
FIXED_OVERHEAD_TOKENS_PER_TEXT = 16  # measured in 05a


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    url: str
    dimensions: int | None = None
    query_prefix: str = ""
    doc_prefix: str = ""
    doc_with_title: bool = True


CLOUD = Config(
    "cloud flash", DEFAULT_EMBEDDING_MODEL, beijing_openai_embedding_http_api_url
)
GEMMA = Config("local gemma-270m", LOCAL_EMBEDDING_MODEL, ollama_embedding_url)
NOMIC = Config("local nomic-v2-moe", "nomic-embed-text-v2-moe", ollama_embedding_url)
NOMIC_PREFIXED = replace(
    NOMIC,
    name="nomic + prefixes",
    query_prefix="search_query: ",
    doc_prefix="search_document: ",
)


# ---------- Metrics ----------


def hit_at_k(ranked_ids: list[str], expected_id: str, k: int) -> float:
    """1.0 if the expected doc is within the top k, else 0.0."""
    return 1.0 if expected_id in ranked_ids[:k] else 0.0


def reciprocal_rank(ranked_ids: list[str], expected_id: str) -> float:
    """1 / rank of the expected doc (rank starts at 1); 0.0 if it never appears."""
    if expected_id not in ranked_ids:
        return 0.0
    return 1.0 / (ranked_ids.index(expected_id) + 1)


def run_metric_tests() -> None:
    ranked = ["a", "b", "c", "d", "e"]
    assert hit_at_k(ranked, "a", 1) == 1.0
    assert hit_at_k(ranked, "c", 2) == 0.0
    assert hit_at_k(ranked, "c", 3) == 1.0
    assert hit_at_k(ranked, "zzz", 5) == 0.0
    assert reciprocal_rank(ranked, "a") == 1.0
    assert reciprocal_rank(ranked, "b") == 0.5
    assert abs(reciprocal_rank(ranked, "c") - 1 / 3) < 1e-9
    assert reciprocal_rank(ranked, "zzz") == 0.0
    mrr = np.mean([reciprocal_rank(ranked, e) for e in ["a", "b", "zzz"]])
    assert abs(mrr - 0.5) < 1e-9
    print("metrics: all tests passed")


# ---------- Corpus / ranking ----------


def load_corpus() -> tuple[list[dict], list[dict]]:
    base = json.loads((DATA_DIR / "faq_corpus.json").read_text(encoding="utf-8"))
    hard = json.loads((DATA_DIR / "faq_corpus_hard.json").read_text(encoding="utf-8"))
    return base["docs"] + hard["docs"], base["queries"] + hard["queries"]


def split_of(query: dict) -> str:
    """Even query numbers -> test, odd -> dev (deterministic, fixed before looking at any result)."""
    return "test" if int(query["id"][1:]) % 2 == 0 else "dev"


def doc_text(doc: dict, cfg: Config) -> str:
    body = f"{doc['title']}\n{doc['text']}" if cfg.doc_with_title else doc["text"]
    return cfg.doc_prefix + body


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def rank_all(
    cfg: Config, docs: list[dict], queries: list[dict], query_cfg: Config | None = None
) -> list[list[str]]:
    """Return, for each query, all doc ids sorted by cosine similarity (best first).

    query_cfg lets queries be encoded by a different model than the documents (used in e5 on purpose).
    """
    query_cfg = query_cfg or cfg
    doc_vectors = embed_many(
        [doc_text(d, cfg) for d in docs],
        model=cfg.model,
        url=cfg.url,
        dimensions=cfg.dimensions,
    )
    query_vectors = embed_many(
        [query_cfg.query_prefix + q["text"] for q in queries],
        model=query_cfg.model,
        url=query_cfg.url,
        dimensions=query_cfg.dimensions,
    )
    docs_matrix = normalize_rows(np.array(doc_vectors))
    queries_matrix = normalize_rows(np.array(query_vectors))
    if docs_matrix.shape[1] != queries_matrix.shape[1]:
        raise ValueError(
            f"dimension mismatch: docs {docs_matrix.shape[1]} vs queries {queries_matrix.shape[1]}"
        )
    scores = queries_matrix @ docs_matrix.T
    doc_ids = [d["id"] for d in docs]
    return [[doc_ids[j] for j in np.argsort(-row)] for row in scores]


def evaluate(rankings: list[list[str]], queries: list[dict]) -> dict:
    def mean(values):
        return float(np.mean(values)) if values else float("nan")

    rr = [reciprocal_rank(r, q["expected"]) for r, q in zip(rankings, queries)]
    result = {
        "hit@1": mean(
            [hit_at_k(r, q["expected"], 1) for r, q in zip(rankings, queries)]
        ),
        "hit@3": mean(
            [hit_at_k(r, q["expected"], 3) for r, q in zip(rankings, queries)]
        ),
        "hit@5": mean(
            [hit_at_k(r, q["expected"], 5) for r, q in zip(rankings, queries)]
        ),
        "mrr": mean(rr),
        "mrr_dev": mean([x for x, q in zip(rr, queries) if split_of(q) == "dev"]),
        "mrr_test": mean([x for x, q in zip(rr, queries) if split_of(q) == "test"]),
    }
    by_kind = defaultdict(list)
    for x, q in zip(rr, queries):
        by_kind[q["kind"]].append(x)
    result["mrr_by_kind"] = {k: (mean(v), len(v)) for k, v in by_kind.items()}
    return result


HEADER = f"{'config':<28}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'MRR':>8}{'MRR dev':>9}{'MRR test':>10}"


def row(name: str, m: dict) -> str:
    return (
        f"{name:<28}{m['hit@1']:>7.2f}{m['hit@3']:>7.2f}{m['hit@5']:>7.2f}"
        f"{m['mrr']:>8.3f}{m['mrr_dev']:>9.3f}{m['mrr_test']:>10.3f}"
    )


def estimate_cloud_cost(docs: list[dict], queries: list[dict]) -> tuple[int, float]:
    tokenizer = _resolve_tokenizer("qwen3.7-plus")
    texts = [doc_text(d, CLOUD) for d in docs] + [q["text"] for q in queries]
    tokens = sum(
        len(tokenizer.encode(t)) + FIXED_OVERHEAD_TOKENS_PER_TEXT for t in texts
    )
    return tokens, tokens / 1_000_000 * CLOUD_PRICE_CNY_PER_MILLION_TOKENS


# ---------- Experiments ----------


def e1():
    print("\n=== e1: baseline, three models ===")
    docs, queries = load_corpus()
    tokens, cost = estimate_cloud_cost(docs, queries)
    print(
        f"{len(docs)} docs, {len(queries)} queries; cloud cost for one full pass ~ {tokens} tokens ~ {cost:.5f} CNY"
    )
    print(HEADER)
    results = {}
    for cfg in [CLOUD, GEMMA, NOMIC]:
        rankings = rank_all(cfg, docs, queries)
        results[cfg.name] = (rankings, evaluate(rankings, queries))
        print(row(cfg.name, results[cfg.name][1]))
    print("\nMRR by query kind (n in brackets):")
    kinds = sorted(results[CLOUD.name][1]["mrr_by_kind"])
    print(f"{'config':<28}" + "".join(f"{k:>20}" for k in kinds))
    for name, (_, m) in results.items():
        print(
            f"{name:<28}"
            + "".join(
                f"{m['mrr_by_kind'][k][0]:>14.3f} ({m['mrr_by_kind'][k][1]:>2})"
                for k in kinds
            )
        )
    print("\nTop-1 misses (dev split only, to avoid looking at the test set):")
    for name, (rankings, _) in results.items():
        misses = [
            f"{q['id']}->{r[0]}(want {q['expected']})"
            for r, q in zip(rankings, queries)
            if split_of(q) == "dev" and r[0] != q["expected"]
        ]
        print(f"  {name}: {len(misses)} misses: {', '.join(misses)}")


def e2():
    print("\n=== e2: nomic with / without instruction prefixes ===")
    docs, queries = load_corpus()
    print(HEADER)
    for cfg in [NOMIC, NOMIC_PREFIXED]:
        print(row(cfg.name, evaluate(rank_all(cfg, docs, queries), queries)))


def e3():
    print("\n=== e3: document with title vs body only (cloud) ===")
    docs, queries = load_corpus()
    print(HEADER)
    for cfg in [CLOUD, replace(CLOUD, name="cloud, body only", doc_with_title=False)]:
        print(row(cfg.name, evaluate(rank_all(cfg, docs, queries), queries)))


def e4():
    print("\n=== e4: output dimensions (cloud) ===")
    docs, queries = load_corpus()
    print(HEADER)
    for dims in [1024, 768, 512, 256]:
        cfg = replace(CLOUD, name=f"cloud dims={dims}", dimensions=dims)
        print(row(cfg.name, evaluate(rank_all(cfg, docs, queries), queries)))


def e5():
    print("\n=== e5: query and document encoded by DIFFERENT models ===")
    docs, queries = load_corpus()
    print(HEADER)
    matched = evaluate(rank_all(NOMIC, docs, queries), queries)
    print(row("nomic docs + nomic queries", matched))
    for doc_cfg, query_cfg in [(NOMIC, GEMMA), (GEMMA, NOMIC)]:
        m = evaluate(rank_all(doc_cfg, docs, queries, query_cfg=query_cfg), queries)
        print(row(f"{doc_cfg.name[6:]} docs + {query_cfg.name[6:]} q", m))
    chance = 1 / len(docs)
    print(
        f"(random guessing would give hit@1 ~ {chance:.3f}, MRR ~ {np.mean([1 / k for k in range(1, len(docs) + 1)]):.3f})"
    )
    try:
        rank_all(CLOUD, docs, queries, query_cfg=GEMMA)
    except ValueError as e:
        print(f"cloud docs + gemma queries -> ValueError: {e}")


if __name__ == "__main__":
    run_metric_tests()
    chosen = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5"]
    for name in chosen:
        globals()[name]()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §9) ===

1. hit@3 = 1.0 和 MRR = 0.5 能同时成立吗? 举一个例子。hit@k 和 MRR 各自"看不到"什么?
2. 为什么要把查询分成 dev / test? 如果你看着 test 的失败案例去改前缀、改维度, 会发生什么?
3. e1 里为什么 hit@5 几乎都是满分, 但 hit@1 和 MRR 有差距? 如果语料里没有干扰文档, 结果会怎样?
4. e5 里 gemma 和 nomic 都是 768 维, 为什么不会报错, 结果却很差? 云端(1024 维)和 gemma 混用为什么会直接报错?
   这说明"换 embedding 模型"在工程上意味着什么?
5. 只有 48 条查询时, 两个模型的 MRR 差 0.03 能下结论吗? 你会怎么补充证据?
6. 云端按 token 计费, 本地免费, 但在这台机器上本地很慢(05a 的数据)。如果要给团队做选型建议, 你还需要补哪些维度的数据?
"""
