"""
第10周 - 任务 b: Hybrid Search(混合检索)—— BM25 关键词检索 + dense 向量检索 + 融合

基于 10a 扩展: 同一份 httpx 语料(chunk 800)、同一套 56 题和 evidence 评测, dense 基线直接沿用 10a 的结果。
共用代码在 framework/hybrid.py(分词、BM25Index、dense_scores、rrf、weighted_fusion), 10c-10e 会复用。

=== 本任务完成后你需要掌握的 ===

1. BM25 的原理(不用背公式, 知道三个因素): 词在这个 chunk 里出现得越多分越高, 但会饱和(参数 k1);
   词越少见(IDF, inverse document frequency 逆文档频率)分越高; chunk 越长分越被压低(参数 b)。
   它只认"字面上一样的词", 不懂同义词, 也不懂另一种语言
2. 分词(tokenization)决定 BM25 的成败:
   - 按空格切, "httpx.Client(" 会变成一个词, 和文档里的 "httpx.Client" 对不上
   - 标识符要整体保留(HTTPX_LOG_LEVEL), 同时把 camelCase / snake_case 拆开作为额外的词(ConnectTimeout -> connect, timeout)
   - 中文要用 jieba 分词, 否则一整句是一个"词"
3. dense 和 BM25 各自擅长什么: dense 懂意思、跨语言; BM25 擅长精确匹配少见的词(错误码、参数名)
4. 两种融合(fusion)方法:
   - RRF(Reciprocal Rank Fusion 倒数排名融合): 只看名次, score = Σ 1/(k + rank), 不用管两路分数尺度不同
   - 加权分数融合(weighted fusion): 各自 min-max 归一化后加权求和, 要调权重, 而且归一化会把"只有一个强匹配"和"一片平均"拉成一样
5. 选配置只看 dev, test 只报一次

=== 本任务不需要关心的 ===

- BM25 的完整公式推导、BM25+ / BM25L 等变体
- 稀疏向量(sparse embedding, 如 SPLADE、百炼 text-embedding 的 sparse 输出): 思路是"学出来的 BM25", 本项目没有免费额度, 只了解
- 向量数据库自带的 hybrid 接口(Milvus / Qdrant / Elasticsearch 都有): 原理就是本任务手写的这些
- 用 LLM 把中文问题翻译成英文再检索 -> 10d

=== 练习 ===

Part A 分词对比: 4 种分词(whitespace / word / split / split_stem)只跑 BM25, 在 dev 上比 hit@k / MRR; 记录建索引和查询耗时
Part B BM25 vs dense: 同一批 dev 题, 按 kind / lang 分组; 列出"只有 dense 找到"和"只有 BM25 找到"的题;
       看中文题里能被 BM25 用上的英文词有几个
Part C 融合: RRF(k=60 / k=10)、加权分数(dense 权重 0.3 / 0.5 / 0.7)、按语言路由(中文题只用 dense), 只在 dev 上比
Part D test: 用 Part C 在 dev 上选出的配置(CHOSEN), 和 dense / BM25 一起在 test 上报一次
Part E 回归集: 第 8 周的中文样例语料 36 题, 看 jieba 分词下 BM25 和 RRF 的表现
Part F 标识符探针: 12 道标识符题只保留标识符本身(如 "NetworkError"), 再测一次第 5 周"向量搜不到错误码"的说法

运行: python 10b_hybrid_search.py dev   (Part A-C, 只看 dev)
      python 10b_hybrid_search.py test  (Part D-F, 选定 CHOSEN 之后再跑)
结果追加到 devenv_temp/test_results/week10/10b_hybrid_search.md

=== 实际完成情况(2026-12-10) ===

- 分词: 按空格切 hit@5 只有 0.38, 正经分词 0.62; 拆标识符、去复数在这份题上没有可测出的提升
- BM25 单独用 dev hit@5 0.62, dense 0.79; 中文题只能用上夹在里面的英文词, p07 一个都没有
- 等权 RRF 比纯 dense 差(dev hit@5 0.75); 只有 dense 占 0.7 的加权融合在 dev / test 上各多 1 道题(hit@5 0.83 / 0.83)
- 中文回归集上 BM25 和 dense 接近, RRF 把 hit@5 补到 1.00, q08 从第 8 提到第 3
- 加了 Part F 探针: 问题只写标识符, dense 也能进前 3, "向量搜不到错误码"仍没复现; 融合把 hit@1 从 0.58 提到 0.75
- 详见 docs/notes.md §2

=== 提示 ===

- dense 的向量 10a 都算过, 有磁盘缓存, 本任务基本不花 embedding 额度
- rank_bm25 的 BM25Okapi 对"出现在一半以上 chunk 里的词"给的 IDF 很小(下限是平均 IDF 的 epsilon 倍), 这类词几乎不起作用
- 融合时两路各取前 DEPTH=50 名, 名次之外的 chunk 不参与
"""

import contextlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from corpus import build_chunks, load_questions

from framework.consts import DEFAULT_EMBEDDING_MODEL
from framework.hybrid import (
    TOKENIZERS,
    BM25Index,
    dense_scores,
    rrf,
    tokenize,
    top_indices,
    weighted_fusion,
)
from framework.retrieval import evidence_rank, retrieval_metrics
from framework.retrieval import load_questions as load_regression_questions
from framework.vector_store import ChromaVectorStore

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week10"
K = 10
DEPTH = 50
KS = (1, 3, 5, 10)
CHOSEN = (
    "weighted",
    {"alpha": 0.7},
)  # dev: best hit@3 / hit@5, MRR within 0.01 of dense
BARE_IDENTIFIERS = {
    "i01": "SSL_CERT_DIR",
    "i02": "_ssl.c:1091: The handshake operation timed out",
    "i03": "PRE_MAC_LENGTH_TOO_LONG",
    "i04": "max_keepalive_connections",
    "i05": "NetworkError",
    "i06": "uds",
    "i07": "raise_app_exceptions",
    "i08": "sni_hostname",
    "i09": "MockTransport",
    "i10": "keepalive_expiry",
    "i11": "HTTPX_LOG_LEVEL",
    "i12": "NetRCAuth",
}


def fmt(m):
    return " | ".join(
        f"{m[key]:.2f}" for key in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr")
    )


def as_texts(chunks, ranking_by_id):
    return {
        qid: [chunks[i].text for i in idx[:K]] for qid, idx in ranking_by_id.items()
    }


class Retrievers:
    """Dense and BM25 scores for every (question, chunk) pair, computed once and reused by all parts."""

    def __init__(self, chunks, questions, bm25_mode="split_stem"):
        self.chunks, self.questions = chunks, questions
        texts = [c.text for c in chunks]
        self.dense = dict(
            zip(
                [q["id"] for q in questions],
                dense_scores(texts, [q["question"] for q in questions]),
            )
        )
        self.bm25_index = BM25Index(texts, bm25_mode)
        self.bm25 = {q["id"]: self.bm25_index.scores(q["question"]) for q in questions}

    def ranking(self, method, **params):
        result = {}
        for q in self.questions:
            qid, dense, bm25 = q["id"], self.dense[q["id"]], self.bm25[q["id"]]
            if method == "dense":
                result[qid] = top_indices(dense, DEPTH)
            elif method == "bm25":
                result[qid] = top_indices(bm25, DEPTH)
            elif method == "rrf":
                result[qid] = rrf(
                    [top_indices(dense, DEPTH), top_indices(bm25, DEPTH)], k=params["k"]
                )
            elif method == "weighted":
                alpha = params["alpha"]
                result[qid] = weighted_fusion([dense, bm25], [alpha, 1 - alpha], DEPTH)
            elif method == "rrf_lang":
                lists = [top_indices(dense, DEPTH)]
                if q["lang"] == "en":
                    lists.append(top_indices(bm25, DEPTH))
                result[qid] = rrf(lists, k=params["k"])
        return as_texts(self.chunks, result)


FUSIONS = {
    "rrf k=60": ("rrf", {"k": 60}),
    "rrf k=10": ("rrf", {"k": 10}),
    "weighted a=0.3": ("weighted", {"alpha": 0.3}),
    "weighted a=0.5": ("weighted", {"alpha": 0.5}),
    "weighted a=0.7": ("weighted", {"alpha": 0.7}),
    "rrf k=60, zh dense only": ("rrf_lang", {"k": 60}),
}


def table(rows, questions):
    print("| method | hit@1 | hit@3 | hit@5 | hit@10 | MRR | misses@5 |")
    print("|---|---|---|---|---|---|---|")
    for name, ranked in rows.items():
        m = retrieval_metrics(questions, ranked, ks=KS)
        print(f"| {name} | {fmt(m)} | {', '.join(m['misses@5'])} |")


def grouped(rows, questions, field):
    names = list(rows)
    print(f"\n| {field} | n | " + " | ".join(f"{n} hit@5 / MRR" for n in names) + " |")
    print("|---|---|" + "---|" * len(names))
    for value in sorted({q[field] for q in questions}):
        subset = [q for q in questions if q[field] == value and q["evidence"]]
        if not subset:
            continue
        cells = []
        for name in names:
            m = retrieval_metrics(subset, rows[name], ks=KS)
            cells.append(f"{m['hit@5']:.2f} / {m['mrr']:.2f}")
        print(f"| {value} | {len(subset)} | " + " | ".join(cells) + " |")


def part_a(chunks, dev):
    print("\n## Part A: BM25 tokenizers (dev)\n")
    texts = [c.text for c in chunks]
    rows = {}
    print("| tokenizer | vocab | build ms | query ms |")
    print("|---|---|---|---|")
    for mode in TOKENIZERS:
        start = time.perf_counter()
        index = BM25Index(texts, mode)
        build_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        scores = {q["id"]: index.scores(q["question"]) for q in dev}
        query_ms = (time.perf_counter() - start) * 1000 / len(dev)
        rows[mode] = as_texts(
            chunks, {qid: top_indices(s, K) for qid, s in scores.items()}
        )
        print(f"| {mode} | {len(index.bm25.idf)} | {build_ms:.0f} | {query_ms:.1f} |")
    print()
    table(rows, dev)
    for qid in ("i03", "i08"):
        q = next(q for q in dev if q["id"] == qid)
        print(f"\n- {qid}: {q['question']}")
        for mode in TOKENIZERS:
            print(f"  - {mode}: {tokenize(q['question'], mode)}")


def part_b(r, dev):
    print("\n## Part B: BM25 (split_stem) vs dense (dev)\n")
    rows = {"dense": r.ranking("dense"), "bm25": r.ranking("bm25")}
    table(rows, dev)
    grouped(rows, dev, "kind")
    grouped(rows, dev, "lang")
    print("\n### per question (rank of full evidence; None = not in top-10)\n")
    print("| id | lang | kind | dense | bm25 | ASCII tokens used by BM25 |")
    print("|---|---|---|---|---|---|")
    for q in dev:
        if not q["evidence"]:
            continue
        ranks = [evidence_rank(q, rows[n][q["id"]]) for n in rows]
        ascii_tokens = [t for t in tokenize(q["question"]) if t.isascii()]
        print(
            f"| {q['id']} | {q['lang']} | {q['kind']} | {ranks[0]} | {ranks[1]} | {' '.join(ascii_tokens)} |"
        )
    return rows


def part_c(r, dev, base_rows):
    print(f"\n## Part C: fusion (dev, depth {DEPTH} per retriever)\n")
    rows = dict(base_rows)
    for name, (method, params) in FUSIONS.items():
        rows[name] = r.ranking(method, **params)
    table(rows, dev)
    grouped(
        {n: rows[n] for n in ("dense", "bm25", "rrf k=60", "weighted a=0.5")},
        dev,
        "lang",
    )
    grouped(
        {n: rows[n] for n in ("dense", "bm25", "rrf k=60", "weighted a=0.5")},
        dev,
        "kind",
    )


def part_d(r, test):
    if CHOSEN is None:
        raise SystemExit("set CHOSEN from the dev results first")
    method, params = CHOSEN
    print(f"\n## Part D: test, chosen on dev = {method} {params}\n")
    rows = {
        "dense": r.ranking("dense"),
        "bm25": r.ranking("bm25"),
        "rrf k=60 (textbook default)": r.ranking("rrf", k=60),
        f"{method} {params}": r.ranking(method, **params),
    }
    table(rows, test)
    grouped(rows, test, "lang")
    grouped(rows, test, "kind")


def part_f(chunks):
    """Week 5's open question: does dense fail on a bare identifier with no natural language around it?"""
    print(
        "\n## Part F: bare identifier probe (all 12 identifier questions, query = identifier only)\n"
    )
    probe = [
        dict(q, question=BARE_IDENTIFIERS[q["id"]])
        for q in load_questions()
        if q["id"] in BARE_IDENTIFIERS
    ]
    r = Retrievers(chunks, probe)
    rows = {
        "dense": r.ranking("dense"),
        "bm25": r.ranking("bm25"),
        "rrf k=60": r.ranking("rrf", k=60),
        f"{CHOSEN[0]} {CHOSEN[1]}": r.ranking(CHOSEN[0], **CHOSEN[1]),
    }
    table(rows, probe)
    print("\n| id | query | " + " | ".join(rows) + " |")
    print("|---|---|" + "---|" * len(rows))
    for q in probe:
        ranks = [str(evidence_rank(q, rows[n][q["id"]])) for n in rows]
        print(f"| {q['id']} | `{q['question']}` | " + " | ".join(ranks) + " |")


def part_e():
    print("\n## Part E: regression set (week 8 Chinese sample docs, 36 questions)\n")
    store = ChromaVectorStore("sample_docs")
    texts = store.collection.get(include=["documents"])["documents"]
    hard = json.loads(
        (ROOT / "src" / "week08_naive_rag" / "data" / "hard_questions.json").read_text(
            encoding="utf-8"
        )
    )
    questions = load_regression_questions() + hard["questions"]
    dense = dense_scores(texts, [q["question"] for q in questions])
    index = BM25Index(texts)
    rows = {"dense": {}, "bm25": {}, "rrf k=60": {}}
    for q, d in zip(questions, dense):
        b = index.scores(q["question"])
        for name, idx in (
            ("dense", top_indices(d, K)),
            ("bm25", top_indices(b, K)),
            ("rrf k=60", rrf([top_indices(d, DEPTH), top_indices(b, DEPTH)])),
        ):
            rows[name][q["id"]] = [texts[i] for i in idx[:K]]
    print(f"- {len(texts)} chunks, {len(questions)} questions\n")
    table(rows, questions)
    for qid in ("q08", "h01", "h03"):
        q = next(q for q in questions if q["id"] == qid)
        ranks = {n: evidence_rank(q, rows[n][qid]) for n in rows}
        print(f"- {qid}: {ranks}; tokens: {tokenize(q['question'])}")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    questions = load_questions()
    chunks = build_chunks()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "10b_hybrid_search.md"
    r = Retrievers(chunks, questions)
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(
            f"\n\n# RUN ({split}): {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}"
        )
        print(
            f"- dense: {DEFAULT_EMBEDDING_MODEL}; chunks: {len(chunks)}; BM25: rank_bm25 BM25Okapi"
        )
        if split == "dev":
            dev = load_questions("dev")
            part_a(chunks, dev)
            part_c(r, dev, part_b(r, dev))
        else:
            part_d(r, load_questions("test"))
            part_e()
            part_f(chunks)
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. BM25 为什么搜不到中文问题对应的英文文档? dense 为什么可以?
2. 把 "httpx.ProxyError" 按空格切和按 split 方式切, 分别会得到什么词? 哪种能和文档对上, 为什么?
3. RRF 只用名次不用分数, 好处是什么? 它丢掉了什么信息?
4. 加权分数融合里, 为什么要先归一化? 归一化后还剩什么问题?
5. 如果在 test 上看了结果再回头改 CHOSEN, 报出来的数字为什么不可信?
"""
