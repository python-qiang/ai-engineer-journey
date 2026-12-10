"""
第10周 - 任务 c: Reranking(重排序)—— 先粗排召回 20 个, 再用专门的模型精排

基于 10b 扩展: 候选来自 10b 的 dense 和加权融合(α=0.7, framework/hybrid.py); 重排用百炼 qwen3-vl-rerank(framework/rerank.py)。

=== 本任务完成后你需要掌握的 ===

1. Bi-Encoder(双塔: 问题和文档各自编码成向量, 再算 cosine)vs Cross-Encoder(交叉编码: 问题和文档拼在一起送进模型, 直接输出相关性分数):
   - Bi-Encoder 文档向量可以提前算好, 查询时只算一次问题向量, 快, 适合从几十万个 chunk 里粗排(召回)
   - Cross-Encoder 每个 (问题, 文档) 对都要跑一次模型, 慢, 但能看到两边的词怎么对应, 适合对前 20-50 名精排
   - 所以是两段式: 召回(recall)保证"答案在候选里", 重排(rerank)保证"答案排在前面"
2. 候选深度(depth)怎么定: 先看召回率在第几名饱和; 召回不到的, rerank 也救不回来
3. rerank 分数的含义: 只能在同一个模型、同一个 instruct 内部比大小; 无关文档也可能有 0.4-0.5, 不是概率
4. instruct(任务指令): 百炼 rerank 支持用英文指令说明排序目标, 要测才知道有没有用
5. LLM 当 reranker(listwise 列表式: 把所有候选一次给大模型, 让它输出排好的编号): 成本、延迟、失败方式和专用 reranker 对比
6. 用 rerank 分数判断"资料里有没有答案"(为 10e 的拒答做准备): 能分开多少, 在 dev 上定阈值, 在 test 上验证

=== 本任务不需要关心的 ===

- 本地部署 BGE-Reranker / Jina-Reranker: 原理和 qwen3-vl-rerank 一样(Cross-Encoder), Ollama 没有 rerank 接口, 本项目只用 API
- ColBERT / late interaction(后期交互: 文档的每个 token 各存一个向量, 查询时逐 token 匹配): 介于双塔和交叉编码之间, 只了解
- rerank 模型怎么训练

=== 练习 ===

Part A 候选深度: dense 和 α=0.7 的召回率在 top-5 / 10 / 20 / 30 / 50 处的变化, 定下送进 rerank 的深度(dev)
Part B 重排: 对 dense top-20 和 α=0.7 top-20 的并集打分(每个 (问题, chunk) 只打一次分, 有缓存), 比较
       "dense -> rerank" / "α=0.7 -> rerank", 以及只重排前 10 的效果; 按 kind / lang 分组; 记录调用延迟和 token(dev)
Part C instruct: 默认指令 vs 针对 httpx 文档写的指令(dev)
Part D LLM listwise rerank: qwen4-max(关思考)把 α=0.7 的前 20 个候选排序, 和 qwen3-vl-rerank 比效果、token、延迟、无效输出(dev)
Part E test: 用 dev 上选出的 CHOSEN, 在 test 上报一次
Part F 有没有答案: top-1 rerank 分数 vs top-1 cosine 分数, 能不能把 8 道 unanswerable 题和可回答的题分开; dev 定阈值, test 验证
Part G 回归集: 第 8 周的中文语料, dense top-10 -> rerank, 重点看 q08

运行: python 10c_rerank.py dev    (Part A-D、F 的 dev 部分)
      python 10c_rerank.py test   (Part E、F 的 test 部分、G; 先定好 CHOSEN 和 THRESHOLD)
结果追加到 devenv_temp/test_results/week10/10c_rerank.md

=== 实际完成情况(2026-12-10) ===

- 召回在 top-20 饱和(dev 0.96 / test 1.00), 深度定 20
- dense top-20 -> rerank: dev hit@5 0.79 -> 0.96, test 0.79 -> 1.00, MRR 0.63 -> 0.78; 中文题提升最大
- rerank 之后候选来自 dense 还是 α=0.7 没有差别, BM25 那一路可以去掉; 自定义 instruct 没有更好
- qwen4-max listwise 效果接近(dev MRR 0.76 vs 0.74), 但延迟翻倍, 24 次里 5 次输出缺编号或重复编号
- top-1 rerank 分数区分"有没有答案"比 cosine 好(test AUC 0.91 vs 0.86), 但分不干净, 阈值 0.80 在 test 上误伤 3/24
- 回归集 q08 第 8 -> 第 2
- 第一次跑 dev 时误对 test 题也打了分, 多花了约一倍的 rerank 额度, 已修。详见 docs/notes.md §3

=== 提示 ===

- qwen3-vl-rerank 是逐对打分的: 同一个 chunk 换一批同伴, 分数不变(开课前探测过), 所以缓存 key 是 (instruct, 问题, chunk)
- token 消耗 ≈ 每对 (问题 + chunk + 固定开销) 约 215 token(dev 实测), 22 个候选约 4.9K token / 题; 开跑前用 ensure_quota 检查
- LLM 的输出存在 10c_llm_rerank.json, 重跑不再花钱
"""

import contextlib
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from corpus import build_chunks, load_questions

from framework import rerank as rerank_module
from framework.chat import stream_chat
from framework.free_models import ensure_quota
from framework.hybrid import BM25Index, dense_scores, top_indices, weighted_fusion
from framework.rerank import RERANK_MODEL, rerank_scores
from framework.retrieval import evidence_rank, retrieval_metrics
from framework.retrieval import load_questions as load_regression_questions
from framework.vector_store import ChromaVectorStore

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week10"
LLM_CACHE = RESULTS_DIR / "10c_llm_rerank.json"
LLM_MODEL = "qwen4-max"
DEPTH = 20
K = 10
KS = (1, 3, 5, 10)
ALPHA = 0.7  # chosen in 10b
HTTPX_INSTRUCT = (
    "Given a question about the httpx Python HTTP client, possibly written in Chinese, "
    "retrieve the documentation passages that answer the question."
)
CHOSEN = (
    "dense",
    None,
)  # dev: dense top-20 -> rerank (default instruct) is best; BM25 adds nothing after rerank
THRESHOLD = 0.80  # dev: catches 1/4 unanswerable, wrongly flags 2/24 answerable; no clean cut exists

LLM_SYSTEM = (
    '你是检索结果排序器。根据用户的问题, 把候选段落按"能否回答这个问题"从最相关到最不相关排序。'
    '只输出 JSON: {"ranking": [段落编号, ...]}, 必须包含全部编号, 每个编号出现一次。'
)


def fmt(m):
    return " | ".join(
        f"{m[key]:.2f}" for key in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr")
    )


def table(rows, questions):
    print("| method | hit@1 | hit@3 | hit@5 | hit@10 | MRR | misses@5 |")
    print("|---|---|---|---|---|---|---|")
    for name, ranked in rows.items():
        m = retrieval_metrics(questions, ranked, ks=KS)
        print(f"| {name} | {fmt(m)} | {', '.join(m['misses@5'])} |")


def grouped(rows, questions, field):
    names = list(rows)
    print(f"\n| {field} | n | " + " | ".join(f"{n} hit@1 / MRR" for n in names) + " |")
    print("|---|---|" + "---|" * len(names))
    for value in sorted({q[field] for q in questions}):
        subset = [q for q in questions if q[field] == value and q["evidence"]]
        if subset:
            cells = []
            for n in names:
                m = retrieval_metrics(subset, rows[n], ks=KS)
                cells.append(f"{m['hit@1']:.2f} / {m['mrr']:.2f}")
            print(f"| {value} | {len(subset)} | " + " | ".join(cells) + " |")


class Candidates:
    """First-stage rankings (dense, alpha=0.7) and rerank scores for the union of their top-DEPTH."""

    def __init__(self, chunks, questions):
        self.chunks, self.questions = chunks, questions
        self.texts = [c.text for c in chunks]
        dense = dense_scores(self.texts, [q["question"] for q in questions])
        bm25 = BM25Index(self.texts)
        self.first = {"dense": {}, "hybrid": {}}
        for q, d in zip(questions, dense):
            b = bm25.scores(q["question"])
            self.first["dense"][q["id"]] = top_indices(d, 50)
            self.first["hybrid"][q["id"]] = weighted_fusion(
                [d, b], [ALPHA, 1 - ALPHA], 50
            )[:50]
        self.top_cosine = {q["id"]: float(d.max()) for q, d in zip(questions, dense)}
        self.latencies = []

    def pool(self, qid, depth=DEPTH):
        return list(
            dict.fromkeys(
                self.first["dense"][qid][:depth] + self.first["hybrid"][qid][:depth]
            )
        )

    def scores(self, q, instruct=None):
        pool = self.pool(q["id"])
        calls = rerank_module.usage_tokens["calls"]
        start = time.perf_counter()
        values = rerank_scores(q["question"], [self.texts[i] for i in pool], instruct)
        if rerank_module.usage_tokens["calls"] > calls:
            self.latencies.append((time.perf_counter() - start, len(pool)))
        return dict(zip(pool, values))

    def texts_of(self, ranking):
        return [self.texts[i] for i in ranking[:K]]

    def first_stage(self, source, depth=50):
        return {
            q["id"]: self.texts_of(self.first[source][q["id"]][:depth])
            for q in self.questions
        }

    def reranked(self, source, depth=DEPTH, instruct=None):
        result = {}
        for q in self.questions:
            scores = self.scores(q, instruct)
            cands = self.first[source][q["id"]][:depth]
            result[q["id"]] = self.texts_of(sorted(cands, key=lambda i: -scores[i]))
        return result

    def top_rerank(self, q, source="hybrid", instruct=None):
        scores = self.scores(q, instruct)
        return max(scores[i] for i in self.first[source][q["id"]][:DEPTH])


def part_a(c, dev):
    print("\n## Part A: candidate depth (dev, first stage only)\n")
    print("| source | hit@5 | hit@10 | hit@20 | hit@30 | hit@50 |")
    print("|---|---|---|---|---|---|")
    for source in ("dense", "hybrid"):
        m = retrieval_metrics(dev, c.first_stage(source), ks=(5, 10))
        deep = {}
        for depth in (20, 30, 50):
            ranked = {
                q["id"]: [c.texts[i] for i in c.first[source][q["id"]][:depth]]
                for q in dev
            }
            deep[depth] = retrieval_metrics(dev, ranked, ks=(depth,))[f"hit@{depth}"]
        print(
            f"| {source} | {m['hit@5']:.2f} | {m['hit@10']:.2f} | {deep[20]:.2f} | {deep[30]:.2f} | {deep[50]:.2f} |"
        )
    sizes = [len(c.pool(q["id"])) for q in dev]
    print(
        f"\n- rerank pool = union of both top-{DEPTH}: mean {np.mean(sizes):.1f} chunks"
    )


def part_b(c, dev):
    print(f"\n## Part B: rerank with {RERANK_MODEL} (dev)\n")
    before = dict(rerank_module.usage_tokens)
    rows = {
        "dense": c.first_stage("dense"),
        "hybrid a=0.7": c.first_stage("hybrid"),
        "dense top-10 -> rerank": c.reranked("dense", depth=10),
        "dense top-20 -> rerank": c.reranked("dense"),
        "hybrid top-10 -> rerank": c.reranked("hybrid", depth=10),
        "hybrid top-20 -> rerank": c.reranked("hybrid"),
    }
    table(rows, dev)
    keep = (
        "dense",
        "hybrid a=0.7",
        "dense top-20 -> rerank",
        "hybrid top-20 -> rerank",
    )
    grouped({n: rows[n] for n in keep}, dev, "kind")
    grouped({n: rows[n] for n in keep}, dev, "lang")
    print("\n### per question (rank of full evidence; None = not in top-10)\n")
    print("| id | lang | kind | hybrid | hybrid -> rerank |")
    print("|---|---|---|---|---|")
    for q in dev:
        if q["evidence"]:
            a = evidence_rank(q, rows["hybrid a=0.7"][q["id"]])
            b = evidence_rank(q, rows["hybrid top-20 -> rerank"][q["id"]])
            print(f"| {q['id']} | {q['lang']} | {q['kind']} | {a} | {b} |")
    spent = rerank_module.usage_tokens["total"] - before["total"]
    calls = rerank_module.usage_tokens["calls"] - before["calls"]
    print(f"\n- this run: {calls} rerank calls, {spent} tokens (0 = all cached)")
    if c.latencies:
        secs = [s for s, _ in c.latencies]
        docs = [n for _, n in c.latencies]
        print(
            f"- latency per call: median {np.median(secs):.2f}s, max {max(secs):.2f}s, "
            f"mean {np.mean(docs):.1f} docs per call"
        )
    return rows


def part_c(c, dev, rows):
    print("\n## Part C: instruct (dev, hybrid top-20 -> rerank)\n")
    print(f"- custom instruct: `{HTTPX_INSTRUCT}`\n")
    c.latencies.clear()
    variants = {
        "default instruct": rows["hybrid top-20 -> rerank"],
        "httpx instruct": c.reranked("hybrid", instruct=HTTPX_INSTRUCT),
    }
    table(variants, dev)
    grouped(variants, dev, "lang")


def llm_rank(question, passages):
    numbered = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    messages = [
        {"role": "system", "content": LLM_SYSTEM},
        {"role": "user", "content": f"问题: {question}\n\n候选段落:\n\n{numbered}"},
    ]
    start = time.perf_counter()
    content, usage, _ = stream_chat(
        messages,
        model=LLM_MODEL,
        print_content=False,
        response_format={"type": "json_object"},
    )
    return {
        "raw": content,
        "usage": usage,
        "seconds": round(time.perf_counter() - start, 2),
    }


def parse_ranking(raw, n):
    """Valid 1-based ids in order; ids the model left out are appended in first-stage order."""
    try:
        ids = json.loads(raw)["ranking"]
    except (json.JSONDecodeError, KeyError, TypeError):
        ids = [int(x) for x in re.findall(r"\d+", raw)]
    seen = []
    for i in ids:
        if isinstance(i, int) and 1 <= i <= n and i - 1 not in seen:
            seen.append(i - 1)
    complete = len(seen) == n
    return seen + [i for i in range(n) if i not in seen], complete


def part_d(c, dev):
    print(
        f"\n## Part D: LLM listwise rerank ({LLM_MODEL}, thinking off, hybrid top-20, dev)\n"
    )
    cache = (
        json.loads(LLM_CACHE.read_text(encoding="utf-8")) if LLM_CACHE.exists() else {}
    )
    ranked, incomplete = {}, []
    for q in dev:
        cands = c.first["hybrid"][q["id"]][:DEPTH]
        if q["id"] not in cache:
            cache[q["id"]] = llm_rank(q["question"], [c.texts[i] for i in cands])
            cache[q["id"]]["model"] = LLM_MODEL
            LLM_CACHE.write_text(
                json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        order, complete = parse_ranking(cache[q["id"]]["raw"], len(cands))
        if not complete:
            incomplete.append(q["id"])
        ranked[q["id"]] = c.texts_of([cands[i] for i in order])
    rows = {
        "hybrid a=0.7": c.first_stage("hybrid"),
        "hybrid top-20 -> qwen3-vl-rerank": c.reranked("hybrid"),
        f"hybrid top-20 -> {LLM_MODEL} listwise": ranked,
    }
    table(rows, dev)
    grouped(rows, dev, "lang")
    entries = [cache[q["id"]] for q in dev]
    prompt = [e["usage"]["prompt_tokens"] for e in entries if e.get("usage")]
    completion = [e["usage"]["completion_tokens"] for e in entries if e.get("usage")]
    secs = [e["seconds"] for e in entries]
    print(
        f"\n- LLM: {len(entries)} calls, prompt tokens mean {np.mean(prompt):.0f}, completion mean {np.mean(completion):.0f}, "
        f"latency median {np.median(secs):.1f}s / max {max(secs):.1f}s"
    )
    print(
        f"- outputs missing ids or with duplicates (filled in first-stage order): {incomplete or 'none'}"
    )
    unchanged = sum(
        parse_ranking(cache[q["id"]]["raw"], DEPTH)[0][:5] == list(range(5))
        for q in dev
    )
    print(
        f"- LLM kept the first-stage top-5 order unchanged on {unchanged}/{len(dev)} questions"
    )


def part_f(c, questions, threshold=None):
    print("\n## Part F: can the top-1 score tell answerable from unanswerable?\n")
    print("| id | kind | top-1 cosine | top-1 rerank |")
    print("|---|---|---|---|")
    rows = []
    for q in questions:
        rows.append((q, c.top_cosine[q["id"]], c.top_rerank(q)))
    for q, cos, rr in sorted(rows, key=lambda r: -r[2]):
        mark = " **(unanswerable)**" if not q["evidence"] else ""
        print(f"| {q['id']}{mark} | {q['kind']} | {cos:.3f} | {rr:.3f} |")
    answerable = [r for r in rows if r[0]["evidence"]]
    unanswerable = [r for r in rows if not r[0]["evidence"]]
    for name, col in (("cosine", 1), ("rerank", 2)):
        lo = min(r[col] for r in answerable)
        hi = max(r[col] for r in unanswerable)
        pairs = [
            (a[col] > u[col]) + 0.5 * (a[col] == u[col])
            for a in answerable
            for u in unanswerable
        ]
        print(
            f"\n- {name}: lowest answerable {lo:.3f}, highest unanswerable {hi:.3f}, "
            f"AUC {np.mean(pairs):.2f} (1.0 = a threshold separates them perfectly)"
        )
    if threshold is not None:
        flagged = [r[0]["id"] for r in rows if r[2] < threshold]
        wrong = [
            i for i in flagged if next(q for q in questions if q["id"] == i)["evidence"]
        ]
        caught = [i for i in flagged if i not in wrong]
        print(
            f"\n- threshold {threshold}: flagged {flagged}; unanswerable caught {len(caught)}/{len(unanswerable)}, "
            f"answerable wrongly flagged {len(wrong)}/{len(answerable)} {wrong}"
        )


def part_e(c, test):
    if CHOSEN is None:
        raise SystemExit("set CHOSEN and THRESHOLD from the dev results first")
    source, instruct = CHOSEN
    print(
        f"\n## Part E: test, chosen on dev = {source} top-{DEPTH} -> rerank, instruct={instruct is not None}\n"
    )
    rows = {
        "dense": c.first_stage("dense"),
        "hybrid a=0.7": c.first_stage("hybrid"),
        "chosen": c.reranked(source, instruct=instruct),
    }
    table(rows, test)
    grouped(rows, test, "kind")
    grouped(rows, test, "lang")


def part_g():
    print(
        "\n## Part G: regression set (week 8 Chinese sample docs, dense top-10 -> rerank)\n"
    )
    store = ChromaVectorStore("sample_docs")
    texts = store.collection.get(include=["documents"])["documents"]
    hard = json.loads(
        (ROOT / "src" / "week08_naive_rag" / "data" / "hard_questions.json").read_text(
            encoding="utf-8"
        )
    )
    questions = load_regression_questions() + hard["questions"]
    dense = dense_scores(texts, [q["question"] for q in questions])
    rows = {"dense": {}, "dense top-10 -> rerank": {}}
    for q, d in zip(questions, dense):
        cands = top_indices(d, K)
        scores = rerank_scores(q["question"], [texts[i] for i in cands])
        rows["dense"][q["id"]] = [texts[i] for i in cands]
        rows["dense top-10 -> rerank"][q["id"]] = [
            texts[i] for _, i in sorted(zip(scores, cands), key=lambda p: -p[0])
        ]
    table(rows, questions)
    for qid in ("q08", "h01", "h03"):
        q = next(q for q in questions if q["id"] == qid)
        print(
            f"- {qid}: {{{', '.join(f'{n}: {evidence_rank(q, rows[n][qid])}' for n in rows)}}}"
        )


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    questions = load_questions()
    chunks = build_chunks()
    subset = [q for q in questions if q["split"] == split]
    c = Candidates(chunks, subset)
    # measured on the dev run: about 215 tokens per (question, chunk) pair; cached pairs cost nothing
    pool_tokens = sum(len(c.pool(q["id"])) for q in subset) * 220
    if split == "dev":
        ensure_quota(
            {RERANK_MODEL: pool_tokens * 2, LLM_MODEL: len(subset) * 3500}, margin=1.3
        )
    else:
        ensure_quota({RERANK_MODEL: pool_tokens + 36 * 10 * 250}, margin=1.3)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "10c_rerank.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(
            f"\n\n# RUN ({split}): {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}"
        )
        print(
            f"- rerank: {RERANK_MODEL}; first stage: dense + hybrid a={ALPHA}; depth {DEPTH}"
        )
        if split == "dev":
            dev_answerable = [q for q in subset if q["evidence"]]
            part_a(c, dev_answerable)
            rows = part_b(c, dev_answerable)
            part_c(c, dev_answerable, rows)
            part_d(c, dev_answerable)
            part_f(c, subset)
        else:
            part_e(c, [q for q in subset if q["evidence"]])
            part_f(c, subset, THRESHOLD)
            part_g()
        print(f"\n- rerank usage this run: {rerank_module.usage_tokens}")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. Bi-Encoder 和 Cross-Encoder 各是怎么算相关性的? 为什么不直接用 Cross-Encoder 对全部 428 个 chunk 打分?
2. 送进 rerank 的候选深度为什么定在 20? 如果召回阶段 top-20 里根本没有证据, rerank 能帮上忙吗?
3. rerank 给一个无关文档打了 0.47 分, 能说它"有 47% 的可能相关"吗? 为什么?
4. 专用 reranker 和让 LLM 排序, 在成本、延迟、失败方式上各有什么不同?
5. 用 top-1 分数判断"资料里没有答案", 阈值为什么要在 dev 上定、在 test 上验证? 判错的两种情况, 哪种在 RAG 里代价更大?
"""
