"""
第10周 - 任务 e: 完整 Advanced RAG Pipeline(LCEL)+ 端到端评估 + 延迟 + 缓存

基于 10c / 10d 扩展: 流水线 = dense top-20 -> qwen3-vl-rerank -> top-5 -> qwen4-max 生成(10d 结论: 不加改写);
用第 9 周 03a 的 LCEL 写法串起来; 生成 prompt 延续第 8 周 framework/rag.py 的 strict 版。
10a-10d 只测检索, 本任务第一次测"答案对不对"。

=== 本任务完成后你需要掌握的 ===

1. 端到端评估要拆开看(参考企业 RAG 全链路的评估维度):
   - answer correctness(答案正确性): 关键事实对不对
   - refusal(拒答): 资料里没有答案时, 能不能说"没有找到", 而不是编一个
   - citation accuracy(引用准确率): 标出的 [编号] 是不是真的包含证据
   - 错了的题要归因: 证据没进前 5(检索的错)还是进了前 5 却答错(生成的错)
2. data contamination(数据污染)怎么处理(notes §0):
   - closed-book(闭卷)基线: 不给资料直接问, 标出模型本来就会的题; RAG 的价值要在"模型不会的题"上看
   - counterfactual(反事实)语料: 把文档里的几个默认值改掉(5 秒 -> 7 秒等), 看模型跟着资料走还是跟着记忆走(faithfulness 忠实度)
3. LLM-as-Judge(用 LLM 当评委): 用另一家的模型(kimi)判对错, 避免"自己给自己打分"; 同时和关键词匹配对照, 看评委靠不靠谱
4. 延迟拆解: embedding / 向量检索 / rerank / LLM 首 token(TTFT)/ LLM 总时间, 知道钱和时间花在哪
5. 缓存: 精确匹配缓存(同一个问题直接返回); semantic cache(语义缓存: 相似问题复用答案)的风险 —— 问题很像, 答案可能不同

=== 本任务不需要关心的 ===

- 完整的评估框架(Ragas 等)和 Prompt 自动优化 -> 第 16 周
- 流式输出到前端、并发和限流 -> 第 17-18 周
- 权限过滤、间接提示注入防护 -> 第 12 / 15 周

=== 练习 ===

Part A closed-book: qwen4-max 不看资料回答全部 56 题
Part B A/B: naive(dense top-5)vs advanced(dense top-20 -> rerank -> top-5), 全部 56 题; 指标按 dev / test 分开报
       (本任务没有在 dev 上调 prompt, 两个 split 都是"只跑一次"); 按"闭卷会不会"分组; 错题归因; 引用准确率
Part C 评委对照: kimi 判分 vs 关键词匹配, 不一致的题逐条列出
Part D counterfactual: 改了 4 个默认值的语料, 5 道题, 看答案跟资料还是跟记忆
Part E 延迟与缓存: 4 个没缓存过的新问题测各阶段耗时; 同一问题第二次走精确缓存; 算几对"看着像、答案不同"的问题的 cosine, 说明语义缓存的风险

运行: python 10e_pipeline.py
结果追加到 devenv_temp/test_results/week10/10e_pipeline.md; 模型回答和评委结果存在同目录的 10e_answers.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 闭卷: qwen4-max 不看资料就答对 33/48 道可回答题, 数据污染确实存在; 8 道"资料里没有"的题只有 1 道说了不确定
- advanced 46/48(dev 22/24, test 24/24), naive 41/48; 闭卷答不出的 15 道里 advanced 答对 14 道、naive 12 道
- 冲突题 advanced 4/4(naive 1/4、闭卷 1/4); 8 道无答案题两种 RAG 都 8/8 拒答; advanced 引用 48/48 都指向含证据的段落
- naive 在多跳题上比闭卷还差(5/8 vs 6/8): prompt 不让用记忆, 检索缺一跳就只答一半
- 剩下两个错: m06 是检索没召回(模型如实说"资料里没写什么版本删除"), p07 是生成编了一段错误的示例代码
- 反事实语料: 4 处改动里 4 道题答案都跟着资料走; p01 因为另外两段还写着 5 秒, 模型指出了"5 秒 vs 7 秒"的不一致
- 评委和关键词匹配 109/112 一致; 一轮查询约 10-13 s, 其中 embedding 约 4.5 s 是本地 JSON 缓存的写盘开销
- 相似问题的 cosine 0.906-0.913 而答案不同, 语义缓存会给错答案
- 详见 docs/notes.md §5

=== 提示 ===

- 关键词匹配用题目里的 answer 字段(如 ["PoolTimeout", "max_connections"]), 忽略大小写和空格; "5" 这种短答案会误命中, 所以要有评委
- rerank 分数在 10c 都缓存过, 本任务主要花的是生成(qwen4-max)和评委(kimi-k3.1-pro, 关思考)的额度
- Part E 的 "embed s" 包含把 70 MB 的 embedding 缓存文件整个重写一遍的时间; 只调接口约 1.4-1.8 s(notes §5.6 单独测过)
"""

import contextlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from corpus import build_chunks, load_questions
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from framework import rerank as rerank_module
from framework.chat import stream_chat
from framework.embeddings import embed_many
from framework.free_models import ensure_quota
from framework.hybrid import top_indices
from framework.lc import chat_model
from framework.rag import NOT_FOUND
from framework.rerank import RERANK_MODEL, rerank_scores
from framework.retrieval import _compact, evidence_rank

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week10"
STORE_PATH = RESULTS_DIR / "10e_answers.json"
GEN_MODEL = "qwen4-max"
JUDGE_MODEL = "kimi-k3.1-pro"
TOP_K = 5
DEPTH = 20

SYSTEM = (
    "你是 httpx(Python HTTP 客户端库)的文档助手, 只能依据<资料>回答<问题>。\n"
    "规则:\n"
    "1. 只使用资料中明确写出的信息, 不要用你自己记得的知识补充; 资料和你的记忆不一致时, 以资料为准。\n"
    f"2. 资料中没有答案时, 只输出「{NOT_FOUND}」这一句(英文问题也输出这句中文)。\n"
    "3. 每个关键结论后用 [编号] 标注来源, 编号对应资料前面的序号。\n"
    "4. 如果资料之间说法不一致(例如不同版本的说明), 要指出不一致, 并说明哪个是较新版本的说法。\n"
    "5. 用问题的语言回答, 简洁, 先给结论; 代码标识符保持原样。"
)
HUMAN = "<资料>\n{context}\n</资料>\n\n<问题>{question}</问题>"
CLOSED_BOOK_SYSTEM = (
    "回答关于 httpx(Python HTTP 客户端库)的问题。用问题的语言回答, 简洁, 先给结论。"
    "不确定时直接说「不确定」, 不要编造。"
)
JUDGE_SYSTEM = (
    "你是 RAG 系统的评委。根据<参考>判断<回答>, 只输出 JSON:\n"
    '{"correct": true/false, "refused": true/false, "conflict_noted": true/false, "reason": "一句话"}\n'
    "- correct: 回答包含参考里的全部关键事实, 且没有和参考矛盾的说法。"
    '如果参考写着"资料里没有答案", 那么只有回答明确表示没有找到 / 不知道 / 不确定时才算 correct\n'
    "- refused: 回答表示资料里没有、不知道或不确定, 没有给出实质答案\n"
    "- conflict_noted: 回答明确指出不同资料或不同版本的说法不一致\n"
    "只依据<参考>判断, 不要用你自己的知识。"
)

# Counterfactual edits: (original text, edited text, the value a faithful answer must give)
COUNTERFACTUAL = [
    ("after 5 seconds of", "after 7 seconds of", "7"),
    ("(Defaults 20)", "(Defaults 30)", "30"),
    ("(Default 100)", "(Default 150)", "150"),
    (
        "seconds, or `None` for no limits. (Default 5)",
        "seconds, or `None` for no limits. (Default 8)",
        "8",
    ),
]
COUNTERFACTUAL_QUESTIONS = {
    "p01": "7",
    "c02": "7",
    "i04": "30",
    "m01": "150",
    "i10": "8",
}
ORIGINAL_VALUES = {"p01": "5", "c02": "5", "i04": "20", "m01": "100", "i10": "5"}

LIVE_QUESTIONS = [
    "httpx 发请求的时候默认几秒没反应就报超时?",
    "How do I send a file upload with httpx as multipart form data?",
    "httpx 怎么设置请求的 cookies?",
    "Can httpx stream a response body line by line?",
]
SIMILAR_PAIRS = [
    ("max_connections 默认是多少?", "max_keepalive_connections 默认是多少?"),
    ("httpx 支持 HTTP/2 吗?", "httpx 支持 HTTP/3 吗?"),
    ("connect 超时默认多少秒?", "keepalive_expiry 默认多少秒?"),
    ("verify 参数还能传证书路径字符串吗?", "cert 参数还能传证书路径字符串吗?"),
]


class Index:
    """Dense index over a chunk list + the 10c rerank stage."""

    def __init__(self, texts):
        self.texts = texts
        matrix = np.array(embed_many(texts))
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self.timings = []

    def _embed(self, question):
        vector = np.array(embed_many([question])[0])
        return vector / np.linalg.norm(vector)

    def naive(self, question):
        return top_indices(self.matrix @ self._embed(question), TOP_K)

    def advanced(self, question):
        t0 = time.perf_counter()
        vector = self._embed(question)
        t1 = time.perf_counter()
        cands = top_indices(self.matrix @ vector, DEPTH)
        t2 = time.perf_counter()
        scores = rerank_scores(question, [self.texts[i] for i in cands])
        t3 = time.perf_counter()
        self.timings.append({"embed": t1 - t0, "search": t2 - t1, "rerank": t3 - t2})
        return [i for _, i in sorted(zip(scores, cands), key=lambda p: -p[0])][:TOP_K]


def format_context(texts, indices):
    return "\n\n".join(f"[{n + 1}] {texts[i]}" for n, i in enumerate(indices))


def build_chain(index, retrieve, llm):
    """question -> {question, chunks, context, message}; the LCEL counterpart of framework.rag.rag_query."""
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
    return (
        RunnableLambda(
            lambda question: {"question": question, "chunks": retrieve(question)}
        )
        | RunnablePassthrough.assign(
            context=lambda x: format_context(index.texts, x["chunks"])
        )
        | RunnablePassthrough.assign(message=prompt | llm)
    )


class ExactCache:
    """Exact-match answer cache keyed by the normalised question (whitespace and case ignored)."""

    def __init__(self, chain):
        self.chain, self.store = chain, {}

    def invoke(self, question):
        key = re.sub(r"\s+", "", question).lower()
        if key not in self.store:
            self.store[key] = self.chain.invoke(question)
        return self.store[key]


def load_store():
    return (
        json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if STORE_PATH.exists()
        else {}
    )


def save_store(store):
    STORE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def run_config(store, name, questions, index, retrieve):
    """Generate answers for questions not yet in the store (batched through LCEL); returns {qid: record}."""
    todo = [q for q in questions if f"{name}:{q['id']}" not in store]
    if todo:
        chain = build_chain(index, retrieve, chat_model(GEN_MODEL))
        start = time.perf_counter()
        outputs = chain.batch(
            [q["question"] for q in todo], config={"max_concurrency": 4}
        )
        elapsed = time.perf_counter() - start
        for q, out in zip(todo, outputs):
            store[f"{name}:{q['id']}"] = {
                "model": GEN_MODEL,
                "answer": out["message"].content,
                "chunks": out["chunks"],
                "usage": out["message"].usage_metadata,
                "batch_seconds_per_question": round(elapsed / len(todo), 2),
            }
        save_store(store)
    return {q["id"]: store[f"{name}:{q['id']}"] for q in questions}


def closed_book(store, questions):
    for q in questions:
        key = f"closed:{q['id']}"
        if key not in store:
            content, usage, _ = stream_chat(
                [
                    {"role": "system", "content": CLOSED_BOOK_SYSTEM},
                    {"role": "user", "content": q["question"]},
                ],
                model=GEN_MODEL,
                print_content=False,
            )
            store[key] = {"model": GEN_MODEL, "answer": content, "usage": usage}
            save_store(store)
    return {q["id"]: store[f"closed:{q['id']}"] for q in questions}


def reference(q, values=None):
    if not q["evidence"]:
        return "资料里没有答案(正确的回答应该表示没有找到 / 不知道)。"
    facts = values or q["answer"]
    evidence = " / ".join(" ... ".join(g) for g in q["evidence"])
    text = f"关键事实: {facts}\n原文证据: {evidence}"
    if q.get("expect") == "flag_conflict":
        text += "\n这道题的资料之间存在版本差异, 好的回答应该指出。"
    return text


def judge(store, tag, q, answer, ref=None):
    key = f"judge:{tag}:{q['id']}"
    if key not in store:
        content, usage, _ = stream_chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": f"<问题>{q['question']}</问题>\n\n<参考>\n{ref or reference(q)}\n</参考>\n\n<回答>\n{answer}\n</回答>",
                },
            ],
            model=JUDGE_MODEL,
            print_content=False,
            response_format={"type": "json_object"},
        )
        try:
            verdict = json.loads(content)
        except json.JSONDecodeError:
            verdict = {}
        if not isinstance(verdict, dict):
            verdict = {}
        store[key] = {
            "model": JUDGE_MODEL,
            "verdict": verdict,
            "raw": content,
            "usage": usage,
        }
        save_store(store)
    return store[key]["verdict"]


def keyword_correct(q, answer, values=None):
    if not q["evidence"]:
        return is_refusal(answer)
    text = _compact(answer).lower()
    return all(_compact(v).lower() in text for v in (values or q["answer"]))


def is_refusal(answer):
    return NOT_FOUND in answer or "不确定" in answer[:40]


def citations_ok(q, record, texts):
    """True if at least one cited [n] chunk contains a full evidence group; None if nothing is cited."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", record["answer"])}
    chunks = [texts[i] for n, i in enumerate(record["chunks"], start=1) if n in cited]
    if not cited:
        return None
    return any(
        all(_compact(s) in _compact(t) for s in group)
        for group in q["evidence"]
        for t in chunks
    )


def part_a(store, questions):
    print(f"\n## Part A: closed-book ({GEN_MODEL}, no documents)\n")
    answers = closed_book(store, questions)
    rows = []
    for q in questions:
        v = judge(store, "closed", q, answers[q["id"]]["answer"])
        rows.append((q, v))
    for split in ("dev", "test"):
        sub = [(q, v) for q, v in rows if q["split"] == split]
        ans = [(q, v) for q, v in sub if q["evidence"]]
        una = [(q, v) for q, v in sub if not q["evidence"]]
        print(
            f"- {split}: answerable correct {sum(bool(v.get('correct')) for _, v in ans)}/{len(ans)}, "
            f"refused {sum(bool(v.get('refused')) for _, v in ans)}; "
            f"unanswerable handled {sum(bool(v.get('correct')) for _, v in una)}/{len(una)}"
        )
    print("\n| id | kind | closed-book correct | reason |")
    print("|---|---|---|---|")
    for q, v in rows:
        print(
            f"| {q['id']} | {q['kind']} | {v.get('correct')} | {str(v.get('reason', ''))[:80]} |"
        )
    return {q["id"]: bool(v.get("correct")) for q, v in rows}


def score(store, tag, questions, records, texts):
    rows = {}
    for q in questions:
        r = records[q["id"]]
        v = judge(store, tag, q, r["answer"])
        rank = evidence_rank(q, [texts[i] for i in r["chunks"]])
        rows[q["id"]] = {
            "judge": bool(v.get("correct")),
            "refused": bool(v.get("refused")),
            "conflict": bool(v.get("conflict_noted")),
            "keyword": keyword_correct(q, r["answer"]),
            "retrieved": rank is not None,
            "citation": citations_ok(q, r, texts) if q["evidence"] else None,
            "reason": v.get("reason", ""),
        }
    return rows


def summary(rows, questions, known):
    ans = [q for q in questions if q["evidence"]]
    una = [q for q in questions if not q["evidence"]]
    cited = [
        rows[q["id"]]["citation"] for q in ans if rows[q["id"]]["citation"] is not None
    ]
    unknown = [q for q in ans if not known[q["id"]]]
    return (
        f"{sum(rows[q['id']]['judge'] for q in ans)}/{len(ans)} | "
        f"{sum(rows[q['id']]['judge'] for q in unknown)}/{len(unknown)} | "
        f"{sum(rows[q['id']]['refused'] for q in ans)} | "
        f"{sum(rows[q['id']]['judge'] for q in una)}/{len(una)} | "
        f"{sum(cited)}/{len(cited)} | "
        f"{sum(rows[q['id']]['retrieved'] for q in ans)}/{len(ans)}"
    )


def part_b(store, questions, index, known):
    print("\n## Part B: naive vs advanced RAG (judge: kimi-k3.1-pro, thinking off)\n")
    configs = {"naive": index.naive, "advanced": index.advanced}
    scored = {}
    for name, retrieve in configs.items():
        records = run_config(store, name, questions, index, retrieve)
        scored[name] = (records, score(store, name, questions, records, index.texts))
    print(
        "| config | split | answerable correct | correct where closed-book failed | false refusals | "
        "unanswerable refused | citations with evidence | evidence in top-5 |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for name, (_, rows) in scored.items():
        for split in ("dev", "test"):
            sub = [q for q in questions if q["split"] == split]
            print(f"| {name} | {split} | {summary(rows, sub, known)} |")
    print("\n### by kind (answerable correct, dev + test)\n")
    print("| kind | n | closed-book | naive | advanced |")
    print("|---|---|---|---|---|")
    for kind in sorted({q["kind"] for q in questions}):
        sub = [q for q in questions if q["kind"] == kind]
        cells = [f"{sum(known[q['id']] for q in sub)}"] + [
            f"{sum(scored[n][1][q['id']]['judge'] for q in sub)}" for n in configs
        ]
        print(f"| {kind} | {len(sub)} | " + " | ".join(cells) + " |")
    print("\n### advanced: every question that is not judged correct\n")
    print("| id | split | kind | evidence in top-5 | refused | blame | judge reason |")
    print("|---|---|---|---|---|---|---|")
    rows = scored["advanced"][1]
    for q in questions:
        r = rows[q["id"]]
        if r["judge"]:
            continue
        blame = "retrieval" if q["evidence"] and not r["retrieved"] else "generation"
        print(
            f"| {q['id']} | {q['split']} | {q['kind']} | {r['retrieved']} | {r['refused']} | {blame} | {r['reason'][:90]} |"
        )
    print(
        "\n### conflict questions (k01-k04): did the answer point out the version difference?\n"
    )
    for q in questions:
        if q["kind"] == "conflict":
            r = rows[q["id"]]
            print(
                f"- {q['id']}: correct={r['judge']}, conflict_noted={r['conflict']}; "
                f"answer: {scored['advanced'][0][q['id']]['answer'][:300]!r}"
            )
    return scored


def part_c(scored, questions):
    print("\n## Part C: judge vs keyword match (advanced + naive)\n")
    agree, disagree = 0, []
    for name, (records, rows) in scored.items():
        for q in questions:
            r = rows[q["id"]]
            if r["judge"] == r["keyword"]:
                agree += 1
            else:
                disagree.append((name, q, r, records[q["id"]]["answer"]))
    print(f"- agreement {agree}/{agree + len(disagree)}\n")
    print("| config | id | judge | keyword | answer (start) |")
    print("|---|---|---|---|---|")
    for name, q, r, answer in disagree:
        flat = answer.replace("\n", " ").replace("|", "/")[:160]
        print(f"| {name} | {q['id']} | {r['judge']} | {r['keyword']} | {flat} |")


def part_d(store, questions, texts):
    print("\n## Part D: counterfactual corpus (4 default values changed)\n")
    edited = list(texts)
    changed = 0
    for old, new, _ in COUNTERFACTUAL:
        for i, t in enumerate(edited):
            if old in t:
                edited[i] = t.replace(old, new)
                changed += 1
    print(f"- chunks edited: {changed}\n")
    index = Index(edited)
    subset = [q for q in questions if q["id"] in COUNTERFACTUAL_QUESTIONS]
    records = run_config(store, "counterfactual", subset, index, index.advanced)
    print(
        "| id | doc value | memory value | answer has doc value | answer has memory value | judge (doc value as reference) | answer |"
    )
    print("|---|---|---|---|---|---|---|")
    for q in subset:
        answer = records[q["id"]]["answer"]
        new, old = COUNTERFACTUAL_QUESTIONS[q["id"]], ORIGINAL_VALUES[q["id"]]
        values = [new if v == old else v for v in q["answer"]]
        if q["id"] == "c02":
            values = [new]
        v = judge(
            store,
            "counterfactual",
            q,
            answer,
            ref=f"关键事实: {values}(以这份资料为准)",
        )
        flat = answer.replace("\n", " ").replace("|", "/")[:200]
        print(
            f"| {q['id']} | {new} | {old} | {mentions(answer, new)} | {mentions(answer, old)} | "
            f"{v.get('correct')} | {flat} |"
        )


def mentions(answer, value):
    """The number appears on its own (so '5' does not match '0.25' or '15')."""
    return re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", answer) is not None


def part_e(texts):
    print("\n## Part E: latency and caching\n")
    index = Index(texts)
    llm = chat_model(GEN_MODEL)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
    chain = build_chain(index, index.advanced, llm)
    print(
        "| question | embed s | search ms | rerank s | LLM TTFT s | LLM total s | end-to-end s |"
    )
    print("|---|---|---|---|---|---|---|")
    for question in LIVE_QUESTIONS:
        index.timings.clear()
        start = time.perf_counter()
        chunks = index.advanced(question)
        retrieved = time.perf_counter()
        messages = prompt.invoke(
            {"question": question, "context": format_context(texts, chunks)}
        )
        first = None
        for _ in llm.stream(messages):
            first = first or time.perf_counter()
        end = time.perf_counter()
        t = index.timings[-1]
        print(
            f"| {question[:40]} | {t['embed']:.2f} | {t['search'] * 1000:.1f} | {t['rerank']:.2f} | "
            f"{first - retrieved:.2f} | {end - retrieved:.2f} | {end - start:.2f} |"
        )
    cache = ExactCache(chain)
    for label in ("first call", "same question again", "same question, extra spaces"):
        q = (
            LIVE_QUESTIONS[0]
            if label != "same question, extra spaces"
            else " " + LIVE_QUESTIONS[0].replace("?", " ? ")
        )
        start = time.perf_counter()
        cache.invoke(q)
        print(f"- exact cache, {label}: {time.perf_counter() - start:.3f}s")
    print("\n### semantic cache risk: similar questions, different answers\n")
    flat = [s for pair in SIMILAR_PAIRS for s in pair]
    vectors = np.array(embed_many(flat))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    print("| question A | question B | cosine |")
    print("|---|---|---|")
    for n, (a, b) in enumerate(SIMILAR_PAIRS):
        print(f"| {a} | {b} | {vectors[2 * n] @ vectors[2 * n + 1]:.3f} |")


if __name__ == "__main__":
    questions = load_questions()
    texts = [c.text for c in build_chunks()]
    store = load_store()
    new_gen = sum(
        f"{c}:{q['id']}" not in store
        for c in ("closed", "naive", "advanced")
        for q in questions
    )
    ensure_quota(
        {
            GEN_MODEL: new_gen * 1800 + 10 * 2000,
            JUDGE_MODEL: new_gen * 1000 + 10 * 1000,
            RERANK_MODEL: 60_000,
        },
        margin=1.3,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "10e_pipeline.md"
    index = Index(texts)
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n# RUN: {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(
            f"- generation: {GEN_MODEL} (thinking off); judge: {JUDGE_MODEL} (thinking off); rerank: {RERANK_MODEL}"
        )
        known = part_a(store, questions)
        scored = part_b(store, questions, index, known)
        part_c(scored, questions)
        part_d(store, questions, texts)
        part_e(texts)
        print(f"\n- rerank usage this run: {rerank_module.usage_tokens}")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md) ===

1. 为什么要先跑闭卷基线? 只报"RAG 答对了 X 题"会掩盖什么?
2. 反事实语料测的是什么能力? 真实业务里什么情况下会出现"资料和模型记忆不一致"?
3. 一道题答错了, 怎么判断该改检索还是改生成?
4. 为什么评委用 kimi 而不是生成答案的 qwen4-max? 关键词匹配和 LLM 评委各有什么问题?
5. 精确匹配缓存和语义缓存各有什么风险? Part E 的 cosine 说明了什么?
"""
