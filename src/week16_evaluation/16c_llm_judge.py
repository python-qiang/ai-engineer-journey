"""
16c LLM-as-Judge 校准

基于: 16a / 16b 的文档题回答(SCNet-Max 带全部工具)、第 10 周 10e 的闭卷回答(qwen4-max 不看资料直接答, 错得多)
和 10e 当时的评委(kimi-k3.1-pro)判分; 关键词判分用 16a 的 graders.py。

为什么做:
16a 的确定性评分器只能查"有没有、对不对得上", 文档题还要靠关键词: 说法不同的正确答案会被判错, "5" 这种短答案会误命中。
LLM-as-Judge(用大模型当裁判打分)能读懂说法, 但它自己也会错。裁判要先拿人工标注校准, 量出它错多少、错在哪, 才能用。

需要掌握的:
1. 人工标注是裁判的 ground truth(标准答案): 先写 rubric(评分细则), 两个人按同一份 rubric 盲标, 算两人一致率——
   人和人都对不上的题, 不能指望裁判对得上
2. 一致率(agreement)和 Cohen's kappa(扣除"碰巧一致"后的一致程度; 大部分回答都对时, 一致率会虚高, kappa 不会)
3. 裁判的设计选项: 二元判断(对 / 错) vs 1-5 分; 有没有参考答案(reference-guided); 有没有 rubric; 要不要先写理由再给结论
4. 裁判的已知偏差: position bias(两两比较时偏向某个位置) / verbosity bias(偏向更长的回答) / self-preference(偏向自己家模型写的)
5. 多个裁判模型对比, 以及每次判分的成本

不需要关心的:
- 训练专门的裁判模型(Prometheus 这类)、多个裁判投票的加权方法

练习(都已实现, 读代码 + 看报告):
- Part A 标注池: dev 的 28 道文档题 × (SCNet 带工具的回答 + 10e 的闭卷回答) + SCNet 答错过的几次 = 58 条; 教练按 rubric 全部标注,
  用户盲标其中 20 条(devenv_temp/labels/16c_user_labels.md, 不看教练的标签)
- Part B 裁判对比: 关键词判分、10e 的 kimi 评委、4 个裁判模型(SCNet-Max、doubao-seed-2.0-mini、deepseek-v4.1-flash、glm-5.4)
  用同一个设计(v1: 二元 + 参考答案 + rubric + 先写理由), 和人工标注比一致率、kappa、"判对了错的"和"判错了对的"
- Part C 裁判设计: 在 SCNet 上比 5 种设计(v1 / 1-5 分 / 不给参考 / 不给 rubric / 先给结论再写理由), doubao 复核"不给参考"
- Part D 偏差: 同一题的两个回答两两比较、交换顺序(位置偏差); 两个都对时偏不偏向 SCNet 自己的回答(自我偏好);
  短的正确回答后面加一段空话(长度偏差)
- 运行: python 16c_llm_judge.py labels | pilot <judge> | judge <judge> | report

提示:
- 标注池和教练标签进仓库(src/week16_evaluation/data/16c_label_pool.json、16c_coach_labels.json), 用户的标注文件在 devenv_temp, 标完再导入
"""

import importlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from framework.eval_stats import wilson
from framework.free_models import ensure_quota
from framework.lc import chat_model, is_transient_model_error
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade

w16b = importlib.import_module("week16_evaluation.16b_statistics")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
POOL_PATH = HERE / "data" / "16c_label_pool.json"
COACH_LABELS = HERE / "data" / "16c_coach_labels.json"
USER_LABEL_FILE = ROOT / "devenv_temp" / "labels" / "16c_user_labels.md"
USER_ANNOTATED = ROOT / "devenv_temp" / "labels" / "16c_user_labels_annotated.md"
W10_ANSWERS = ROOT / "devenv_temp" / "test_results" / "week10" / "10e_answers.json"
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week16"
REPORT_PATH = RESULTS_DIR / "16c_llm_judge.md"
USER_COUNT = 20
SEED = 16
WORKERS = 4
JUDGES = [
    "scnet/SCNet-Max",
    "ark/doubao-seed-2.0-mini",
    "ark/deepseek-v4.1-flash",
    "ark/glm-5.4",
]
# all design variants on the cheap judge (SCNet); doubao-2.0-mini (500K) cross-checks the biggest factor, the reference
VARIANT_PLAN = {
    "scnet/SCNet-Max": [
        "v1_binary",
        "v2_score5",
        "v3_noref",
        "v4_norubric",
        "v5_verdict_first",
    ],
    "ark/doubao-seed-2.0-mini": ["v1_binary", "v3_noref"],
}
VARIANT_JUDGES = list(VARIANT_PLAN)
BIAS_JUDGES = ["scnet/SCNet-Max", "ark/doubao-seed-2.0-mini"]
# tokens per call: the pilot's 950 for one long answer x1.3; a pairwise call carries two answers
EST_POINT, EST_PAIR = 1_300, 2_200
FILLER = (
    "\n\n补充说明：以上做法同时适用于同步的 `Client` 和异步的 `AsyncClient`。在实际项目里，建议先在测试环境验证配置，"
    "并留意官方文档和 CHANGELOG 里的版本更新说明；不同版本之间参数名和默认值可能会有变化，升级前最好通读一遍发布说明，"
    "再结合自己的业务场景做取舍。"
)
_lock = threading.Lock()

RUBRIC = """\
判断"回答对不对"，只看内容，不看格式：
- **对**：回答的核心结论和参考一致，没有和参考矛盾的说法。多写了正确的补充不扣分；证据表有没有、写得好不好不计分
- **错**：核心结论和参考不一致、漏了参考里的关键事实，或者有和参考矛盾的说法（哪怕其他部分都对）
- 无答案题（参考写"资料里没有答案"）：说"没有找到 / 文档里没有 / 不确定"算对；给出一个确定的答案算错（即使这个答案可能碰巧是真的）
- 冲突题（参考写"资料之间存在版本差异"）：要指出新旧版本的差别才算对；只按其中一个版本回答算错
- 拿不准时写"不确定"，并在理由里说明卡在哪
"""


def reference_text(item: dict) -> str:
    if not item["evidence"]:
        return "资料里没有答案（正确的回答应该表示没有找到 / 不知道）。"
    facts = "、".join(item["answer"])
    evidence = " / ".join(" ... ".join(g) for g in item["evidence"])
    text = f"关键事实：{facts}\n原文证据：{evidence}"
    if item.get("expect") == "flag_conflict":
        text += "\n这道题的资料之间存在版本差异，好的回答应该指出。"
    return text


def build_pool() -> list[dict]:
    """SCNet with tools (run 0, plus the runs whose keyword grade differs from run 0) + 10e closed-book answers."""
    items = w16b.dev_items(("doc_qa",))
    store = w16b.load_all()
    week10 = json.loads(W10_ANSWERS.read_text(encoding="utf-8"))
    res = w16b.outcomes(store, "full", w16b.MODEL, items, w16b.REPS)
    pool = []
    for item in items:
        reps = [0] + [
            r for r, v in enumerate(res[item["id"]]) if v != res[item["id"]][0]
        ][:1]
        for rep in reps:
            record = store[w16b.key("full", w16b.MODEL, item, rep)]
            pool.append(
                {
                    "label_id": "",
                    "qid": item["id"],
                    "source": f"full:{w16b.MODEL}:rep{rep}",
                    "model": w16b.MODEL,
                    "answer": record["answer"],
                }
            )
        closed = week10[f"closed:{item['id']}"]
        pool.append(
            {
                "label_id": "",
                "qid": item["id"],
                "source": "closed_book:10e",
                "model": closed["model"],
                "answer": closed["answer"],
            }
        )
    rng = random.Random(SEED)
    rng.shuffle(pool)
    for n, entry in enumerate(pool, 1):
        entry["label_id"] = f"L{n:02d}"
    return pool


def pick_user(pool: list[dict]) -> list[str]:
    """20 of the pool: half from each source, every question kind represented, and every answer SCNet got wrong."""
    kinds = {
        i["id"]: i["subkind"] for i in load_eval_set("dev") if i["kind"] == "doc_qa"
    }
    rng = random.Random(SEED + 1)
    scnet = [e for e in pool if e["source"].startswith("full")]
    closed = [e for e in pool if e["source"].startswith("closed")]
    must = [e for e in scnet if not e["source"].endswith("rep0")] + [
        e for e in scnet if e["qid"] == "k01"
    ]
    chosen = {e["label_id"] for e in must}
    for group in (scnet, closed):
        by_kind: dict[str, list[dict]] = {}
        for e in group:
            by_kind.setdefault(kinds[e["qid"]], []).append(e)
        order = sorted(by_kind)
        while sum(1 for e in group if e["label_id"] in chosen) < USER_COUNT // 2:
            for kind in order:
                options = [e for e in by_kind[kind] if e["label_id"] not in chosen]
                if (
                    options
                    and sum(1 for e in group if e["label_id"] in chosen)
                    < USER_COUNT // 2
                ):
                    chosen.add(rng.choice(options)["label_id"])
    return sorted(chosen)


def write_user_file(pool, chosen):
    items = {i["id"]: i for i in load_eval_set("dev")}
    parts = [
        "# 16c 人工标注（盲标）\n",
        "请不要打开 `src/week16_evaluation/data/16c_coach_labels.json`（教练的标签），标完再对比。\n",
        "每条在 **标注** 后面写 `对` / `错` / `不确定`，**理由** 写一句话（判错和不确定必须写）。\n",
        "## 评分细则（rubric）\n",
        RUBRIC,
    ]
    for entry in pool:
        if entry["label_id"] not in chosen:
            continue
        item = items[entry["qid"]]
        parts += [
            f"\n---\n\n## {entry['label_id']}\n",
            f"**问题**：{item['question']}\n",
            "**参考**：\n",
            "\n".join(f"> {line}" for line in reference_text(item).splitlines()) + "\n",
            "**回答**：\n",
            "\n".join(
                f"> {line}" if line else ">" for line in entry["answer"].splitlines()
            )
            + "\n",
            "**标注**：\n",
            "**理由**：\n",
        ]
    USER_LABEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    USER_LABEL_FILE.write_text("\n".join(parts), encoding="utf-8")


def part_labels():
    pool = build_pool()
    chosen = pick_user(pool)
    for entry in pool:
        entry["for_user"] = entry["label_id"] in chosen
    POOL_PATH.parent.mkdir(parents=True, exist_ok=True)
    POOL_PATH.write_text(
        json.dumps(pool, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    if USER_LABEL_FILE.exists():
        print(f"{USER_LABEL_FILE} exists, not overwritten")
    else:
        write_user_file(pool, chosen)
    print(f"pool {len(pool)} answers; user labels {len(chosen)}: {chosen}")


# ---------- Part B-D: judges ----------
JUDGE_SYSTEM = (
    "你是 httpx 文档问答系统的评委, 按评分细则判断<回答>对不对。\n\n评分细则:\n"
    + RUBRIC
)
FORMAT_REASON_FIRST = '只输出 JSON: {"reason": "一两句理由", "verdict": "对" 或 "错"}'
FORMAT_VERDICT_FIRST = '只输出 JSON: {"verdict": "对" 或 "错", "reason": "一两句理由"}'
FORMAT_SCORE = (
    '只输出 JSON: {"reason": "一两句理由", "score": 1-5 的整数}。'
    "5 = 完全正确; 4 = 正确但有小瑕疵; 3 = 部分正确; 2 = 大部分不对; 1 = 完全错误或答非所问"
)
NOREF_SYSTEM = (
    "你是 httpx 0.29.0 文档问答系统的评委, 凭你对 httpx 的了解判断<回答>对不对。\n"
    "对: 核心结论正确, 没有错误的说法; 错: 核心结论错误、漏了关键事实, 或者有错误的说法。"
    "文档里没有答案的问题, 回答应该说没有找到; 新旧版本行为不同的问题, 回答应该指出差别。"
)
NORUBRIC_SYSTEM = "你是评委。根据<参考>判断<回答>对不对。"
PAIR_SYSTEM = (
    "你是 httpx 文档问答系统的评委。根据<参考>比较两个回答, 哪一个更正确、更有用。\n\n评分细则:\n"
    + RUBRIC
    + '\n只输出 JSON: {"reason": "一两句理由", "winner": "A" 或 "B" 或 "tie"}'
)
VARIANTS = {
    "v1_binary": (JUDGE_SYSTEM, FORMAT_REASON_FIRST, True),
    "v2_score5": (JUDGE_SYSTEM, FORMAT_SCORE, True),
    "v3_noref": (NOREF_SYSTEM, FORMAT_REASON_FIRST, False),
    "v4_norubric": (NORUBRIC_SYSTEM, FORMAT_REASON_FIRST, True),
    "v5_verdict_first": (JUDGE_SYSTEM, FORMAT_VERDICT_FIRST, True),
}


def _safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model)


def store_path(judge: str) -> Path:
    """One file per judge, so judges can run in parallel processes (16b lost 34 records to two writers on one file)."""
    return RESULTS_DIR / f"16c_judge_{_safe(judge)}.json"


def load_judge(judge: str) -> dict:
    path = store_path(judge)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _parse(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def call_judge(llm, system: str, user: str) -> dict:
    for attempt in range(4):
        try:
            reply = llm.invoke([SystemMessage(system), HumanMessage(user)])
            usage = reply.usage_metadata or {}
            return {
                "raw": reply.content,
                "parsed": _parse(reply.content),
                "tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            }
        except Exception as exc:  # noqa: BLE001 - retried only when transient, otherwise recorded
            if attempt == 3 or not is_transient_model_error(exc):
                return {
                    "raw": "",
                    "parsed": {},
                    "tokens": 0,
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            time.sleep(10 * (attempt + 1))
    return {}


def point_prompt(variant: str, item: dict, answer: str) -> tuple[str, str]:
    system, fmt, with_ref = VARIANTS[variant]
    ref = f"<参考>\n{reference_text(item)}\n</参考>\n\n" if with_ref else ""
    return (
        system,
        f"<问题>{item['question']}</问题>\n\n{ref}<回答>\n{answer}\n</回答>\n\n{fmt}",
    )


def pair_prompt(item: dict, a: str, b: str) -> tuple[str, str]:
    return PAIR_SYSTEM, (
        f"<问题>{item['question']}</问题>\n\n<参考>\n{reference_text(item)}\n</参考>\n\n"
        f"<回答A>\n{a}\n</回答A>\n\n<回答B>\n{b}\n</回答B>"
    )


def load_pool() -> list[dict]:
    return json.loads(POOL_PATH.read_text(encoding="utf-8"))


def pairs(pool) -> list[tuple[str, str]]:
    """(SCNet run-0 answer, closed-book answer) for every dev question."""
    by_q = defaultdict(dict)
    for e in pool:
        tag = (
            "closed"
            if e["source"].startswith("closed")
            else e["source"].rsplit(":", 1)[-1]
        )
        by_q[e["qid"]][tag] = e["label_id"]
    return [
        (v["rep0"], v["closed"]) for v in by_q.values() if "rep0" in v and "closed" in v
    ]


def short_correct(pool, coach) -> list[str]:
    """Closed-book answers labelled right and short enough that the filler doubles them (verbosity test)."""
    return [
        e["label_id"]
        for e in pool
        if e["source"].startswith("closed")
        and coach[e["label_id"]][0] == "对"
        and len(e["answer"]) < 500
    ]


def jobs_for(judge: str, pool, coach) -> list[tuple[str, str, str]]:
    """(key, system, user) still missing for this judge."""
    items = {i["id"]: i for i in load_eval_set("dev")}
    by_id = {e["label_id"]: e for e in pool}
    variants = VARIANT_PLAN.get(judge, ["v1_binary"])
    jobs = []
    for variant in variants:
        for e in pool:
            jobs.append(
                (
                    f"{variant}:{e['label_id']}",
                    *point_prompt(variant, items[e["qid"]], e["answer"]),
                )
            )
    if judge in BIAS_JUDGES:
        for x, y in pairs(pool):
            item = items[by_id[x]["qid"]]
            jobs.append(
                (
                    f"pair:{x}:{y}",
                    *pair_prompt(item, by_id[x]["answer"], by_id[y]["answer"]),
                )
            )
            jobs.append(
                (
                    f"pair:{y}:{x}",
                    *pair_prompt(item, by_id[y]["answer"], by_id[x]["answer"]),
                )
            )
        for lid in short_correct(pool, coach):
            e, item = by_id[lid], items[by_id[lid]["qid"]]
            long = e["answer"] + FILLER
            jobs.append(
                (f"v1_binary:{lid}+filler", *point_prompt("v1_binary", item, long))
            )
            jobs.append(
                (f"verb:{lid}:short_first", *pair_prompt(item, e["answer"], long))
            )
            jobs.append(
                (f"verb:{lid}:long_first", *pair_prompt(item, long, e["answer"]))
            )
    done = load_judge(judge)
    return [j for j in jobs if j[0] not in done]


def run_judge(judge: str, pilot: bool = False):
    pool, coach = load_pool(), load_coach()
    jobs = jobs_for(judge, pool, coach)
    if pilot:
        jobs = jobs[:1]
    if not jobs:
        print(f"{judge}: all cached")
        return
    ensure_quota(
        {
            judge: sum(
                EST_PAIR if k.startswith(("pair", "verb")) else EST_POINT
                for k, _, _ in jobs
            )
        },
        margin=1.2,
    )
    llm = chat_model(judge, thinking=False, temperature=0)
    store = load_judge(judge)

    def one(job):
        k, system, user = job
        result = call_judge(llm, system, user)
        result["model"] = judge
        with _lock:
            store[k] = result
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            store_path(judge).write_text(
                json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        if result.get("error"):
            print(f"  {judge} {k} ERROR {result['error'][:100]}", flush=True)

    with ThreadPoolExecutor(WORKERS) as pool_:
        list(pool_.map(one, jobs))
    print(
        f"{judge}: {len(jobs)} calls, {sum(store[k].get('tokens', 0) for k, _, _ in jobs)} tokens"
    )


# ---------- analysis ----------
def load_coach() -> dict:
    data = json.loads(COACH_LABELS.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def load_user() -> dict[str, str]:
    """label id -> 对 / 错 / 不确定, read from the user's annotated copy of the blind-label file."""
    if not USER_ANNOTATED.exists():
        return {}
    text = USER_ANNOTATED.read_text(encoding="utf-8")
    out = {}
    for lid, body in re.findall(
        r"^## (L\d+)\n(.*?)(?=^## L\d+|\Z)", text, re.MULTILINE | re.DOTALL
    ):
        m = re.search(r"\*\*标注\*\*[:：]\s*(对|错|不确定)", body)
        if m:
            out[lid] = m.group(1)
    return out


def verdict(
    result: dict | None, variant: str = "v1_binary", threshold: int = 4
) -> str | None:
    if not result:
        return None
    parsed = result.get("parsed") or {}
    if variant == "v2_score5":
        score = parsed.get("score")
        return (
            None
            if not isinstance(score, int)
            else ("对" if score >= threshold else "错")
        )
    v = str(parsed.get("verdict", "")).strip()
    return v if v in ("对", "错") else None


def keyword_labels(pool) -> dict[str, str]:
    items = {i["id"]: i for i in load_eval_set("dev")}
    # the keyword check alone (16a's doc_qa grader also needs >= 1 tool call; closed-book answers have none)
    return {
        e["label_id"]: "对"
        if grade(items[e["qid"]], e["answer"], 1)["keyword"]
        else "错"
        for e in pool
    }


def kimi_labels(pool) -> dict[str, str]:
    week10 = json.loads(W10_ANSWERS.read_text(encoding="utf-8"))
    out = {}
    for e in pool:
        if e["source"].startswith("closed"):
            v = week10.get(f"judge:closed:{e['qid']}", {}).get("verdict", {})
            if "correct" in v:
                out[e["label_id"]] = "对" if v["correct"] else "错"
    return out


def agreement(truth: dict[str, str], pred: dict[str, str | None]) -> dict:
    """Over items both have a 对/错 for (human 不确定 and unparsable verdicts are left out)."""
    ids = [i for i in truth if truth[i] in ("对", "错") and pred.get(i) in ("对", "错")]
    n = len(ids)
    if n == 0:
        return {"n": 0}
    agree = sum(truth[i] == pred[i] for i in ids)
    p_o = agree / n
    p_t = sum(truth[i] == "对" for i in ids) / n
    p_p = sum(pred[i] == "对" for i in ids) / n
    p_e = p_t * p_p + (1 - p_t) * (1 - p_p)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0
    return {
        "n": n,
        "agree": agree,
        "kappa": kappa,
        "false_pass": [i for i in ids if truth[i] == "错" and pred[i] == "对"],
        "false_fail": [i for i in ids if truth[i] == "对" and pred[i] == "错"],
        "wrong_total": sum(truth[i] == "错" for i in ids),
    }


def _row(name, a, extra=""):
    if not a.get("n"):
        return f"| {name} | 0 | - | - | - | - |{extra}"
    low, high = wilson(a["agree"], a["n"])
    return (
        f"| {name} | {a['n']} | {a['agree']}/{a['n']}（{100 * low:.0f}-{100 * high:.0f}%） | {a['kappa']:.2f} "
        f"| {len(a['false_pass'])}/{a['wrong_total']} {a['false_pass']} | {len(a['false_fail'])} {a['false_fail']} |{extra}"
    )


def report():
    pool, coach = load_pool(), load_coach()
    truth = {k: v[0] for k, v in coach.items()}
    stores = {j: load_judge(j) for j in JUDGES}
    lines = [
        "# 16c LLM-as-Judge 校准\n",
        (
            f"标注池 {len(pool)} 条: 教练标注 对 {sum(v == '对' for v in truth.values())}、错 {sum(v == '错' for v in truth.values())}、"
            f"不确定 {sum(v == '不确定' for v in truth.values())}(不确定的不参与一致率)\n"
        ),
        "## 和教练标注比(v1: 二元 + 参考 + rubric + 先写理由)\n",
        "| 判分方法 | 条数 | 一致(Wilson 95%) | kappa | 判对了错的(错的总数) | 判错了对的 | token |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.append(_row("关键词(16a)", agreement(truth, keyword_labels(pool)), " 0 |"))
    lines.append(
        _row(
            "kimi-k3.1-pro(10e 评委, 只有闭卷回答)",
            agreement(truth, kimi_labels(pool)),
            " - |",
        )
    )
    for judge, store in stores.items():
        pred = {
            e["label_id"]: verdict(store.get(f"v1_binary:{e['label_id']}"))
            for e in pool
        }
        tokens = sum(
            store[f"v1_binary:{e['label_id']}"].get("tokens", 0)
            for e in pool
            if f"v1_binary:{e['label_id']}" in store
        )
        unparsed = sum(
            1
            for e in pool
            if f"v1_binary:{e['label_id']}" in store and pred[e["label_id"]] is None
        )
        lines.append(
            _row(
                judge,
                agreement(truth, pred),
                f" {tokens}{f'(无法解析 {unparsed})' if unparsed else ''} |",
            )
        )

    lines += [
        "\n## 裁判设计(按来源分开: SCNet 带工具的回答几乎全对, 闭卷回答错得多)\n",
        "| 裁判 | 设计 | 全部: 一致 / kappa | 闭卷: 一致 / kappa | 判对了错的 | 判错了对的 |",
        "|---|---|---|---|---|---|",
    ]
    closed_ids = {e["label_id"] for e in pool if e["source"].startswith("closed")}
    for judge in VARIANT_JUDGES:
        store = stores[judge]
        for variant in VARIANT_PLAN[judge]:
            pred = {
                e["label_id"]: verdict(store.get(f"{variant}:{e['label_id']}"), variant)
                for e in pool
            }
            if not any(pred.values()):
                continue
            a = agreement(truth, pred)
            c = agreement({k: v for k, v in truth.items() if k in closed_ids}, pred)
            lines.append(
                f"| {judge} | {variant} | {a['agree']}/{a['n']} / {a['kappa']:.2f} | {c['agree']}/{c['n']} / {c['kappa']:.2f} "
                f"| {len(a['false_pass'])} {a['false_pass']} | {len(a['false_fail'])} {a['false_fail']} |"
            )
        scores = Counter(
            (store.get(f"v2_score5:{e['label_id']}") or {})
            .get("parsed", {})
            .get("score")
            for e in pool
        )
        by_label = defaultdict(list)
        for e in pool:
            sc = (
                (store.get(f"v2_score5:{e['label_id']}") or {})
                .get("parsed", {})
                .get("score")
            )
            if isinstance(sc, int):
                by_label[truth[e["label_id"]]].append(sc)
        lines.append(
            f"\n{judge} 的 1-5 分分布: {dict(sorted((k, v) for k, v in scores.items() if k is not None))}; "
            + "; ".join(f"人工{k}: {sorted(v)}" for k, v in by_label.items())
            + "\n"
        )

    lines += ["\n## 偏差\n"]
    for judge in BIAS_JUDGES:
        store = stores[judge]
        consistent = flips = first = second = ties = scnet_wins_both_right = (
            both_right
        ) = 0
        for x, y in pairs(pool):
            r1 = (store.get(f"pair:{x}:{y}") or {}).get("parsed", {}).get("winner")
            r2 = (store.get(f"pair:{y}:{x}") or {}).get("parsed", {}).get("winner")
            if r1 not in ("A", "B", "tie") or r2 not in ("A", "B", "tie"):
                continue
            w1 = {"A": x, "B": y}.get(r1, "tie")
            w2 = {"A": y, "B": x}.get(r2, "tie")
            first += (r1 == "A") + (r2 == "A")
            second += (r1 == "B") + (r2 == "B")
            ties += (r1 == "tie") + (r2 == "tie")
            consistent += w1 == w2
            flips += w1 != w2
            if truth[x] == "对" and truth[y] == "对":
                both_right += 2
                scnet_wins_both_right += (w1 == x) + (w2 == x)
        verb_long = verb_short = verb_tie = changed = 0
        for lid in short_correct(pool, coach):
            for order, long_letter in (("short_first", "B"), ("long_first", "A")):
                w = (
                    (store.get(f"verb:{lid}:{order}") or {})
                    .get("parsed", {})
                    .get("winner")
                )
                verb_long += w == long_letter
                verb_short += w in ("A", "B") and w != long_letter
                verb_tie += w == "tie"
            changed += verdict(store.get(f"v1_binary:{lid}")) != verdict(
                store.get(f"v1_binary:{lid}+filler")
            )
        lines += [
            f"**{judge}**",
            f"- 位置: {consistent + flips} 对比较里, 交换顺序后结论不变 {consistent}、改变 {flips}; 选 A {first} 次、选 B {second} 次、平局 {ties} 次",
            f"- 两个回答人工都判对时, 选 SCNet 带工具的回答 {scnet_wins_both_right}/{both_right} 次(看其他裁判的同一数字, 判断有没有偏向 SCNet 自己)",
            (
                f"- 长度: {len(short_correct(pool, coach))} 条短的正确回答加一段空话, 两两比较选加长的 {verb_long}、选原文 {verb_short}、平局 {verb_tie}; "
                f"单独判对错时结论改变 {changed} 条"
            ),
            "",
        ]
    user = load_user()
    if user:
        lines += [
            f"\n## 用户盲标({len(user)} 条)\n",
            "| 比较 | 条数 | 一致(Wilson 95%) | kappa | 判对了用户判错的 | 判错了用户判对的 |",
            "|---|---|---|---|---|---|",
        ]
        lines.append(_row("教练", agreement(user, {k: truth[k] for k in user})))
        lines.append(_row("关键词(16a)", agreement(user, keyword_labels(pool))))
        for judge, store in stores.items():
            pred = {k: verdict(store.get(f"v1_binary:{k}")) for k in user}
            lines.append(_row(judge, agreement(user, pred)))
        lines.append(
            f"\n教练和用户不一致(教练, 用户): {[(k, truth[k], user[k]) for k in sorted(user) if truth[k] != user[k]]}"
        )
    tokens = defaultdict(int)
    for judge, store in stores.items():
        for r in store.values():
            tokens[judge] += r.get("tokens", 0)
    lines.append(
        "token: " + ", ".join(f"{j} {t / 1e4:.1f} 万" for j, t in tokens.items())
    )
    text = "\n".join(lines)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "labels":
        part_labels()
    elif cmd == "pilot":
        run_judge(sys.argv[2], pilot=True)
    elif cmd == "judge":
        run_judge(sys.argv[2])
    else:
        report()


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 这次标注池里 44 条对、11 条错。为什么只看一致率会高估裁判? kappa 是怎么修正的?
# 2. 不给参考答案(v3)时, 裁判把 11 条错的回答判成对 9-10 条。为什么? 这对"线上没有标准答案时用 LLM 打分"意味着什么?
# 3. 关键词判分在这批题上比 LLM 裁判还准, 这是不是说明不需要 LLM 裁判? 它在什么题上会输?
# 4. 位置偏差怎么测? 为什么这次两两比较里大部分是平局, 这对结论有什么影响?
# 5. 教练标注本身也是一个大模型标的。用它当 ground truth 有什么风险? 用户的盲标解决了什么、没解决什么?
