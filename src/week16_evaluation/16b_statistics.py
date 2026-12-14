"""
16b 统计: 一次跑分能信多少

基于 16a: 同一份评估集(dev 61 题)、同一个被测系统(产品 v1)、同样的确定性评分器; 16a 的那一次运行算第 0 次。
统计公式在 framework/eval_stats.py(不依赖 scipy, 每个十来行)。

为什么做:
第 2 周 04a 就看到"单次跑分有随机性", 但之后每个实验几乎都只跑 1-2 次, 结论常常建立在 8-12 道题上。
16a 又发现 impact 题是"全查或全不查"的二选一行为——同一道题重跑很可能结果相反。
本任务把波动量出来, 再回头看前几周哪些结论站得住。

需要掌握的:
1. 两种不确定性: 模型每次输出不同(run-to-run, 重复运行来量) vs 题目只是所有可能题目里的一小份(question sampling, bootstrap 来量)
2. bootstrap(自助法): 有放回地重抽题目 1 万次, 每次算平均分, 中间 95% 的范围就是置信区间(confidence interval);
   比例的小样本区间用 Wilson 区间(0/n、n/n 时不会算出 [1, 1] 这种假精确)
3. 配对比较(paired comparison): 两种配置跑同一批题时, 按题算差再 bootstrap, 比"两个区间重不重叠"灵敏得多
4. pass@k(k 次里至少对一次: 适合"人可以挑一个"的场景) vs pass^k(k 次全对: 适合 Agent 自己上线跑, 来自 τ-bench);
   n 次里对 c 次时都有无偏估计
5. 题量和能分辨的差距: MDE(minimum detectable effect, 最小可检测差) ≈ 2.8 × 逐题差的标准差 / √题数
6. 只有汇总数字、没有逐题记录时, 两个比例用 Fisher 精确检验(Fisher's exact test)

不需要关心的:
- 假设检验的数学推导、多重比较校正(只做了 7 个回看, 在结论里提醒一句)
- 贝叶斯方法

练习(都已实现, 读代码 + 看报告):
- Part A 重复运行: SCNet-Max 再跑 4 次(共 5 次): full 跑 dev 全部 61 题, no_impact 跑 33 道代码题
- Part B 波动: 每次运行的正确率和极差; 每道题 5 次里对几次(稳定对 / 稳定错 / 时对时错); pass@1 / pass@5 / pass^5
- Part C 置信区间: 只用 1 次运行 vs 用 5 次平均, bootstrap 区间各多宽
- Part D 配对比较: full vs no_impact 的差和区间; 同样的差, 不配对时看不看得出; 要多少题才能分辨 5 / 10 / 20 个百分点
- Part E 交叉验证: 方舟 doubao-seed-2.1-turbo(另一个系列)在 dev 的 17 道 impact 题上跑 3 次, 看"全查或全不查"是不是 SCNet 独有
- Part F 回看前几周: 7 个小样本结论的 Wilson 区间和 Fisher 检验
- 运行: python 16b_statistics.py pilot | run | xval_pilot | xval [rep ...] | report
- 结果(notes §2): full 5 次合计 52-56/61, 但 18 题时对时错, pass@1 88% / pass^5 70%; 单次的 95% 区间宽 18 个百分点;
  full vs no_impact 配对差 -26(单次只显示 -15); 121 题只能分辨约 10 个百分点; doubao 同样"不查位置"; 前几周 7 个小样本结论只有 2 个显著

提示:
- 运行记录 devenv_temp/test_results/week16/16b_runs.json(第 1-4 次和交叉验证), 第 0 次在 16a_runs.json; 报告 16b_statistics.md
- 判分在汇报时现算(用 16a 修好的评分器), 存的只是回答和工具调用
"""

import importlib
import json
import statistics
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from framework.eval_stats import (
    bootstrap_mean,
    fisher_two_sided,
    mde,
    paired_bootstrap,
    pass_at_k,
    pass_hat_k,
    wilson,
)
from framework.free_models import ensure_quota
from framework.providers import split
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade
from week16_evaluation.product import build_product, run_product

w16a = importlib.import_module("week16_evaluation.16a_product_eval_set")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week16"
STORE_PATH = RESULTS_DIR / "16b_runs.json"
# one file per process: the first version had the SCNet run and the doubao run write the same file, and the SCNet
# process (started first, holding its own copy) overwrote the 34 doubao records
XVAL_STORE_PATH = RESULTS_DIR / "16b_runs_xval.json"
REPORT_PATH = RESULTS_DIR / "16b_statistics.md"
MODEL = w16a.MODEL
# 16b: doubao-seed-2.1-turbo was the first choice; its 34 runs were lost to a file race (see XVAL_STORE_PATH) and
# used about 290K of its 500K, so the cross-check moved to doubao-seed-2.0-lite (500K unused)
XVAL_MODEL = "ark/doubao-seed-2.0-lite"
REPS = 5
XVAL_REPS = 3
WORKERS = 4
# per-run tokens measured in 16a (x1.5)
EST = {
    "impact": 5_500,  # 16b: doubao measured 3.8K per run, SCNet about 5K
    "dynamic": 12_000,
    "nonexistent": 10_000,
    "regression": 18_000,
    "doc_qa": 18_000,
}
_lock = threading.Lock()


def key(toolset, model, item, rep):
    return f"{toolset}:{model}:{item['id']}:{rep}"


def load_all() -> dict:
    store = w16a.load_store()
    for path in (STORE_PATH, XVAL_STORE_PATH):
        if path.exists():
            store.update(json.loads(path.read_text(encoding="utf-8")))
    return store


def run_jobs(jobs: list[tuple], margin: float = 2.0, path: Path = STORE_PATH):
    """jobs: (toolset, model, item, rep); cached ones are skipped."""
    own = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cached = load_all()
    todo = [j for j in jobs if key(*j) not in cached]
    if not todo:
        print("all cached")
        return
    need = defaultdict(float)
    for toolset, model, item, _ in todo:
        need[model] += EST[item["kind"]]
    ensure_quota(dict(need), margin=margin)
    graphs = {}
    for toolset, model, _, _ in todo:
        if (toolset, model) not in graphs:
            graphs[(toolset, model)] = build_product(model, toolset)

    def one(job):
        toolset, model, item, rep = job
        try:
            record = run_product(graphs[(toolset, model)], item["question"])
        except Exception as exc:  # noqa: BLE001 - keep going; the error is recorded and reported
            record = {
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "answer": "",
                "steps": [],
            }
        record.update(
            model=model,
            provider=split(model)[0].name,
            toolset=toolset,
            id=item["id"],
            rep=rep,
        )
        with _lock:
            own[key(*job)] = record
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(own, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        g = grade(item, record["answer"], len(record["steps"]))
        print(
            f"  {toolset:<9} {model:<26} {item['id']:<6} rep={rep} correct={g['correct']!s:<5} "
            f"tokens={record.get('prompt_tokens', 0) + record.get('completion_tokens', 0)}"
            + (f" ERROR {record['error'][:80]}" if record.get("error") else ""),
            flush=True,
        )

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, todo))


def dev_items(kinds=None):
    return [i for i in load_eval_set("dev") if kinds is None or i["kind"] in kinds]


def main_jobs():
    jobs = [("full", MODEL, i, r) for r in range(1, REPS) for i in dev_items()]
    jobs += [
        ("no_impact", MODEL, i, r)
        for r in range(1, REPS)
        for i in dev_items(w16a.CODE_KINDS)
    ]
    return jobs


def xval_jobs(reps=None):
    reps = range(XVAL_REPS) if reps is None else reps
    return [("full", XVAL_MODEL, i, r) for r in reps for i in dev_items(("impact",))]


# ---------- analysis ----------
def outcomes(store, toolset, model, items, reps) -> dict[str, list[int]]:
    """item id -> [1/0 per run]; runs that are missing are left out."""
    out = {}
    for item in items:
        runs = []
        for rep in range(reps):
            r = store.get(key(toolset, model, item, rep))
            if r is not None:
                runs.append(int(grade(item, r["answer"], len(r["steps"]))["correct"]))
        out[item["id"]] = runs
    return out


def pct(x):
    return f"{100 * x:.0f}%"


def ci(pair):
    return f"[{pct(pair[0])}, {pct(pair[1])}]"


def part_b(lines, res, items, title):
    n_runs = min(len(v) for v in res.values())
    lines += [f"\n## {title}: 每次运行的正确率(dev {len(items)} 题)\n"]
    kinds = sorted({w16a._bucket(i) for i in items})
    header = "| 题型 | " + " | ".join(f"第 {r} 次" for r in range(n_runs)) + " | 极差 |"
    lines += [header, "|---|" + "---|" * (n_runs + 1)]
    for kind in kinds + ["合计"]:
        ids = [i["id"] for i in items if kind == "合计" or w16a._bucket(i) == kind]
        per_run = [sum(res[i][r] for i in ids) for r in range(n_runs)]
        lines.append(
            f"| {kind} | "
            + " | ".join(f"{c}/{len(ids)}" for c in per_run)
            + f" | {max(per_run) - min(per_run)} |"
        )
    stable_right = [i for i, v in res.items() if all(v)]
    stable_wrong = [i for i, v in res.items() if not any(v)]
    flaky = {i: v for i, v in res.items() if any(v) and not all(v)}
    lines += [
        f"\n- {n_runs} 次全对 {len(stable_right)} 题, 全错 {len(stable_wrong)} 题, **时对时错 {len(flaky)} 题**: "
        + ", ".join(f"{i}({sum(v)}/{len(v)})" for i, v in sorted(flaky.items())),
        f"- 全错: {', '.join(sorted(stable_wrong)) or '无'}",
        "\n| 题型 | pass@1 | pass@5 | pass^5 |",
        "|---|---|---|---|",
    ]
    for kind in kinds + ["合计"]:
        ids = [i["id"] for i in items if kind == "合计" or w16a._bucket(i) == kind]
        n = n_runs

        def avg(f, ids=ids, n=n):
            return sum(f(n, sum(res[i][:n])) for i in ids) / len(ids)

        five = n >= 5
        lines.append(
            f"| {kind} | {pct(avg(lambda n, c: c / n))} "
            f"| {pct(avg(lambda n, c: pass_at_k(n, c, 5))) if five else '-'} "
            f"| {pct(avg(lambda n, c: pass_hat_k(n, c, 5))) if five else '-'} |"
        )
    return flaky


def part_c(lines, res):
    ids = sorted(res)
    single = [res[i][0] for i in ids]
    rates = [sum(res[i]) / len(res[i]) for i in ids]
    lines += [
        "\n## 置信区间: 1 次运行 vs 5 次平均(full, dev 61 题, bootstrap 1 万次)\n",
        "| 用哪些运行 | 正确率 | 95% 区间 | 区间宽度 |",
        "|---|---|---|---|",
    ]
    for label, scores in (
        [("只用第 0 次(16a)", single)]
        + [
            (f"只用第 {r} 次", [res[i][r] for i in ids])
            for r in range(1, len(res[ids[0]]))
        ]
        + [("5 次平均(每题的通过率)", rates)]
    ):
        low, high = bootstrap_mean(scores)
        lines.append(
            f"| {label} | {pct(sum(scores) / len(scores))} | {ci((low, high))} | {pct(high - low)} |"
        )


def part_d(lines, full, noimp, code_ids):
    a = [sum(full[i]) / len(full[i]) for i in code_ids]
    b = [sum(noimp[i]) / len(noimp[i]) for i in code_ids]
    diff, low, high = paired_bootstrap(a, b)
    a0, b0 = [full[i][0] for i in code_ids], [noimp[i][0] for i in code_ids]
    d0, l0, h0 = paired_bootstrap(a0, b0)
    lines += [
        f"\n## 配对比较: no_impact - full(dev 的 {len(code_ids)} 道代码题)\n",
        "| 数据 | full | no_impact | 差 | 配对 95% 区间 | 不配对: 两边各自的区间 |",
        "|---|---|---|---|---|---|",
        (
            f"| 5 次平均 | {pct(statistics.mean(a))} | {pct(statistics.mean(b))} | {pct(diff)} | {ci((low, high))} "
            f"| {ci(bootstrap_mean(a))} vs {ci(bootstrap_mean(b))} |"
        ),
        (
            f"| 只用第 0 次 | {pct(statistics.mean(a0))} | {pct(statistics.mean(b0))} | {pct(d0)} | {ci((l0, h0))} "
            f"| {ci(bootstrap_mean(a0))} vs {ci(bootstrap_mean(b0))} |"
        ),
    ]
    sd5 = statistics.stdev([y - x for x, y in zip(a, b)])
    sd1 = statistics.stdev([y - x for x, y in zip(a0, b0)])
    lines += [
        "\n要分辨多大的差(80% 把握, 5% 显著性水平, 配对):\n",
        "| 题数 | 每题跑 1 次 | 每题跑 5 次取平均 |",
        "|---|---|---|",
    ]
    for n in (33, 61, 121, 250, 500):
        lines.append(f"| {n} | {pct(mde(sd1, n))} | {pct(mde(sd5, n))} |")
    lines.append(
        f"\n(逐题差的标准差: 1 次 {sd1:.2f}, 5 次平均 {sd5:.2f}; 用的是这两种配置之间的差, 换一对配置会不同)"
    )


def part_e(lines, store):
    items = dev_items(("impact",))
    res = outcomes(store, "full", XVAL_MODEL, items, XVAL_REPS)
    if not any(res.values()):
        lines.append("\n## 交叉验证: 还没跑\n")
        return
    scn = outcomes(store, "full", MODEL, items, REPS)
    n = min(len(v) for v in res.values())
    lines += [
        f"\n## 交叉验证: {XVAL_MODEL} vs {MODEL}(dev 的 {len(items)} 道 impact 题, full)\n",
        f"| 模型 | 运行次数 | 每次正确 | 全对 / 全错 / 时对时错 | pass@1 | pass^{XVAL_REPS} | 失败时平均 find_symbol 次数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, r, reps in ((MODEL, scn, REPS), (XVAL_MODEL, res, n)):
        per_run = [sum(r[i][k] for i in r) for k in range(reps)]
        fails = []
        for item in items:
            for rep in range(reps):
                rec = store.get(key("full", model, item, rep))
                if rec and not r[item["id"]][rep]:
                    fails.append(
                        sum(1 for s in rec["steps"] if s["name"] == "find_symbol")
                    )
        lines.append(
            f"| {model} | {reps} | {', '.join(f'{c}/{len(items)}' for c in per_run)} "
            f"| {sum(all(v) for v in r.values())} / {sum(not any(v) for v in r.values())} / "
            f"{sum(any(v) and not all(v) for v in r.values())} "
            f"| {pct(sum(sum(v) / reps for v in r.values()) / len(r))} "
            f"| {pct(sum(pass_hat_k(reps, sum(v), XVAL_REPS) for v in r.values()) / len(r))} "
            f"| {f'{statistics.mean(fails):.1f}' if fails else '-'}(失败 {len(fails)} 次) |"
        )


# (conclusion, week, k1, n1, k2, n2, what the notes said)
REVISIT = [
    ("13e 去掉 get_impact: ReAct vs P&E", "13e", 9, 10, 8, 10, "ReAct 更稳"),
    (
        "13g 宽任务无 get_impact: D vs A(SCNet)",
        "13g",
        9,
        12,
        4,
        12,
        "D 明显更好(notes 已写'样本小')",
    ),
    ("13g 宽任务无 get_impact: A vs F(SCNet)", "13g", 4, 12, 1, 12, "固定拆分最差"),
    (
        "12g 路由: llm_select vs embedding",
        "12g",
        12,
        12,
        9,
        12,
        "embedding 路由最容易错",
    ),
    ("15e qwen3:4b: generic vs 第一版", "15e", 23, 24, 17, 24, "笼统检查 17 → 23"),
    ("15e qwen3:4b: targeted vs 第一版", "15e", 21, 24, 17, 24, "针对性反馈 17 → 21"),
    ("15f 30% 工具故障: 自动重试 vs 不处理", "15f", 8, 8, 2, 8, "不处理 6/8 崩溃"),
]


def part_f(lines):
    lines += [
        "\n## 回看前几周的小样本结论(只有汇总数字, 当作两组独立的比例)\n",
        "| 结论 | 组 1 | 95% 区间 | 组 2 | 95% 区间 | Fisher 双侧 p | 当时的说法 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, _, k1, n1, k2, n2, said in REVISIT:
        p = fisher_two_sided(k1, n1, k2, n2)
        lines.append(
            f"| {label} | {k1}/{n1} | {ci(wilson(k1, n1))} | {k2}/{n2} | {ci(wilson(k2, n2))} | {p:.3f} | {said} |"
        )
    lines.append(
        "\n(15e 的两组是同一批题、同一个模型, 实际是配对的; 只有汇总数字时按独立比例算, 结果偏保守。7 个检验里按 0.05 看, "
        "就算都没有真实差别, 也有约 30% 的机会至少一个碰巧显著)"
    )


def report():
    store = load_all()
    items = dev_items()
    code = [i for i in items if i["kind"] in w16a.CODE_KINDS]
    full = outcomes(store, "full", MODEL, items, REPS)
    noimp = outcomes(store, "no_impact", MODEL, code, REPS)
    lines = [f"# 16b 统计: {MODEL}, dev, 每种配置 {REPS} 次\n"]
    part_b(lines, full, items, "full")
    part_b(lines, noimp, code, "no_impact")
    part_c(lines, full)
    part_d(lines, full, noimp, [i["id"] for i in code])
    part_e(lines, store)
    part_f(lines)
    tokens = defaultdict(int)
    own = {}
    for path in (STORE_PATH, XVAL_STORE_PATH):
        if path.exists():
            own.update(json.loads(path.read_text(encoding="utf-8")))
    for r in own.values():
        tokens[r["model"]] += r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
    errors = [k for k, r in own.items() if r.get("error")]
    lines.append(
        "\n本任务新跑的 token: "
        + ", ".join(f"{m} 约 {t / 1e4:.0f} 万" for m, t in tokens.items())
        + f"; 出错的运行 {len(errors)} 次 {errors[:5]}"
    )
    text = "\n".join(lines)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "pilot":
        run_jobs(
            [
                j
                for j in main_jobs()
                if j[2]["id"] == "imp11" and j[3] == 1 and j[0] == "full"
            ]
        )
    elif cmd == "run":
        run_jobs(main_jobs())
        report()
    elif cmd == "xval_pilot":
        run_jobs(
            [j for j in xval_jobs() if j[2]["id"] == "imp11" and j[3] == 0],
            margin=1.3,
            path=XVAL_STORE_PATH,
        )
    elif cmd == "xval":
        # 500K free tokens and one impact run costs about 8K on doubao: run the reps one by one
        # (e.g. "xval 0 1", then "xval 2" after checking the balance)
        reps = [int(r) for r in sys.argv[2:]] or range(XVAL_REPS)
        run_jobs(xval_jobs(reps), margin=1.3, path=XVAL_STORE_PATH)
        report()
    else:
        report()


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. "重复运行 5 次"和"bootstrap 重抽题目"各回答的是什么问题? 为什么两者都要?
# 2. 16a 只跑 1 次时 full 是 52/61。现在看, 这个数字该怎么写才不误导人?
# 3. 为什么配对比较比"看两个置信区间重不重叠"灵敏? 什么情况下不能配对?
# 4. 一个 Agent 的 pass@1 是 80%, 它的 pass^5 可能是多少? 什么场景该看 pass^5 而不是 pass@1?
# 5. 第 13 周"去掉 get_impact 后 ReAct 9/10、P&E 8/10"——现在你会怎么写这条结论?
