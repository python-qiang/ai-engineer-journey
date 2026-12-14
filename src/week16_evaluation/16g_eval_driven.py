"""
16g 评估驱动迭代: 一键评估、回归门槛、基线 vs 改进版、自动优化 prompt

基于: 16a 的评估集和评分器、16b 的统计(配对比较、pass^k、"121 题只能分辨约 10 个百分点")、16e 的失败分析
(impact 题"调了 get_impact、没查定义位置"); 第 9 周 05b 的 DSPy 入门(这里用 DSPy 3.5 依赖的 gepa 包)。

为什么做:
前 6 个任务回答了"拿什么考、考出来的分能信多少、裁判准不准"。这一步把它们串成工程流程: 改一处 → 跑评估 → 和基线配对比较 →
回归题必须全过 → 再决定要不要这个改动。同时回收两件前几周留下的事: 北极星第 5 项(调用图工具到底有没有用)、GEPA 自动优化 prompt。

需要掌握的:
1. 一键评估脚本(eval.py): 只跑缓存里没有的、每个配置一个结果文件、输出带区间的报告; --gate 让回归题有一次没过就失败(可以接进 CI)
2. 基线 vs 当前版本: 同一批题配对比较, 先在 dev 上决定, 最后只在 test 上跑一次确认(test 不参与任何决定)
3. 消融实验(ablation: 一次只去掉 / 只加一个改动, 看各自的贡献): v2 = 改 prompt + 改工具, 分别只开一个, 看是哪个起作用
4. 北极星第 5 项: 同一批代码题, 有调用图工具(full) / 只有 get_callers 等(no_impact) / 只能读源码(no_graph) / 只能查文档(docs_only)
5. GEPA(反思式 prompt 进化): 用评分器的反馈(哪些方法漏了行号)让模型读失败案例、改写 prompt, 保留在验证集上更好的版本;
   和"人看了失败后手改 prompt"比, 在没见过的 test 题上谁更好

不需要关心的:
- GEPA 的 Pareto 前沿和合并策略的细节; CI 平台的配置(这里用 pytest + 缓存模拟)

练习(都已实现, 读代码 + 看报告):
- Part A 消融: v1 / v2_prompt / v2_tool / v2 在 dev 61 题上各跑 3 次, 和 v1 配对比较; 回归门槛
- Part B 北极星第 5 项: v1 在 dev 的 33 道代码题上, full / no_impact / no_graph / docs_only 各 3 次
- Part C GEPA: 在 dev 的 17 道 impact 题上优化 system prompt(预算 100 次 Agent 运行)
- Part D test: v1、选出来的 v2 版本、GEPA 版本, 在 test 60 题上各跑 3 次(第一次碰 test)
- 交叉验证: doubao-seed-2.1-turbo 在 SCNet 答错过的 12 道 dev impact 题上跑 v1 / v2_prompt 各 1 次
- CI: test_eval_gate.py 只读缓存检查回归门槛
- 运行: python 16g_eval_driven.py dev | toolsets | xval | gepa_pilot | gepa | test | report
- 结果(notes §7): dev 上 v2_prompt / v2_tool / v2 都比 v1 高 10-11 个点(彼此分不开), 改工具的 impact 题 token 少 40%;
  test 上 v1 88% → v2_prompt 96%(+7, [+3, +12]), GEPA 98%(和 v2_prompt 分不开); 代码题 full 78% / 只读代码 45% / 只查文档 14%;
  GEPA 第一次因为 adapter 少了 propose_new_texts 属性白跑了 100 次; 评分器又修了 4 处漏判, 16a-16e 的数字已重算

提示:
- 结果在 devenv_temp/test_results/week16/eval/ 和 16g_*.md; GEPA 选出的 prompt 存在 data/gepa_prompt.txt(进仓库)
"""

import importlib
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week16_evaluation import eval as ev
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade
from week16_evaluation.product import PRODUCT_SYSTEM, build_product, run_product

w16a = importlib.import_module("week16_evaluation.16a_product_eval_set")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week16"
REPORT_PATH = RESULTS_DIR / "16g_eval_driven.md"
GEPA_PROMPT = HERE / "data" / "gepa_prompt.txt"
GEPA_LOG = RESULTS_DIR / "16g_gepa_log.json"
GEPA_DIR = RESULTS_DIR / "16g_gepa_run"
MODEL = "scnet/SCNet-Max"
REPS = 3
VERSIONS = ["v1", "v2_prompt", "v2_tool", "v2"]
TOOLSETS = ["full", "no_impact", "no_graph", "docs_only"]
GEPA_BUDGET = 100
_lock = threading.Lock()


# ---------- Part A / B / D ----------
def part_dev():
    for version in VERSIONS:
        ev.evaluate(version, "full", MODEL, "dev", REPS)


def part_toolsets():
    for toolset in TOOLSETS:
        ev.evaluate("v1", toolset, MODEL, "dev", REPS, kinds=w16a.CODE_KINDS)


def part_test(versions):
    for version in versions:
        ev.evaluate(version, "full", MODEL, "test", REPS)


# first try: doubao-seed-2.1-turbo on 12 questions; its free quota ran out after the v1 runs (8K per run, twice the
# estimate) and every v2_prompt run got 429. The paired check moved to deepseek-v4.1-flash (about 110K left) on the
# 5 impact questions SCNet v1 got right least often
XVAL_MODEL = "ark/deepseek-v4.1-flash"
XVAL_IDS = ["imp03", "imp05", "imp18", "imp26", "imp27"]


def part_xval():
    items = [i for i in load_eval_set("dev") if i["id"] in XVAL_IDS]
    for version in ("v1", "v2_prompt"):
        ev.run_missing(version, "full", XVAL_MODEL, items, 1)


# ---------- Part C: GEPA ----------
def feedback(item, record) -> tuple[float, str]:
    """Score = location recall (names are almost always right, 16a), feedback = what the grader saw."""
    g = grade(item, record["answer"], len(record["steps"]))
    tools = ", ".join(s["name"] for s in record["steps"]) or "没有调用工具"
    if g["correct"]:
        return 1.0, f"正确。工具调用: {tools}"
    missing_loc = [
        q for q in item["affected"] if item["affected"][q] not in record["answer"]
    ]
    parts = [f"错误。工具调用: {tools}。"]
    if g.get("missing"):
        parts.append(f"漏掉的受影响方法: {g['missing'][:8]}。")
    if missing_loc:
        parts.append(
            f"没有给出定义行号的方法({len(missing_loc)}/{len(item['affected'])}): {missing_loc[:8]}。"
        )
    if g["fabricated"]:
        parts.append(f"编造的名字: {g['fabricated'][:5]}。")
    if g["bad_locations"]:
        parts.append(f"不存在的行号: {g['bad_locations'][:5]}。")
    return float(g.get("location_recall", 0.0)) * 0.9, "".join(parts)


class ProductAdapter:
    """GEPA adapter: the candidate is the product's system prompt, one rollout = one agent run on one impact question."""

    # None = use GEPA's default reflective proposer. The first run left this out: GEPA reads the attribute, every
    # reflection step failed with AttributeError, and the whole budget of 100 runs only re-scored the seed prompt
    propose_new_texts = None

    def __init__(self, log: list):
        self.log = log

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch

        graph = build_product(MODEL, "full", system=candidate["system_prompt"])

        def one(item):
            try:
                record = run_product(graph, item["question"])
            except Exception as exc:  # noqa: BLE001 - GEPA wants a score, not an exception
                record = {"answer": "", "steps": [], "error": str(exc)[:200]}
            score, text = feedback(item, record)
            with _lock:
                self.log.append(
                    {
                        "prompt_hash": hash(candidate["system_prompt"]) % 10**8,
                        "id": item["id"],
                        "score": score,
                        "tokens": record.get("prompt_tokens", 0)
                        + record.get("completion_tokens", 0),
                    }
                )
            return record, score, text

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(one, batch))
        return EvaluationBatch(
            outputs=[r for r, _, _ in results],
            scores=[s for _, s, _ in results],
            trajectories=[
                {"item": item, "answer": r["answer"], "feedback": t}
                for item, (r, _, t) in zip(batch, results)
            ]
            if capture_traces
            else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        rows = [
            {
                "Inputs": t["item"]["question"],
                "Generated Outputs": t["answer"][:1500],
                "Feedback": t["feedback"],
            }
            for t in eval_batch.trajectories
        ]
        return {name: rows for name in components_to_update}


def reflection_lm(prompt) -> str:
    llm = chat_model(MODEL, thinking=False)
    messages = (
        prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    )
    return llm.invoke(messages).content


def part_gepa(budget: int = GEPA_BUDGET):
    import gepa

    items = [i for i in load_eval_set("dev") if i["kind"] == "impact"]
    rng = random.Random(16)
    rng.shuffle(items)
    train, val = items[:9], items[9:]
    ensure_quota({MODEL: budget * 9_000 + 30 * 3_000}, margin=1.3)
    log: list = []
    result = gepa.optimize(
        seed_candidate={"system_prompt": PRODUCT_SYSTEM},
        trainset=train,
        valset=val,
        adapter=ProductAdapter(log),
        reflection_lm=reflection_lm,
        max_metric_calls=budget,
        reflection_minibatch_size=3,
        run_dir=str(GEPA_DIR),
        seed=16,
    )
    best = result.best_candidate["system_prompt"]
    GEPA_PROMPT.write_text(best, encoding="utf-8")
    GEPA_LOG.write_text(
        json.dumps(
            {
                "val_scores": list(result.val_aggregate_scores),
                "n_candidates": len(result.candidates),
                "best_idx": result.best_idx,
                "rollouts": log,
                "train_ids": [i["id"] for i in train],
                "val_ids": [i["id"] for i in val],
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"candidates {len(result.candidates)}, val scores {result.val_aggregate_scores}, best {result.best_idx}"
    )


# ---------- report ----------
def report():
    lines = ["# 16g 评估驱动迭代\n", "## A. 消融(dev 61 题, 每题 3 次, 和 v1 配对)\n"]
    for version in VERSIONS:
        out = ev.evaluate(
            version,
            "full",
            MODEL,
            "dev",
            REPS,
            cache_only=True,
            baseline=None if version == "v1" else "v1",
        )
        lines += [out["text"], ""]
    lines += ["\n## B. 北极星第 5 项: 工具配置(v1, dev 33 道代码题, 每题 3 次)\n"]
    for toolset in TOOLSETS:
        out = ev.evaluate(
            "v1", toolset, MODEL, "dev", REPS, kinds=w16a.CODE_KINDS, cache_only=True
        )
        total = out["summary"].get("合计", {})
        lines.append(
            f"- {toolset}: pass@1 {total.get('pass1', 0):.0%}, pass^3 {total.get('pass_hat_k', 0):.0%}"
        )
    if GEPA_LOG.exists():
        log = json.loads(GEPA_LOG.read_text(encoding="utf-8"))
        lines += [
            "\n## C. GEPA\n",
            f"- 候选 prompt {log['n_candidates']} 个; 验证集得分 {[round(x, 2) for x in log['val_scores']]}; 选第 {log['best_idx']} 个",
            f"- Agent 运行 {len(log['rollouts'])} 次, token 约 {sum(r['tokens'] for r in log['rollouts']) / 1e4:.0f} 万",
        ]
    items = [i for i in load_eval_set("dev") if i["id"] in XVAL_IDS]
    if ev.store_path("v2_prompt", "full", XVAL_MODEL).exists():
        a = ev.outcomes("v1", "full", XVAL_MODEL, items, 1)
        b = ev.outcomes("v2_prompt", "full", XVAL_MODEL, items, 1)
        lines += [
            f"\n## 交叉验证: {XVAL_MODEL}, dev 上 SCNet v1 答错过的 {len(items)} 道 impact 题, 各 1 次\n",
            f"- v1 {sum(sum(v) for v in a.values())}/{len(items)}, v2_prompt {sum(sum(v) for v in b.values())}/{len(items)}",
        ] + ev.compare(a, b, items)
    lines += ["\n## D. test(第一次碰 test 题)\n"]
    for version in ("v1", "v2_prompt", "gepa"):
        path = ev.store_path(version, "full", MODEL)
        if version != "v1" and not path.exists():
            continue
        out = ev.evaluate(
            version,
            "full",
            MODEL,
            "test",
            REPS,
            cache_only=True,
            baseline=None if version == "v1" else "v1",
        )
        lines += [out["text"], ""]
    text = "\n".join(lines)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "dev":
        part_dev()
    elif cmd == "toolsets":
        part_toolsets()
    elif cmd == "xval":
        part_xval()
    elif cmd == "gepa_pilot":
        # a tiny budget first: does a reflection step produce a new prompt at all?
        part_gepa(budget=20)
    elif cmd == "gepa":
        part_gepa()
    elif cmd == "test":
        part_test(
            sys.argv[2].split(",") if len(sys.argv) > 2 else ["v1", "v2_prompt", "gepa"]
        )
    else:
        report()


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 判断一个改动"没有让系统变差", 要看哪几样? 只看合计分数会漏掉什么?
# 2. 为什么要做消融(只改 prompt / 只改工具 / 都改)? 这次消融告诉了你什么?
# 3. dev 上已经看到 +11 个点, 为什么还要在 test 上跑一次? test 能不能拿来再挑一次版本?
# 4. GEPA 写出的 prompt 里引用了评分器的反馈原话。这有什么好处、有什么风险?
# 5. 只能查文档的配置在代码题上只有 14%。它答对的是哪类题? 这说明了什么?
