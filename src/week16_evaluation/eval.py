"""
eval.py - 产品评估一键脚本(16g)

    python eval.py --version v2 --split dev --reps 3            跑(缺的才跑, 有缓存的不重跑)并出报告
    python eval.py --version v2 --split dev --reps 3 --cache-only   只用缓存出报告(CI 里用, 不花钱)
    python eval.py ... --baseline v1                          和另一个版本做配对比较
    python eval.py ... --gate                                 回归题(suite=regression)有一次没过就返回 1

每个 (版本, 工具配置, 模型) 一个结果文件, 可以同时开几个进程跑不同配置(16b 的教训: 两个进程写同一个文件会互相覆盖)。
v1 + full + SCNet-Max 的记录直接读 16a / 16b 已有的(同一个系统, 不重跑)。
"""

import argparse
import importlib
import json
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from framework.eval_stats import bootstrap_mean, paired_bootstrap, pass_hat_k
from framework.free_models import ensure_quota
from framework.providers import split as split_model
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade
from week16_evaluation.product import build_product, run_product

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "devenv_temp" / "test_results" / "week16" / "eval"
EST = {
    "impact": 6_000,  # 16b: SCNet about 5K, doubao 3.8K
    "dynamic": 12_000,
    "nonexistent": 10_000,
    "regression": 18_000,
    "doc_qa": 18_000,
}
WORKERS = 4
_lock = threading.Lock()


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", text)


def store_path(version, toolset, model) -> Path:
    return OUT_DIR / f"runs_{version}_{toolset}_{_safe(model)}.json"


def load_runs(version, toolset, model) -> dict:
    """qid:rep -> record. v1 / full / SCNet also reads 16a / 16b's records."""
    runs = {}
    if version == "v1":
        w16b = importlib.import_module("week16_evaluation.16b_statistics")
        for key, r in w16b.load_all().items():
            t, m, qid, rep = key.split(":")
            if t == toolset and m == model:
                runs[f"{qid}:{rep}"] = r
    path = store_path(version, toolset, model)
    if path.exists():
        runs.update(json.loads(path.read_text(encoding="utf-8")))
    return runs


def run_missing(version, toolset, model, items, reps):
    runs = load_runs(version, toolset, model)
    todo = [(i, r) for r in range(reps) for i in items if f"{i['id']}:{r}" not in runs]
    if not todo:
        return
    if ":" not in model:
        ensure_quota({model: sum(EST[i["kind"]] for i, _ in todo)}, margin=1.3)
    path = store_path(version, toolset, model)
    own = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    graph = build_product(model, toolset, version=version)

    def one(job):
        item, rep = job
        try:
            record = run_product(graph, item["question"])
        except Exception as exc:  # noqa: BLE001 - recorded and reported
            record = {
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "answer": "",
                "steps": [],
            }
        record.update(
            version=version,
            toolset=toolset,
            model=model,
            provider=split_model(model)[0].name if ":" not in model else "ollama",
        )
        with _lock:
            own[f"{item['id']}:{rep}"] = record
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(own, ensure_ascii=False, indent=1), encoding="utf-8"
            )

    print(f"running {len(todo)}: {version} / {toolset} / {model}", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, todo))


def bucket(item):
    if item["kind"] == "impact":
        return f"impact/{item['tier']}"
    if item["kind"] == "doc_qa":
        return "doc_qa/unanswerable" if not item["evidence"] else "doc_qa/answerable"
    if item["kind"] == "regression":
        return f"regression/{item['grader']}"
    return item["kind"]


def outcomes(version, toolset, model, items, reps) -> dict[str, list[int]]:
    runs = load_runs(version, toolset, model)
    out = {}
    for item in items:
        res = []
        for rep in range(reps):
            r = runs.get(f"{item['id']}:{rep}")
            if r is not None and not r.get("error"):
                res.append(int(grade(item, r["answer"], len(r["steps"]))["correct"]))
        out[item["id"]] = res
    return out


def tokens(version, toolset, model, items, reps) -> float:
    runs = load_runs(version, toolset, model)
    ids = {i["id"] for i in items}
    vals = [
        r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
        for k, r in runs.items()
        if k.split(":")[0] in ids and int(k.split(":")[1]) < reps and not r.get("error")
    ]
    return sum(vals) / len(vals) if vals else 0.0


def summarize(name, res, items, reps, tok) -> tuple[list[str], dict]:
    lines = [
        f"## {name}\n",
        f"每题 {reps} 次; 平均每次 {tok / 1e3:.1f}K token\n",
        "| 题型 | 题数 | pass@1 | 95% 区间 | pass^k |",
        "|---|---|---|---|---|",
    ]
    by = defaultdict(list)
    for item in items:
        by[bucket(item)].append(item["id"])
    by["合计"] = [i["id"] for i in items]
    summary = {}
    for b, ids in sorted(by.items(), key=lambda kv: (kv[0] == "合计", kv[0])):
        ids = [i for i in ids if res[i]]
        rates = [sum(res[i]) / len(res[i]) for i in ids]
        if not rates:
            continue
        k = min(len(res[i]) for i in ids)
        low, high = bootstrap_mean(rates)
        hat = sum(pass_hat_k(len(res[i]), sum(res[i]), k) for i in ids) / len(ids)
        mean = sum(rates) / len(rates)
        summary[b] = {
            "n": len(ids),
            "pass1": mean,
            "ci": [low, high],
            "pass_hat_k": hat,
            "k": k,
        }
        lines.append(
            f"| {b} | {len(ids)} | {mean:.0%} | [{low:.0%}, {high:.0%}] | {hat:.0%} |"
        )
    return lines, summary


def gate(res, items) -> list[str]:
    """Regression questions that failed at least once."""
    return [
        i["id"]
        for i in items
        if i["suite"] == "regression" and res[i["id"]] and not all(res[i["id"]])
    ]


def compare(res_a, res_b, items) -> list[str]:
    ids = [i["id"] for i in items if res_a[i["id"]] and res_b[i["id"]]]
    a = [sum(res_a[i]) / len(res_a[i]) for i in ids]
    b = [sum(res_b[i]) / len(res_b[i]) for i in ids]
    diff, low, high = paired_bootstrap(a, b)
    better = [i for i, x, y in zip(ids, a, b) if y > x]
    worse = [i for i, x, y in zip(ids, a, b) if y < x]
    return [
        f"\n配对比较({len(ids)} 题): 差 {diff:+.0%}, 95% 区间 [{low:+.0%}, {high:+.0%}]",
        f"- 变好的题 {len(better)}: {better[:15]}",
        f"- 变差的题 {len(worse)}: {worse[:15]}",
    ]


def evaluate(
    version, toolset, model, split, reps, kinds=None, cache_only=False, baseline=None
) -> dict:
    items = [i for i in load_eval_set(split) if kinds is None or i["kind"] in kinds]
    if not cache_only:
        run_missing(version, toolset, model, items, reps)
    res = outcomes(version, toolset, model, items, reps)
    lines, summary = summarize(
        f"{version} / {toolset} / {model} / {split}",
        res,
        items,
        reps,
        tokens(version, toolset, model, items, reps),
    )
    failed = gate(res, items)
    lines.append(
        f"\n回归门槛: {'通过' if not failed else '没通过: ' + ', '.join(failed)}"
    )
    if baseline:
        base = outcomes(baseline, toolset, model, items, reps)
        lines += [f"\n和 {baseline} 比:"] + compare(base, res, items)
    text = "\n".join(lines)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{version}_{toolset}_{_safe(model)}_{split}"
    (OUT_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    (OUT_DIR / f"{name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return {"text": text, "summary": summary, "gate_failed": failed, "outcomes": res}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v1")
    p.add_argument("--toolset", default="full")
    p.add_argument("--model", default="scnet/SCNet-Max")
    p.add_argument("--split", default="dev")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--kinds", default=None, help="comma-separated, e.g. impact,dynamic")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--baseline", default=None)
    p.add_argument("--gate", action="store_true")
    a = p.parse_args()
    out = evaluate(
        a.version,
        a.toolset,
        a.model,
        a.split,
        a.reps,
        kinds=a.kinds.split(",") if a.kinds else None,
        cache_only=a.cache_only,
        baseline=a.baseline,
    )
    print(out["text"])
    if a.gate and out["gate_failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
