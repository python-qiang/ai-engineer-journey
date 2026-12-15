"""
run.py - 产品评估: 跑评估集(缺的才跑)、按题型出 pass@1 / 区间 / pass^k、和另一个版本做配对比较、回归门槛

    python -m evals.run --version v2 --split dev --reps 3                 只用已有记录出报告(不花钱)
    python -m evals.run --version v2 --split dev --reps 3 --run           先把缺的记录跑出来(花 token)
    python -m evals.run ... --baseline v1                                 和另一个版本做配对比较
    python -m evals.run ... --gate                                        回归题有一次没过就返回 1

记录存在 evals/results/(进仓库): 每个 (版本, 工具配置, 模型) 一个文件, 只存评分要用的字段
(回答全文、工具调用次数、token), 完整的工具调用轨迹不存。几个进程同时跑时各写各的文件。
"""

import argparse
import json
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from codebase_intel.agent.product import build_product, run_product

from .graders import grade
from .stats import bootstrap_mean, paired_bootstrap, pass_hat_k

EVALS = Path(__file__).resolve().parent
EVAL_SET = EVALS / "data" / "product_eval.json"
RESULTS = Path(os.environ.get("CODEBASE_INTEL_EVAL_DIR", EVALS / "results"))
WORKERS = 4
_lock = threading.Lock()


def load_eval_set(split: str | None = None) -> list[dict]:
    items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    return [i for i in items if split is None or i["split"] == split]


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", text)


def store_path(version, toolset, model) -> Path:
    return RESULTS / f"runs_{version}_{toolset}_{_safe(model)}.json"


def compact(record: dict) -> dict:
    """The fields grading and the report need; the trajectory stays out of the repository."""
    return {
        "answer": record.get("answer", ""),
        "n_tool_calls": len(record.get("steps", [])),
        "prompt_tokens": record.get("prompt_tokens", 0),
        "completion_tokens": record.get("completion_tokens", 0),
        **({"error": record["error"]} if record.get("error") else {}),
    }


def load_runs(version, toolset, model) -> dict:
    """qid:rep -> compact record."""
    path = store_path(version, toolset, model)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_missing(version, toolset, model, items, reps):
    path = store_path(version, toolset, model)
    own = load_runs(version, toolset, model)
    todo = [(i, r) for r in range(reps) for i in items if f"{i['id']}:{r}" not in own]
    if not todo:
        return
    graph = build_product(model, toolset, version=version)

    def one(job):
        item, rep = job
        try:
            record = compact(run_product(graph, item["question"]))
        except Exception as exc:  # noqa: BLE001 - recorded and reported
            record = {"answer": "", "error": f"{type(exc).__name__}: {exc}"[:300]}
        with _lock:
            own[f"{item['id']}:{rep}"] = {**record, "model": model}
            RESULTS.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(own, ensure_ascii=False, indent=1, sort_keys=True),
                encoding="utf-8",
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
                res.append(int(grade(item, r["answer"], r["n_tool_calls"])["correct"]))
        out[item["id"]] = res
    return out


def tokens(version, toolset, model, items, reps) -> float:
    runs = load_runs(version, toolset, model)
    ids = {i["id"] for i in items}
    vals = [
        r["prompt_tokens"] + r["completion_tokens"]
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
    version, toolset, model, split, reps, kinds=None, run=False, baseline=None
) -> dict:
    items = [i for i in load_eval_set(split) if kinds is None or i["kind"] in kinds]
    if run:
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
    return {
        "text": "\n".join(lines),
        "summary": summary,
        "gate_failed": failed,
        "outcomes": res,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v2")
    p.add_argument("--toolset", default="full")
    p.add_argument("--model", default="scnet/SCNet-Max")
    p.add_argument("--split", default="dev")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--kinds", default=None, help="comma-separated, e.g. impact,dynamic")
    p.add_argument(
        "--run", action="store_true", help="run missing records (spends tokens)"
    )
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
        run=a.run,
        baseline=a.baseline,
    )
    print(out["text"])
    if a.gate and out["gate_failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
