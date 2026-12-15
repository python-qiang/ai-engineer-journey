"""
19f PR 影响报告: "哪些测试会跑到这个函数"的静态预测, 用真实覆盖率当 ground truth(标准答案)来量

    先按 19f_pr_report.md 的"提示"跑一遍 httpx 的测试 + coverage, 导出 19f_httpx_coverage.json, 再:
    cd src && python week19_integration/19f_testmap_eval.py [locals] [starlette]
    (locals: 测试代码里"由构造函数赋值一次的局部变量"有类型; starlette: 换成第二个仓库, 设计时没看过)

标准答案: 测试 T 执行过函数 F 函数体里的任意一行 -> T 覆盖 F(def 那一行在导入时执行, 不算)。
预测: 从测试函数出发沿调用图走, 能走到 F -> 预测 T 覆盖 F。两种强度: 只走 confirmed 边 / confirmed + inferred。
函数按限定名的哈希分成 dev / test 两半: 改进调用图时只看 dev, test 最后看一次。
每个函数算 precision(预测的测试里真的跑到它的比例) / recall(真的跑到它的测试里被预测出来的比例), 取平均;
再看"没有测试覆盖"的判断: 预测为 0 个测试的函数, 实际是不是也没有测试跑到。
"""

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "codebase-intel"))

from codebase_intel.domain.callgraph import CONFIRMED, CallGraph
from codebase_intel.domain.testmap import LIKELY, TestMap, coverage_map

RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
REPOS = ROOT / "devenv_temp" / "references" / "repos"


def split_of(qualname: str) -> str:
    return (
        "dev" if int(hashlib.sha256(qualname.encode()).hexdigest(), 16) % 2 else "test"
    )


def ground_truth(graph: CallGraph, coverage: dict) -> dict[str, set[str]]:
    executed = coverage_map(graph, coverage)
    package = graph.package_dir.name
    return {q: executed.get(q, set()) for q in graph.defs if q.split(".")[0] == package}


def score(predicted: dict, truth: dict, funcs: list[str]) -> dict:
    precision, recall, both_empty, said_untested, untested_right = [], [], 0, 0, 0
    for f in funcs:
        p, t = predicted.get(f, set()), truth[f]
        if p:
            precision.append(len(p & t) / len(p))
        if t:
            recall.append(len(p & t) / len(t))
        if not p:
            said_untested += 1
            untested_right += not t
        both_empty += not p and not t
    covered = [f for f in funcs if truth[f]]
    return {
        "functions": len(funcs),
        "covered_by_some_test": len(covered),
        "precision": round(statistics.mean(precision), 3) if precision else None,
        "recall": round(statistics.mean(recall), 3) if recall else None,
        "functions_with_any_hit": sum(
            bool(predicted.get(f, set()) & truth[f]) for f in covered
        ),
        "predicted_untested": said_untested,
        "predicted_untested_really_untested": untested_right,
        "mean_predicted_tests": round(
            statistics.mean(len(predicted.get(f, ())) for f in funcs), 1
        ),
        "mean_true_tests": round(statistics.mean(len(truth[f]) for f in funcs), 1),
    }


def main():
    name = "starlette" if "starlette" in sys.argv[1:] else "httpx"
    repo = (
        REPOS / {"httpx": "httpx-0.29.0", "starlette": "encode-starlette-1.10.0"}[name]
    )
    coverage = json.loads((RESULTS / f"19f_{name}_coverage.json").read_text())
    graph = CallGraph(
        repo / name,
        extra_dirs=(repo / "tests",),
        infer_locals=("tests",) if "locals" in sys.argv[1:] else (),
    )
    tm = TestMap(graph)
    truth = ground_truth(graph, coverage)
    covered_tests = {t for ts in truth.values() for t in ts}
    print(
        f"package functions {len(truth)}, test functions in graph {len(tm.tests)}, "
        f"tests seen by coverage {len(covered_tests)}, of them in graph {len(covered_tests & set(tm.tests))}"
    )
    out = {}
    for name, labels in (("confirmed", (CONFIRMED,)), ("likely", LIKELY)):
        predicted = tm.tests_reaching(labels)
        for split in ("dev", "test"):
            funcs = sorted(f for f in truth if split_of(f) == split)
            out[f"{name}/{split}"] = score(predicted, truth, funcs)
            print(name, split, out[f"{name}/{split}"], flush=True)
    label = "_".join(sys.argv[1:]) or "baseline"
    (RESULTS / f"19f_testmap_{label}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
