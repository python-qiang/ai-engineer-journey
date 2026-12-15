"""
19f PR 影响报告: 只跑报告列出的测试, 能不能抓住改动引入的 bug(变异测试 mutation testing)

    cd src && python week19_integration/19f_mutation.py [n]

在 httpx 的副本(devenv_temp/sandboxes/19f-httpx, 不动原来的 clone)里, 挑 n 个函数(默认 20, 只从 test 那一半里挑,
按限定名的哈希排序, 不手挑), 每次在一个函数体的第一句前插入 `raise RuntimeError("mutation")`, 然后分别跑:
  coverage  报告里"覆盖率数据"列出的测试(执行过这个函数的测试)
  static    报告里"调用图"列出的测试(没有覆盖率数据时报告给的列表)
  full      全部测试(看这个 bug 到底能不能被现有测试抓到)
记: 每种跑了多少个测试、用了几秒、有没有测试因此失败(和不改代码时的失败比, 只算新的失败)。
测试在 devenv_temp/httpx-testenv 里跑(它装了 httpx 的测试依赖); `python -m pytest` 从副本目录启动, 导入的是副本里的 httpx。
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "codebase-intel"))

from codebase_intel.domain.callgraph import CallGraph
from codebase_intel.domain.pr_report import pytest_ids
from codebase_intel.domain.testmap import coverage_map, with_tests

RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
SOURCE = ROOT / "devenv_temp" / "references" / "repos" / "httpx-0.29.0"
SANDBOX = ROOT / "devenv_temp" / "sandboxes" / "19f-httpx"
PYTHON = ROOT / "devenv_temp" / "httpx-testenv" / ".venv" / "bin" / "python"
FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)


def h(q: str) -> int:
    return int(hashlib.sha256(q.encode()).hexdigest(), 16)


def run_tests(ids: list[str] | None) -> dict:
    """ids None = the whole suite. Returns the failing node ids (parametrized cases folded to the function)."""
    args = [
        str(PYTHON),
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-rfE",
        "-m",
        "not network",
    ]
    args += ids if ids is not None else ["tests"]
    start = time.perf_counter()
    r = subprocess.run(
        args, cwd=SANDBOX, capture_output=True, text=True, timeout=1800, check=False
    )
    failed = {m.split("[")[0] for m in FAILED.findall(r.stdout)}
    summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    return {
        "seconds": round(time.perf_counter() - start, 1),
        "failed": sorted(failed),
        "summary": summary,
    }


def mutate(path: Path, node) -> str:
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    body = node.body
    first = body[1] if len(body) > 1 and _is_docstring(body[0]) else body[0]
    indent = " " * first.col_offset
    lines.insert(first.lineno - 1, f'{indent}raise RuntimeError("mutation")\n')
    path.write_text("".join(lines), encoding="utf-8")
    return original


def mutable(node) -> bool:
    """A statement to put the raise before, on its own line (not `def f(): return 1`, not only a docstring)."""
    body = node.body
    first = body[1] if len(body) > 1 and _is_docstring(body[0]) else body[0]
    return (
        not (len(body) == 1 and _is_docstring(body[0])) and first.lineno > node.lineno
    )


def _is_docstring(stmt) -> bool:
    import ast

    return (
        isinstance(stmt, ast.Expr)
        and isinstance(getattr(stmt, "value", None), ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    shutil.copytree(SOURCE, SANDBOX, ignore=shutil.ignore_patterns(".git"))
    probe = subprocess.run(
        [str(PYTHON), "-c", "import httpx; print(httpx.__file__)"],
        cwd=SANDBOX,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert probe.startswith(str(SANDBOX)), probe

    graph = CallGraph(SANDBOX / "httpx")
    covered = coverage_map(
        graph, json.loads((RESULTS / "19f_httpx_coverage.json").read_text())
    )
    static = with_tests(graph, SANDBOX / "tests").tests_reaching()
    pool = sorted(
        (
            q
            for q in graph.defs
            if h(q) % 2 == 0 and q in covered and mutable(graph.defs[q].node)
        ),
        key=h,
    )[:n]

    baseline = run_tests(None)
    print("baseline", baseline["summary"], baseline["failed"], flush=True)
    out = {"baseline": baseline, "functions": {}}
    for q in pool:
        d = graph.defs[q]
        path = SANDBOX / d.path
        # what the selection costs in CI when nothing breaks (a run full of failures is slower)
        clean = run_tests(pytest_ids(sorted(covered[q])))["seconds"]
        original = mutate(path, d.node)
        try:
            row = {"location": f"{d.path}:{d.lineno}", "coverage_clean_seconds": clean}
            for name, tests in (
                ("coverage", covered.get(q, set())),
                ("static", static.get(q, set())),
                ("full", None),
            ):
                if tests is not None and not tests:
                    row[name] = {"tests": 0, "caught": False, "seconds": 0}
                    continue
                r = run_tests(None if tests is None else pytest_ids(sorted(tests)))
                new = sorted(set(r["failed"]) - set(baseline["failed"]))
                row[name] = {
                    "tests": len(tests) if tests is not None else "all",
                    "caught": bool(new),
                    "new_failures": len(new),
                    "seconds": r["seconds"],
                }
        finally:
            path.write_text(original, encoding="utf-8")
        out["functions"][q] = row
        print(q, json.dumps(row), flush=True)
        (RESULTS / "19f_mutation.json").write_text(json.dumps(out, indent=1))
    rows = list(out["functions"].values())
    for name in ("coverage", "static", "full"):
        caught = sum(r[name]["caught"] for r in rows)
        secs = sum(r[name]["seconds"] for r in rows)
        print(f"{name:9} caught {caught}/{len(rows)}  total {secs:.0f} s")


if __name__ == "__main__":
    main()
