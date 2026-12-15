"""
pr_report.py - command line for the PR impact report (19f); the GitHub Action (19g) calls this

    python -m codebase_intel.pr_report --repo . --package httpx --diff change.diff [--coverage cov.json] [--json]
    git diff origin/main... | python -m codebase_intel.pr_report --repo . --package httpx --diff -

No model and no API key: it parses the repository, maps the diff to functions, walks the call graph and (with
--coverage, from export_coverage.py) lists the tests that ran the changed code. Prints Markdown (the PR comment)
or, with --json, the structured report.
"""

import argparse
import json
import sys
from pathlib import Path

from .domain.callgraph import CallGraph
from .domain.diffs import DiffRejected
from .domain.pr_report import build_report, render_markdown
from .domain.testmap import coverage_map, with_tests

NOTHING = "## ChangeWitness 影响报告\n\n这次改动没有修改这个包里的函数或方法, 没有可分析的内容。"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".", help="repository root")
    p.add_argument(
        "--package",
        required=True,
        help="the package directory under the root, e.g. httpx",
    )
    p.add_argument(
        "--tests",
        default="tests",
        help="tests directory under the root (static test paths)",
    )
    p.add_argument("--diff", required=True, help="unified diff file, or - for stdin")
    p.add_argument(
        "--coverage", help="export_coverage.py output: which tests executed which lines"
    )
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    root = Path(args.repo).resolve()
    graph = CallGraph(root / args.package)
    diff = (
        sys.stdin.read()
        if args.diff == "-"
        else Path(args.diff).read_text(encoding="utf-8")
    )

    def nothing(why: str = "") -> int:
        print(
            json.dumps({"risk": "none", "changed": [], "note": why})
            if args.json
            else NOTHING + (f"({why})" if why else "")
        )
        return 0

    if not diff.strip():
        return nothing()
    coverage = static = None
    if args.coverage:
        coverage = coverage_map(graph, json.loads(Path(args.coverage).read_text()))
    else:
        tm = with_tests(graph, root / args.tests)
        static = tm.tests_reaching() if tm else None
    try:
        report = build_report(
            diff,
            graph,
            depth=args.depth,
            coverage=coverage,
            static_tests=static,
            tests_dir=args.tests,
        )
    except DiffRejected as e:
        return nothing(str(e))
    if not report.changed:
        return nothing()
    print(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=1)
        if args.json
        else render_markdown(report)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
