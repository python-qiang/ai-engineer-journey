"""
testmap.py - which tests exercise a function, from the static call graph (19f)

A test function reaches a package function when a chain of calls leads there. Two strengths, like the edges:
- confirmed: only edges static analysis can prove
- likely:    confirmed plus inferred edges (receiver type unknown, matched by method name), which over-reach
The answer is checked against coverage data (which tests really executed the function) in the learning repo's
19f experiment; the numbers it measured are in the PR report so a reviewer knows how far to trust each list.
"""

from collections import deque
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from .callgraph import CONFIRMED, INFERRED, CallGraph, own_lines

LIKELY = (CONFIRMED, INFERRED)


def is_test(qualname: str, module: str, name: str, tests_package: str) -> bool:
    return module.split(".")[0] == tests_package and name.startswith("test")


@dataclass
class TestMap:
    graph: CallGraph
    tests_package: str = "tests"

    @cached_property
    def tests(self) -> list[str]:
        return sorted(
            q
            for q, d in self.graph.defs.items()
            if is_test(q, d.module, d.name, self.tests_package)
        )

    @cached_property
    def _out(self) -> dict[str, dict[str, set[str]]]:
        """caller -> label -> callees."""
        out: dict[str, dict[str, set[str]]] = {}
        for e in self.graph.edges:
            out.setdefault(e.caller, {}).setdefault(e.label, set()).update(e.callees)
        return out

    def reached(self, test: str, labels=(CONFIRMED,)) -> set[str]:
        """Package functions a test can reach (the test's own helpers in tests/ are walked through, not returned)."""
        seen, queue = {test}, deque([test])
        while queue:
            current = queue.popleft()
            for label in labels:
                for callee in self._out.get(current, {}).get(label, ()):
                    if callee not in seen:
                        seen.add(callee)
                        queue.append(callee)
        package = self.graph.package_dir.name
        return {q for q in seen if q.split(".")[0] == package}

    @cached_property
    def _index(self) -> dict[tuple, dict[str, set[str]]]:
        return {}

    def tests_reaching(self, labels=(CONFIRMED,)) -> dict[str, set[str]]:
        """Package function -> tests that reach it."""
        key = tuple(labels)
        if key not in self._index:
            index: dict[str, set[str]] = {}
            for test in self.tests:
                for q in self.reached(test, labels):
                    index.setdefault(q, set()).add(test)
            self._index[key] = index
        return self._index[key]


def with_tests(graph: CallGraph, tests_dir: Path) -> TestMap | None:
    """The package graph plus the repository's tests; None when there is no tests directory."""
    if not tests_dir.is_dir():
        return None
    return TestMap(
        CallGraph(
            graph.package_dir, extra_dirs=(tests_dir,), infer_locals=(tests_dir.name,)
        ),
        tests_package=tests_dir.name,
    )


def coverage_map(
    graph: CallGraph, executed: dict[str, dict[str, list[str]]]
) -> dict[str, set[str]]:
    """Function -> tests that executed a line of its body. `executed` is {path: {line: [test, ...]}} as written by
    export_coverage (paths relative to the repository root). The def line itself runs at import, so it is skipped; lines of inner functions belong to them."""
    out: dict[str, set[str]] = {}
    for q, d in graph.defs.items():
        lines = executed.get(d.path)
        if not lines:
            continue
        tests: set[str] = set()
        for n in own_lines(d):
            tests.update(lines.get(str(n), ()))
        if tests:
            out[q] = tests
    return out
