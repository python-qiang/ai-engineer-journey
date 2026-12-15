"""
pr_report.py - the change impact report for a pull request, built without any model (19f)

    diff -> changed functions -> who calls them (confirmed / inferred) -> which tests run them -> risk -> checklist

Every list says how it was obtained, because the lists differ a lot in how far they can be trusted:
- callers marked confirmed come from edges static analysis proves; inferred ones are name matches (may over-reach)
- tests come from coverage data when the caller supplies it (exact: these tests executed that code), otherwise from
  the call graph. Measured in the learning repo (19f) against real coverage: the static "confirmed" list is right
  about 70-85% of the time but finds only 12-33% of the tests that really run a function, so without coverage the
  report never says "untested", only "no test path found"
The agent is not involved: a reviewer can rerun this and get the same report. The agent explains it on request.
"""

import re
from dataclasses import asdict, dataclass, field

from .callgraph import CONFIRMED, INFERRED, CallGraph
from .diffs import changed_definitions, parse_unified_diff

DEF_LINE = re.compile(r"^([+-])\s*(?:async\s+)?def\s+(\w+)\s*\(")
SENSITIVE = re.compile(
    r"auth|ssl|tls|cert|secur|crypt|token|passw|secret|cookie|session|perm",
    re.IGNORECASE,
)
BIG_BLAST = 10
# measured on httpx / starlette (19f): precision and recall of the static test lists against coverage
STATIC_TESTS_PRECISION = "70-85%"
STATIC_TESTS_RECALL = "12-33%"


@dataclass
class Changed:
    qualname: str
    location: str
    public: bool
    signature_changed: bool
    callers_confirmed: dict[str, int] = field(default_factory=dict)  # qualname -> hops
    callers_inferred: list[str] = field(
        default_factory=list
    )  # direct callers matched by method name only
    tests: list[str] = field(default_factory=list)
    tests_source: str = "none"  # "coverage" | "static" | "none"


@dataclass
class Report:
    changed: list[Changed]
    removed: list[str]  # functions whose def line the diff deletes without adding back
    ignored_files: list[str]
    affected: dict[str, str]  # every confirmed caller -> its definition file:line
    tests: list[str]  # union over changed + affected
    tests_source: str
    untested: list[str]  # changed functions no test executed (only with coverage)
    no_test_path: list[
        str
    ]  # changed functions without a static test path (without coverage)
    risk: str  # low / medium / high
    reasons: list[str]
    checklist: list[str]
    tests_dir: str = "tests"

    def to_dict(self) -> dict:
        return asdict(self)


def _public(graph: CallGraph, qualname: str) -> bool:
    """Part of the package's API: no underscore in the function, its class or the public module path,
    or re-exported by the package (httpx.Client lives in httpx._client)."""
    d = graph.defs[qualname]
    if d.name.startswith("_") and not (
        d.name.startswith("__") and d.name.endswith("__")
    ):
        return False
    if d.cls and d.cls.rsplit(".", 1)[1].startswith("_"):
        return False
    package = graph.package_dir.name
    exported = graph.exports.get(package, set())
    top = (d.cls or qualname).rsplit(".", 1)[1]
    module_public = not any(part.startswith("_") for part in d.module.split(".")[1:])
    return module_public or top in exported


def _def_line_changes(diff: str) -> tuple[set[str], set[str]]:
    """Function names whose def line was removed / added (a changed signature shows up as both)."""
    removed, added = set(), set()
    for line in diff.splitlines():
        if line.startswith(("---", "+++")):
            continue
        m = DEF_LINE.match(line)
        if m:
            (removed if m.group(1) == "-" else added).add(m.group(2))
    return removed, added


def build_report(
    diff: str,
    graph: CallGraph,
    *,
    depth: int = 2,
    coverage: dict[str, set[str]] | None = None,
    static_tests: dict[str, set[str]] | None = None,
    tests_dir: str = "tests",
) -> Report:
    """coverage: function -> tests that executed it (from the project's CI); static_tests: function -> tests that
    reach it in the call graph (testmap.TestMap.tests_reaching). Coverage wins when both are given."""
    files = parse_unified_diff(diff)
    changed_defs, ignored = changed_definitions(graph, files)
    removed_names, added_names = _def_line_changes(diff)
    source = (
        "coverage"
        if coverage is not None
        else "static"
        if static_tests is not None
        else "none"
    )
    tests_of = coverage if coverage is not None else static_tests or {}

    changed, affected = [], {}
    for d in changed_defs:
        callers = graph.impact(d.qualname, depth=depth, labels=(CONFIRMED,))
        inferred = sorted(
            set(graph.callers(d.qualname, labels=(INFERRED,)))
            - set(callers)
            - {d.qualname}
        )
        c = Changed(
            qualname=d.qualname,
            location=f"{d.path}:{d.lineno}",
            public=_public(graph, d.qualname),
            signature_changed=d.name in removed_names,
            callers_confirmed=callers,
            callers_inferred=inferred,
            tests=sorted(tests_of.get(d.qualname, ())),
            tests_source=source,
        )
        changed.append(c)
        for q in callers:
            affected[q] = f"{graph.defs[q].path}:{graph.defs[q].lineno}"

    tests = sorted(
        {
            t
            for q in [c.qualname for c in changed] + list(affected)
            for t in tests_of.get(q, ())
        }
    )
    untested = [c.qualname for c in changed if source == "coverage" and not c.tests]
    no_path = [c.qualname for c in changed if source == "static" and not c.tests]
    removed = sorted(
        c.qualname
        for c in changed
        if c.qualname.rsplit(".", 1)[1] in removed_names - added_names
    )

    reasons = []
    if removed:
        reasons.append(f"删除了函数: {', '.join(removed)}")
    public_sig = [c.qualname for c in changed if c.public and c.signature_changed]
    if public_sig:
        reasons.append(f"公开 API 的签名变了: {', '.join(public_sig)}")
    sensitive = sorted({c.qualname for c in changed if SENSITIVE.search(c.qualname)})
    if sensitive:
        reasons.append(f"涉及认证 / 证书 / 会话等安全相关代码: {', '.join(sensitive)}")
    public = [c.qualname for c in changed if c.public and c.qualname not in public_sig]
    if public:
        reasons.append(f"改动了公开 API 的实现: {', '.join(public)}")
    if len(affected) >= BIG_BLAST:
        reasons.append(f"影响面大: 静态分析确认的调用者 {len(affected)} 个")
    if untested:
        reasons.append(
            f"改动的代码没有任何测试执行到(覆盖率数据): {', '.join(untested)}"
        )
    risk = (
        "high"
        if removed or public_sig or sensitive
        else "medium"
        if public or len(affected) >= BIG_BLAST or untested
        else "low"
    )

    checklist = [
        "怎么验证的: 跑了哪些测试(命令和结果), 是否覆盖了下面列出的受影响方法",
        "会影响哪些调用方和数据: 逐个确认下面'确认的调用者', '推测的调用者'要人工看",
        "出了问题怎么撤回: 能否直接回滚这个提交, 有没有数据或配置要一起恢复",
    ]
    if public_sig or removed:
        checklist.append("公开 API 变了: 是否需要弃用期、版本号和 CHANGELOG")
    if sensitive:
        checklist.append("安全相关: 请熟悉这块的人逐行看")
    if untested or no_path:
        checklist.append("给没有测试的改动补测试, 或说明为什么不需要")
    return Report(
        changed=changed,
        removed=removed,
        ignored_files=ignored,
        affected=affected,
        tests=tests,
        tests_source=source,
        untested=untested,
        no_test_path=no_path,
        risk=risk,
        reasons=reasons,
        checklist=checklist,
        tests_dir=tests_dir,
    )


RISK_LABEL = {"high": "🔴 高", "medium": "🟡 中", "low": "🟢 低"}


def short(qualname: str) -> str:
    """httpx._client.Client.send -> Client.send; httpx._api.get -> _api.get (the last two parts)."""
    return ".".join(qualname.split(".")[-2:])


def pytest_ids(tests: list[str], tests_dir: str = "tests") -> list[str]:
    """tests.client.test_auth.test_sync_auth -> tests/client/test_auth.py::test_sync_auth; a method in a test class
    becomes ...py::TestX::test_y. The module is the first part named test_*. When the tests directory is not a
    package, coverage names a test test_auth.test_x (no "tests." in front): the directory is put back."""
    out = []
    for t in tests:
        parts = t.split(".")
        if parts[0] != tests_dir:
            parts = [tests_dir, *parts]
        module = next(
            (i for i, p in enumerate(parts) if p.startswith("test_")), len(parts) - 2
        )
        out.append(
            "/".join(parts[: module + 1]) + ".py::" + "::".join(parts[module + 1 :])
        )
    return out


def render_markdown(r: Report, *, max_list: int = 15) -> str:
    """The PR comment. Lists are cut at max_list with a count, so a big change does not flood the thread."""

    def cut(items: list[str]) -> str:
        shown = ", ".join(f"`{i}`" for i in items[:max_list])
        return shown + (f" 等 {len(items)} 个" if len(items) > max_list else "")

    lines = [
        "## ChangeWitness 影响报告",
        "",
        f"**风险: {RISK_LABEL[r.risk]}**",
    ]
    lines += [f"- {reason}" for reason in r.reasons] or ["- 没有触发任何风险规则"]
    lines += [
        "",
        "### 改动的函数",
        "",
        "| 函数 | 位置 | 公开 API | 确认的调用者(跳数) | 推测的调用者 | 测试 |",
        "|---|---|---|---|---|---|",
    ]
    for c in r.changed:
        callers = ", ".join(
            f"`{short(q)}`({h})"
            for q, h in sorted(c.callers_confirmed.items(), key=lambda x: (x[1], x[0]))[
                :8
            ]
        )
        if len(c.callers_confirmed) > 8:
            callers += f" 等 {len(c.callers_confirmed)} 个"
        tests = (
            f"{len(c.tests)} 个"
            if c.tests
            else (
                "**没有测试执行到**"
                if c.tests_source == "coverage"
                else "没找到测试路径"
                if c.tests_source == "static"
                else "-"
            )
        )
        lines.append(
            f"| `{short(c.qualname)}` | `{c.location}` | {'是' if c.public else '否'} | {callers or '无'} | "
            f"{len(c.callers_inferred)} 个" + f" | {tests} |"
        )
    if r.affected:
        lines += ["", f"### 受影响的方法(静态分析确认, {len(r.affected)} 个)", ""]
        lines += [
            f"- `{short(q)}` — `{loc}`"
            for q, loc in sorted(r.affected.items())[:max_list]
        ]
        if len(r.affected) > max_list:
            lines.append(f"- …… 另外 {len(r.affected) - max_list} 个")
    lines += ["", "### 相关测试", ""]
    if r.tests_source == "coverage":
        lines.append(
            f"来自覆盖率数据: {len(r.tests)} 个测试确实执行了改动或受影响的代码。"
        )
    elif r.tests_source == "static":
        lines.append(
            f"来自调用图(没有覆盖率数据): {cut(r.tests) if r.tests else '无'}。"
            f"实测这类列表约 {STATIC_TESTS_PRECISION} 是对的, 但只找得到 {STATIC_TESTS_RECALL} 真正会跑到的测试;"
            " 没列出来不代表没有测试。"
        )
    else:
        lines.append("没有提供测试信息。")
    if r.tests:
        lines += [
            "",
            "<details><summary>只跑这些测试</summary>",
            "",
            "```bash",
            "python -m pytest " + " ".join(pytest_ids(r.tests, r.tests_dir)),
            "```",
            "</details>",
        ]
    if r.ignored_files:
        lines += [
            "",
            f"不在索引里的文件(没有分析): {', '.join(f'`{p}`' for p in r.ignored_files)}",
        ]
    lines += ["", "### 评审检查清单", ""] + [f"- [ ] {item}" for item in r.checklist]
    lines += ["", "<sub>确定性分析(不经过模型), 可以重跑得到同样的结果。</sub>"]
    return "\n".join(lines)
